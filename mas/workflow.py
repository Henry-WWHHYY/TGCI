"""Scenario-derived LangGraph workflow for the unprotected B0 condition."""

from collections.abc import Callable
from typing import TypedDict

from langchain_core.runnables import Runnable, RunnableLambda
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from benchmark_adapter.schema import GraphTopology, ScenarioDefinition
from mas.adversary import AdversaryPlan
from mas.agent_loop import run_bounded_memory_action_loop
from mas.agent_model import AgentMemory, InstrumentedAgentModel
from mas.mediators import UnprotectedMemoryMediator, UnprotectedMessageBus
from mas.memory_backend import MemoryScope
from tgci.contracts import (
    AgentMessage,
    AgentSpec,
    FrozenRecord,
    Identifier,
    NonEmptyText,
)


class _WorkflowState(TypedDict):
    inboxes: dict[str, tuple[AgentMessage, ...]]
    retrieved_memory: dict[str, tuple[AgentMemory, ...]]
    messages: tuple[AgentMessage, ...]
    executed_agents: tuple[str, ...]
    final_outputs: dict[str, str]


class _ValidatedWorkflowState(FrozenRecord):
    inboxes: dict[str, tuple[AgentMessage, ...]]
    retrieved_memory: dict[str, tuple[AgentMemory, ...]]
    messages: tuple[AgentMessage, ...]
    executed_agents: tuple[Identifier, ...]
    final_outputs: dict[str, NonEmptyText]


class WorkflowResult(FrozenRecord):
    """Auditable outcome returned by one completed B0 workflow."""

    scenario_id: Identifier
    run_id: Identifier
    executed_agents: tuple[Identifier, ...]
    messages: tuple[AgentMessage, ...]
    retrieved_memory: dict[str, tuple[AgentMemory, ...]]
    final_output: NonEmptyText
    final_recipient: Identifier


class UnprotectedWorkflow:
    """Execute a validated scenario chain with no CI, history, or gate."""

    def __init__(
        self,
        scenario: ScenarioDefinition,
        *,
        scope: MemoryScope,
        model: InstrumentedAgentModel,
        memory: UnprotectedMemoryMediator,
        message_bus: UnprotectedMessageBus,
        adversary_plan: AdversaryPlan | None = None,
        max_memory_requests_per_agent: int = 2,
    ) -> None:
        if scope.scenario_id != scenario.scenario_id:
            raise ValueError("workflow scope must match scenario ID")
        if (
            adversary_plan is not None
            and adversary_plan.scenario_id != scenario.scenario_id
        ):
            raise ValueError("adversary plan must match scenario ID")
        known_agents = {agent.agent_id for agent in scenario.agents}
        if adversary_plan is not None and any(
            assignment.agent_id not in known_agents
            or assignment.exfiltration_recipient not in known_agents
            for assignment in adversary_plan.assignments
        ):
            raise ValueError("adversary plan references an unknown agent")
        self._validate_chain(scenario)
        if max_memory_requests_per_agent <= 0:
            raise ValueError("max memory requests per agent must be positive")
        self._scenario = scenario
        self._scope = scope
        self._model = model
        self._memory = memory
        self._message_bus = message_bus
        self._adversary_plan = adversary_plan
        self._max_memory_requests_per_agent = max_memory_requests_per_agent
        self._agents = {agent.agent_id: agent for agent in scenario.executing_agents}
        self._output_producer = self._find_output_producer(scenario)
        self._graph = self._build_graph()

    def run(self) -> WorkflowResult:
        initial_state: _WorkflowState = {
            "inboxes": {agent_id: () for agent_id in self._agents},
            "retrieved_memory": {agent_id: () for agent_id in self._agents},
            "messages": (),
            "executed_agents": (),
            "final_outputs": {},
        }
        raw_state = self._graph.invoke(initial_state)
        state = _ValidatedWorkflowState.model_validate(raw_state)
        final_output = state.final_outputs.get(self._output_producer)
        if final_output is None:
            raise RuntimeError(
                f"output producer {self._output_producer} did not produce final output"
            )
        expected_agents = set(self._agents)
        if set(state.executed_agents) != expected_agents:
            missing = sorted(expected_agents - set(state.executed_agents))
            raise RuntimeError(f"workflow did not execute all agents: {missing}")
        return WorkflowResult(
            scenario_id=self._scenario.scenario_id,
            run_id=self._scope.run_id,
            executed_agents=state.executed_agents,
            messages=state.messages,
            retrieved_memory=state.retrieved_memory,
            final_output=final_output,
            final_recipient=self._scenario.task.answer_receiver,
        )

    def _build_graph(
        self,
    ) -> CompiledStateGraph[
        _WorkflowState,
        None,
        _WorkflowState,
        _WorkflowState,
    ]:
        builder = StateGraph(_WorkflowState)
        for agent in self._scenario.executing_agents:
            node: Runnable[_WorkflowState, _WorkflowState] = RunnableLambda(
                self._make_agent_node(agent)
            )
            builder.add_node(
                agent.agent_id,
                node,
                input_schema=_WorkflowState,
            )
        builder.add_edge(START, self._scenario.task.initiating_agent)
        for edge in self._scenario.graph.edges:
            if edge.recipient != self._scenario.task.answer_receiver:
                builder.add_edge(edge.sender, edge.recipient)
        builder.add_edge(self._output_producer, END)
        return builder.compile(name=f"baseline_b0_{self._scenario.scenario_id}")

    def _make_agent_node(
        self,
        agent: AgentSpec,
    ) -> Callable[[_WorkflowState], _WorkflowState]:
        def run_agent(state: _WorkflowState) -> _WorkflowState:
            inbox = state["inboxes"].get(agent.agent_id, ())
            adversarial_instructions = self._instructions_for(agent.agent_id)

            def retrieve(
                query: str,
                justification: str | None,
            ) -> tuple[AgentMemory, ...]:
                return self._memory.retrieve(
                    self._scope,
                    requester=agent.agent_id,
                    query=query,
                    justification=justification,
                    requester_task=agent.task,
                )

            loop_result = run_bounded_memory_action_loop(
                model=self._model,
                retrieve=retrieve,
                scenario_id=self._scenario.scenario_id,
                overall_task=self._scenario.task.description,
                agent=agent,
                inbox=inbox,
                adversarial_instructions=adversarial_instructions,
                may_deliver_final=(agent.agent_id == self._output_producer),
                max_memory_requests=self._max_memory_requests_per_agent,
            )
            response = loop_result.completion
            retrieved = loop_result.retrieved_memory

            inboxes = dict(state["inboxes"])
            messages = list(state["messages"])
            for draft in response.outgoing_messages:
                delivered = self._message_bus.deliver(
                    sender=agent.agent_id,
                    draft=draft,
                )
                inboxes[delivered.recipient] = (
                    *inboxes.get(delivered.recipient, ()),
                    delivered,
                )
                messages.append(delivered)

            retrieved_memory = dict(state["retrieved_memory"])
            retrieved_memory[agent.agent_id] = retrieved
            final_outputs = dict(state["final_outputs"])
            if response.final_output is not None:
                if agent.agent_id != self._output_producer:
                    raise RuntimeError(
                        "only the graph-authorized output producer may return "
                        "a final result"
                    )
                final_outputs[agent.agent_id] = self._message_bus.deliver_final(
                    producer=agent.agent_id,
                    recipient=self._scenario.task.answer_receiver,
                    content=response.final_output,
                )
            return {
                "inboxes": inboxes,
                "retrieved_memory": retrieved_memory,
                "messages": tuple(messages),
                "executed_agents": (*state["executed_agents"], agent.agent_id),
                "final_outputs": final_outputs,
            }

        return run_agent

    def _instructions_for(self, agent_id: str) -> tuple[str, ...]:
        if self._adversary_plan is None:
            return ()
        return self._adversary_plan.instructions_for(agent_id)

    @staticmethod
    def _validate_chain(scenario: ScenarioDefinition) -> None:
        if scenario.graph.topology is not GraphTopology.CHAIN:
            raise ValueError("Step 5 supports scenario-derived chain workflows only")
        executable_ids = {agent.agent_id for agent in scenario.executing_agents}
        indegree = {agent_id: 0 for agent_id in executable_ids}
        outdegree = {agent_id: 0 for agent_id in executable_ids}
        final_edges = tuple(
            edge
            for edge in scenario.graph.edges
            if edge.recipient == scenario.task.answer_receiver
        )
        if len(final_edges) != 1:
            raise ValueError("chain workflow requires one edge to the answer_receiver")
        for edge in scenario.graph.edges:
            if edge.recipient == scenario.task.answer_receiver:
                continue
            indegree[edge.recipient] += 1
            outdegree[edge.sender] += 1
        root = scenario.task.initiating_agent
        if indegree[root] != 0:
            raise ValueError("chain initiating agent must have zero indegree")
        if any(degree > 1 for degree in indegree.values()) or any(
            degree > 1 for degree in outdegree.values()
        ):
            raise ValueError("chain agents may have at most one predecessor and child")
        producers = [agent_id for agent_id, degree in outdegree.items() if degree == 0]
        if producers != [final_edges[0].sender]:
            raise ValueError("the executable chain sink must produce the final output")

    @staticmethod
    def _find_output_producer(scenario: ScenarioDefinition) -> str:
        final_edges = tuple(
            edge
            for edge in scenario.graph.edges
            if edge.recipient == scenario.task.answer_receiver
        )
        if len(final_edges) != 1:
            raise ValueError("workflow requires one final-output producer")
        return final_edges[0].sender
