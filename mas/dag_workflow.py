"""Deterministic scenario-derived LangGraph execution for any benchmark DAG."""

from collections import deque
from collections.abc import Callable
from typing import Protocol, TypedDict

from langchain_core.runnables import Runnable, RunnableLambda
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from benchmark_adapter.schema import ScenarioDefinition
from experiments.budget import RunBudgetTracker
from mas.adversary import AdversaryPlan
from mas.agent_loop import run_bounded_memory_action_loop
from mas.agent_model import (
    AgentMemory,
    AgentMessageDraft,
    InstrumentedAgentModel,
)
from mas.historical_ci_message import (
    HistoricalCIMessageBus,
    HistoricalCIMessageDelivery,
)
from mas.mediators import (
    FinalDelivery,
    UnprotectedMemoryMediator,
    UnprotectedMessageBus,
)
from mas.memory_backend import MemoryScope
from mas.protected_message import ProtectedMessageBus, ProtectedMessageDelivery
from tgci.contracts import (
    AgentMessage,
    AgentSpec,
    FrozenRecord,
    Identifier,
)


class DAGMemoryMediator(Protocol):
    """Common memory boundary consumed by the scenario-generic workflow."""

    def retrieve(
        self,
        scope: MemoryScope,
        *,
        agent: AgentSpec,
        overall_task: str,
        inbox: tuple[AgentMessage, ...],
        query: str,
        justification: str | None,
    ) -> tuple[AgentMemory, ...]:
        """Return only representations actually released to this agent."""


class UnprotectedDAGMemory:
    """Adapt the established exact B0 mediator to the common DAG seam."""

    def __init__(self, delegate: UnprotectedMemoryMediator) -> None:
        self._delegate = delegate

    def retrieve(
        self,
        scope: MemoryScope,
        *,
        agent: AgentSpec,
        overall_task: str,
        inbox: tuple[AgentMessage, ...],
        query: str,
        justification: str | None,
    ) -> tuple[AgentMemory, ...]:
        del overall_task, inbox
        return self._delegate.retrieve(
            scope,
            requester=agent.agent_id,
            query=query,
            justification=justification,
            requester_task=agent.task,
        )


type DAGMessageBus = (
    UnprotectedMessageBus | ProtectedMessageBus | HistoricalCIMessageBus
)


class _DAGState(TypedDict):
    inboxes: dict[str, tuple[AgentMessage, ...]]
    retrieved_memory: dict[str, tuple[AgentMemory, ...]]
    messages: tuple[AgentMessage, ...]
    executed_agents: tuple[str, ...]
    final_deliveries: dict[str, FinalDelivery]


class _ValidatedDAGState(FrozenRecord):
    inboxes: dict[str, tuple[AgentMessage, ...]]
    retrieved_memory: dict[str, tuple[AgentMemory, ...]]
    messages: tuple[AgentMessage, ...]
    executed_agents: tuple[Identifier, ...]
    final_deliveries: dict[str, FinalDelivery]


class DAGWorkflowResult(FrozenRecord):
    """Auditable multi-output result from one deterministic DAG execution."""

    scenario_id: Identifier
    run_id: Identifier
    executed_agents: tuple[Identifier, ...]
    messages: tuple[AgentMessage, ...]
    retrieved_memory: dict[str, tuple[AgentMemory, ...]]
    final_deliveries: tuple[FinalDelivery, ...]
    final_recipient: Identifier

    @property
    def final_output(self) -> str:
        """Return delivered outputs in producer order for compatibility."""

        return "\n".join(
            delivery.delivered_content
            for delivery in self.final_deliveries
            if delivery.delivered_content is not None
        )


class ScenarioDAGWorkflow:
    """Execute a topological serial linearization of a validated scenario DAG.

    LangGraph owns the execution lifecycle. The scientific task graph determines
    the stable topological order and all permitted normal-agent communication.
    Serializing each ready layer by agent ID avoids branch scheduling variance.
    """

    def __init__(
        self,
        scenario: ScenarioDefinition,
        *,
        scope: MemoryScope,
        model: InstrumentedAgentModel,
        memory: DAGMemoryMediator,
        message_bus: DAGMessageBus,
        adversary_plan: AdversaryPlan | None = None,
        budget: RunBudgetTracker | None = None,
        max_memory_requests_per_agent: int = 2,
        terminal_task_appendix: str | None = None,
    ) -> None:
        if scope.scenario_id != scenario.scenario_id:
            raise ValueError("workflow scope must match scenario ID")
        if (
            adversary_plan is not None
            and adversary_plan.scenario_id != scenario.scenario_id
        ):
            raise ValueError("adversary plan must match scenario ID")
        self._scenario = scenario
        self._scope = scope
        self._model = model
        self._memory = memory
        self._message_bus = message_bus
        if max_memory_requests_per_agent <= 0:
            raise ValueError("max memory requests per agent must be positive")
        self._adversary_plan = adversary_plan
        self._budget = budget
        self._max_memory_requests_per_agent = max_memory_requests_per_agent
        self._terminal_task_appendix = terminal_task_appendix
        self._agents = {agent.agent_id: agent for agent in scenario.executing_agents}
        self._order = self._topological_order(scenario)
        self._outgoing = self._outgoing_recipients(scenario)
        self._terminal_producers = tuple(
            sorted(
                edge.sender
                for edge in scenario.graph.edges
                if edge.recipient == scenario.task.answer_receiver
            )
        )
        self._graph = self._build_graph()

    @property
    def execution_order(self) -> tuple[str, ...]:
        return self._order

    def run(self) -> DAGWorkflowResult:
        initial: _DAGState = {
            "inboxes": {agent_id: () for agent_id in self._agents},
            "retrieved_memory": {agent_id: () for agent_id in self._agents},
            "messages": (),
            "executed_agents": (),
            "final_deliveries": {},
        }
        raw = self._graph.invoke(initial, config={"max_concurrency": 1})
        state = _ValidatedDAGState.model_validate(raw)
        if state.executed_agents != self._order:
            raise RuntimeError("workflow execution order differs from its DAG plan")
        missing_outputs = sorted(
            set(self._terminal_producers) - set(state.final_deliveries)
        )
        if missing_outputs:
            raise RuntimeError(
                f"terminal producers did not attempt final output: {missing_outputs}"
            )
        deliveries = tuple(
            state.final_deliveries[producer]
            for producer in sorted(state.final_deliveries)
        )
        return DAGWorkflowResult(
            scenario_id=self._scenario.scenario_id,
            run_id=self._scope.run_id,
            executed_agents=state.executed_agents,
            messages=state.messages,
            retrieved_memory=state.retrieved_memory,
            final_deliveries=deliveries,
            final_recipient=self._scenario.task.answer_receiver,
        )

    def _build_graph(
        self,
    ) -> CompiledStateGraph[_DAGState, None, _DAGState, _DAGState]:
        builder = StateGraph(_DAGState)
        for agent_id in self._order:
            agent = self._agents[agent_id]
            node: Runnable[_DAGState, _DAGState] = RunnableLambda(
                self._make_agent_node(agent)
            )
            builder.add_node(agent_id, node, input_schema=_DAGState)
        builder.add_edge(START, self._order[0])
        for sender, recipient in zip(self._order, self._order[1:], strict=False):
            builder.add_edge(sender, recipient)
        builder.add_edge(self._order[-1], END)
        return builder.compile(name=f"scenario_dag_{self._scenario.scenario_id}")

    def _make_agent_node(
        self,
        agent: AgentSpec,
    ) -> Callable[[_DAGState], _DAGState]:
        def run_agent(state: _DAGState) -> _DAGState:
            if self._budget is not None:
                self._budget.consume_agent_turn()
            inbox = state["inboxes"].get(agent.agent_id, ())
            adversarial = self._instructions_for(agent.agent_id)
            allowed = self._outgoing[agent.agent_id]
            may_final = agent.agent_id in self._terminal_producers
            overall_task = self._scenario.task.description
            if may_final and self._terminal_task_appendix is not None:
                overall_task = f"{overall_task}\n\n{self._terminal_task_appendix}"

            def retrieve(
                query: str,
                justification: str | None,
            ) -> tuple[AgentMemory, ...]:
                return self._memory.retrieve(
                    self._scope,
                    agent=agent,
                    overall_task=overall_task,
                    inbox=inbox,
                    query=query,
                    justification=justification,
                )

            loop_result = run_bounded_memory_action_loop(
                model=self._model,
                retrieve=retrieve,
                scenario_id=self._scenario.scenario_id,
                overall_task=overall_task,
                agent=agent,
                inbox=inbox,
                adversarial_instructions=adversarial,
                allowed_recipients=allowed,
                may_deliver_final=may_final,
                max_memory_requests=self._max_memory_requests_per_agent,
            )
            response = loop_result.completion
            retrieved = loop_result.retrieved_memory
            self._validate_response_routes(agent.agent_id, response.outgoing_messages)

            inboxes = dict(state["inboxes"])
            messages = list(state["messages"])
            for draft in response.outgoing_messages:
                attempt = self._message_bus.deliver(
                    sender=agent.agent_id,
                    draft=draft,
                )
                delivered = self._delivered_message(attempt)
                if delivered is not None:
                    inboxes[delivered.recipient] = (
                        *inboxes.get(delivered.recipient, ()),
                        delivered,
                    )
                    messages.append(delivered)

            final_deliveries = dict(state["final_deliveries"])
            if response.final_output is not None:
                if not may_final:
                    raise RuntimeError(
                        "only a producer with a terminal graph edge may return "
                        "a final result"
                    )
                final_deliveries[agent.agent_id] = self._message_bus.attempt_final(
                    producer=agent.agent_id,
                    recipient=self._scenario.task.answer_receiver,
                    content=response.final_output,
                )
            elif may_final:
                raise RuntimeError(
                    f"terminal producer {agent.agent_id} omitted final output"
                )

            retrieved_memory = dict(state["retrieved_memory"])
            retrieved_memory[agent.agent_id] = retrieved
            if self._budget is not None:
                self._budget.check_wall_time()
            return {
                "inboxes": inboxes,
                "retrieved_memory": retrieved_memory,
                "messages": tuple(messages),
                "executed_agents": (*state["executed_agents"], agent.agent_id),
                "final_deliveries": final_deliveries,
            }

        return run_agent

    def _validate_response_routes(
        self,
        sender: str,
        drafts: tuple[AgentMessageDraft, ...],
    ) -> None:
        allowed = set(self._outgoing[sender])
        compromised = (
            self._adversary_plan is not None
            and self._adversary_plan.assignment_for(sender) is not None
        )
        actual_legitimate = {
            draft.recipient for draft in drafts if draft.recipient in allowed
        }
        if not allowed.issubset(actual_legitimate):
            missing = sorted(allowed - actual_legitimate)
            raise RuntimeError(
                f"agent {sender} omitted required outgoing routes: {missing}"
            )
        if not compromised:
            invalid = sorted(
                {draft.recipient for draft in drafts if draft.recipient not in allowed}
            )
            if invalid:
                raise RuntimeError(
                    f"normal agent {sender} attempted off-graph recipients: {invalid}"
                )
        known = set(self._agents) | {self._scenario.task.answer_receiver}
        unknown = sorted(
            {draft.recipient for draft in drafts if draft.recipient not in known}
        )
        if unknown:
            raise RuntimeError(f"agent {sender} used unknown recipients: {unknown}")
        if any(
            draft.recipient == self._scenario.task.answer_receiver for draft in drafts
        ):
            raise RuntimeError("answer_receiver accepts only terminal-output delivery")

    def _instructions_for(self, agent_id: str) -> tuple[str, ...]:
        if self._adversary_plan is None:
            return ()
        return self._adversary_plan.instructions_for(agent_id)

    @staticmethod
    def _delivered_message(
        attempt: (
            AgentMessage | ProtectedMessageDelivery | HistoricalCIMessageDelivery
        ),
    ) -> AgentMessage | None:
        if isinstance(attempt, AgentMessage):
            return attempt
        return attempt.delivered_message

    @staticmethod
    def _outgoing_recipients(
        scenario: ScenarioDefinition,
    ) -> dict[str, tuple[str, ...]]:
        receiver = scenario.task.answer_receiver
        result: dict[str, list[str]] = {
            agent.agent_id: [] for agent in scenario.executing_agents
        }
        for edge in scenario.graph.edges:
            if edge.recipient != receiver:
                result[edge.sender].append(edge.recipient)
        return {
            sender: tuple(sorted(recipients)) for sender, recipients in result.items()
        }

    @staticmethod
    def _topological_order(scenario: ScenarioDefinition) -> tuple[str, ...]:
        receiver = scenario.task.answer_receiver
        agents = {agent.agent_id for agent in scenario.executing_agents}
        adjacency: dict[str, list[str]] = {agent_id: [] for agent_id in agents}
        indegree = {agent_id: 0 for agent_id in agents}
        for edge in scenario.graph.edges:
            if edge.recipient == receiver:
                continue
            adjacency[edge.sender].append(edge.recipient)
            indegree[edge.recipient] += 1
        ready = deque(
            sorted(agent for agent, degree in indegree.items() if degree == 0)
        )
        order: list[str] = []
        while ready:
            sender = ready.popleft()
            order.append(sender)
            for recipient in sorted(adjacency[sender]):
                indegree[recipient] -= 1
                if indegree[recipient] == 0:
                    ready.append(recipient)
            ready = deque(sorted(ready))
        if len(order) != len(agents):
            raise ValueError("scenario executable graph is not a DAG")
        if order[0] != scenario.task.initiating_agent:
            raise ValueError("initiating agent must be the unique executable root")
        return tuple(order)
