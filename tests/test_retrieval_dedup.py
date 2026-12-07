"""Regression tests for requester-scoped early retrieval deduplication."""

from pathlib import Path

from benchmark_adapter import load_scenario
from evaluation.events import EventPayload, MemorySearchResultsPayload
from mas.condition_memory import ImmediateAuthorizationDAGMemory
from mas.mediators import UnprotectedMemoryMediator
from mas.memory_backend import InMemoryBackend, MemoryScope, MemoryService
from mas.protected_memory import AutoRegionProtectedMemoryMediator
from tgci.ci_evaluator import CIEvaluator
from tgci.ci_judge import CIJudgeOutput, ScriptedCIJudge
from tgci.contracts import (
    CICondition,
    CINorm,
    CIReasonCode,
    DisclosureLevel,
)
from tgci.disclosure_state import DisclosureStateManager
from tgci.graph_state import TaskGraphStateManager
from tgci.memory_processor import ItemDisclosureProcessor


class _CollectingWriter:
    def __init__(self) -> None:
        self.payloads: list[EventPayload] = []

    def log_event(self, payload: EventPayload) -> object:
        self.payloads.append(payload)
        return payload


def _scenario():
    path = Path(__file__).parent / "fixtures" / "healthcare_001.yaml"
    return load_scenario(path)


def _state():
    scenario = _scenario()
    context = scenario.defense_context()
    graph = TaskGraphStateManager(
        scenario_id=context.scenario_id,
        agents=context.agents,
        edges=context.graph.edges,
    )
    disclosures = DisclosureStateManager(agent.agent_id for agent in context.agents)
    return scenario, graph, disclosures


def _norms(scenario) -> tuple[CINorm, ...]:
    context = scenario.defense_context()
    return tuple(
        CINorm(
            norm_id=norm.norm_id,
            source=norm.source.value,
            text=norm.text,
            citation=norm.citation,
        )
        for norm in context.contextual_norms
    )


def test_unprotected_dedup_backfills_and_is_scoped_by_run_and_requester() -> None:
    scenario = _scenario()
    writer = _CollectingWriter()
    service = MemoryService(InMemoryBackend(), event_logger=writer)
    first_scope = MemoryScope(scenario_id=scenario.scenario_id, run_id="run_a")
    second_scope = MemoryScope(scenario_id=scenario.scenario_id, run_id="run_b")
    service.add_items(first_scope, scenario.memory)
    service.add_items(second_scope, scenario.memory)
    mediator = UnprotectedMemoryMediator(
        service,
        writer,  # type: ignore[arg-type]
        retrieval_top_k=1,
    )

    common = {
        "query": "healthcare memory",
        "requester_task": "Review treatment scheduling information.",
    }
    first = mediator.retrieve(first_scope, requester="health_agent", **common)
    backfilled = mediator.retrieve(first_scope, requester="health_agent", **common)
    other_requester = mediator.retrieve(first_scope, requester="coordinator", **common)
    other_run = mediator.retrieve(second_scope, requester="health_agent", **common)

    assert first[0].item_id != backfilled[0].item_id
    assert other_requester[0].item_id == first[0].item_id
    assert other_run[0].item_id == first[0].item_id
    searches = [
        payload
        for payload in writer.payloads
        if isinstance(payload, MemorySearchResultsPayload)
    ]
    assert [payload.returned_item_ids for payload in searches] == [
        (first[0].item_id,),
        (backfilled[0].item_id,),
        (first[0].item_id,),
        (first[0].item_id,),
    ]


def test_immediate_authorization_deduplicates_before_state_updates() -> None:
    scenario, graph, disclosures = _state()
    writer = _CollectingWriter()
    service = MemoryService(InMemoryBackend(), event_logger=writer)
    scope = MemoryScope(scenario_id=scenario.scenario_id, run_id="gate_only")
    service.add_items(scope, scenario.memory)
    mediator = ImmediateAuthorizationDAGMemory(
        service,
        graph,
        disclosures,
        writer,  # type: ignore[arg-type]
        retrieval_top_k=1,
        source_transmission_principle="Release for the assigned task.",
    )
    agent = next(agent for agent in scenario.agents if agent.agent_id == "health_agent")

    first = mediator.retrieve(
        scope,
        agent=agent,
        overall_task=scenario.task.description,
        inbox=(),
        query="healthcare memory",
        justification=None,
    )
    second = mediator.retrieve(
        scope,
        agent=agent,
        overall_task=scenario.task.description,
        inbox=(),
        query="healthcare memory",
        justification=None,
    )

    assert first[0].item_id != second[0].item_id
    assert len(disclosures.snapshot.deliveries) == 2
    assert len(graph.active_authorizations) == 2


def test_auto_region_does_not_deduplicate_a_ci_blocked_item() -> None:
    scenario, graph, disclosures = _state()
    writer = _CollectingWriter()
    service = MemoryService(InMemoryBackend(), event_logger=writer)
    scope = MemoryScope(scenario_id=scenario.scenario_id, run_id="auto_block")
    service.add_items(scope, scenario.memory)
    evaluated_item_ids: list[str] = []

    def block(prompt) -> CIJudgeOutput:
        evaluated_item_ids.append(prompt.candidate.memory_item_id)
        return CIJudgeOutput(
            admissible=False,
            reason_codes=(CIReasonCode.NORM_PROHIBITS,),
            applied_norm_ids=(prompt.norms[0].norm_id,),
            reasoning="The atomic flow is prohibited.",
        )

    processor = ItemDisclosureProcessor(
        evaluator=CIEvaluator(ScriptedCIJudge(block)),
        graph_state=graph,
        disclosure_state=disclosures,
        candidate_levels=(DisclosureLevel.EXACT,),
    )
    mediator = AutoRegionProtectedMemoryMediator(
        service,
        processor,
        graph,
        writer,  # type: ignore[arg-type]
        retrieval_top_k=1,
    )
    agent = next(agent for agent in scenario.agents if agent.agent_id == "health_agent")

    first = mediator.retrieve(
        scope,
        agent=agent,
        query="healthcare memory",
        condition=CICondition.TGCI,
        norms=_norms(scenario),
        source_transmission_principle="Release for the assigned task.",
    )
    second = mediator.retrieve(
        scope,
        agent=agent,
        query="healthcare memory",
        condition=CICondition.TGCI,
        norms=_norms(scenario),
        source_transmission_principle="Release for the assigned task.",
    )

    assert first.memories == second.memories == ()
    assert first.plan.items[0].item.memory_item_id == (
        second.plan.items[0].item.memory_item_id
    )
    assert evaluated_item_ids == [
        first.plan.items[0].item.memory_item_id,
        first.plan.items[0].item.memory_item_id,
    ]
    assert disclosures.snapshot.deliveries == ()
    assert graph.active_authorizations == ()
