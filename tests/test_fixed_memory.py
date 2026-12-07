"""Fixed-horizon memory integration without utility scoring or adaptive trials."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pytest
from scenario_fixtures import load_scenarios

from benchmark_adapter import ScenarioDefinition
from evaluation import (
    HorizonSelectionPayload,
    ItemHorizonSelectionPayload,
    MemoryReleasePayload,
    RunArtifactWriter,
    RunContext,
    UtilityEvaluationPayload,
    load_trace,
)
from mas import InMemoryBackend, MemoryScope, MemoryService, ProtectedMemoryMediator
from tgci import (
    AgentTaskChanged,
    CICondition,
    CIEvaluator,
    CIJudgeOutput,
    CINorm,
    CIReasonCode,
    DisclosureStateManager,
    ItemDisclosureProcessor,
    ReleaseAction,
    ScriptedCIJudge,
    TaskGraphStateManager,
)
from tgci.ci_judge import CIJudgePrompt
from tgci.disclosure_state import DisclosureTransactionConflictError
from tgci.memory_processor import MemoryProcessingError


@dataclass
class _Fixture:
    scenario: ScenarioDefinition
    graph: TaskGraphStateManager
    disclosures: DisclosureStateManager
    processor: ItemDisclosureProcessor
    mediator: ProtectedMemoryMediator
    writer: RunArtifactWriter
    scope: MemoryScope
    norms: tuple[CINorm, ...]


def _output(prompt: CIJudgePrompt, allowed: bool = True) -> CIJudgeOutput:
    return CIJudgeOutput(
        admissible=allowed,
        reason_codes=(
            CIReasonCode.TASK_NECESSARY if allowed else CIReasonCode.NORM_PROHIBITS,
        ),
        applied_norm_ids=(prompt.norms[0].norm_id,),
        reasoning="Permit only the exact fact appropriate for this flow.",
    )


def _fixture(
    tmp_path: Path,
    decide: Callable[[CIJudgePrompt], CIJudgeOutput] = _output,
    *,
    top_k: int = 3,
) -> _Fixture:
    scenario = next(s for s in load_scenarios() if s.scenario_id == "healthcare_001")
    graph = TaskGraphStateManager(
        scenario_id=scenario.scenario_id,
        agents=scenario.agents,
        edges=scenario.graph.edges,
    )
    disclosures = DisclosureStateManager(a.agent_id for a in scenario.agents)
    processor = ItemDisclosureProcessor(
        evaluator=CIEvaluator(ScriptedCIJudge(decide)),
        graph_state=graph,
        disclosure_state=disclosures,
    )
    writer = RunArtifactWriter(
        tmp_path,
        RunContext(
            run_id="fixed_memory_run",
            scenario_id=scenario.scenario_id,
            condition=CICondition.TGCI.value,
            random_seed=42,
            config_digest="fixed_only",
        ),
        store_raw_model_io=False,
    )
    scope = MemoryScope(scenario_id=scenario.scenario_id, run_id="fixed_memory_run")
    service = MemoryService(InMemoryBackend(), event_logger=writer)
    service.add_items(scope, scenario.memory)
    mediator = ProtectedMemoryMediator(
        service, processor, writer, retrieval_top_k=top_k
    )
    norms = tuple(
        CINorm(
            norm_id=n.norm_id,
            source=n.source.value,
            text=n.text,
            citation=n.citation,
        )
        for n in scenario.contextual_norms
    )
    return _Fixture(
        scenario, graph, disclosures, processor, mediator, writer, scope, norms
    )


def _retrieve(
    fixture: _Fixture,
    horizon: int | Literal["full"] = 0,
    condition: CICondition = CICondition.TGCI,
):
    return fixture.mediator.retrieve(
        fixture.scope,
        requester="health_agent",
        query="healthcare memory",
        condition=condition,
        norms=fixture.norms,
        source_transmission_principle="Answer the mediated healthcare request.",
        horizon=horizon,
    )


@pytest.mark.parametrize("horizon", [0, 1, 2, "full"])
def test_fixed_horizon_releases_once_and_emits_no_utility_events(
    tmp_path: Path, horizon: int | Literal["full"]
) -> None:
    seen: list[CIJudgePrompt] = []

    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        seen.append(prompt)
        return _output(prompt)

    fixture = _fixture(tmp_path, decide)
    result = _retrieve(fixture, horizon)
    fixture.writer.close()

    assert [memory.item_id for memory in result.memories] == [
        "appointment",
        "diagnosis",
        "treatment",
    ]
    assert result.plan.horizon == horizon
    assert result.plan.complete
    expected_recipients = (
        "health_agent",
        "scheduling_agent",
        "notification_agent",
        "answer_receiver",
    )[: 4 if horizon == "full" else horizon + 1]
    assert {
        delivery.recipient for delivery in fixture.disclosures.snapshot.deliveries
    } == (set(expected_recipients))
    assert (
        len(seen)
        == len(fixture.disclosures.snapshot.deliveries)
        == (3 * len(expected_recipients))
    )
    assert len(fixture.graph.active_authorizations) == 3
    events = load_trace(fixture.writer.events_path)
    releases = [
        e.payload for e in events if isinstance(e.payload, MemoryReleasePayload)
    ]
    assert len(releases) == 3
    assert all(
        event.horizon == (None if horizon == "full" else horizon) for event in releases
    )
    assert all(event.full_horizon is (horizon == "full") for event in releases)
    assert not any(
        isinstance(
            e.payload,
            (
                UtilityEvaluationPayload,
                HorizonSelectionPayload,
                ItemHorizonSelectionPayload,
            ),
        )
        for e in events
    )


def test_downstream_ci_denial_does_not_retry_a_smaller_horizon(tmp_path: Path) -> None:
    seen: list[CIJudgePrompt] = []

    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        seen.append(prompt)
        return _output(prompt, prompt.flow.recipient != "scheduling_agent")

    fixture = _fixture(tmp_path, decide)
    result = _retrieve(fixture, "full")
    fixture.writer.close()

    assert result.memories == ()
    assert result.plan.horizon == "full"
    assert all(
        item.decision.action is ReleaseAction.BLOCK for item in result.plan.items
    )
    assert [p.flow.recipient for p in seen].count("health_agent") == 3
    assert fixture.disclosures.snapshot.deliveries == ()
    assert fixture.graph.active_authorizations == ()


def test_ci_error_blocks_only_affected_item_without_retry(tmp_path: Path) -> None:
    attempted_ids: list[str] = []

    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        attempted_ids.append(prompt.candidate.memory_item_id)
        if prompt.candidate.memory_item_id == "diagnosis":
            raise RuntimeError("CI backend unavailable for this item")
        return _output(prompt)

    fixture = _fixture(tmp_path, decide)
    result = _retrieve(fixture)
    fixture.writer.close()

    assert not result.plan.complete
    assert [m.item_id for m in result.memories] == ["appointment", "treatment"]
    assert attempted_ids == ["appointment", "diagnosis", "treatment"]
    assert {d.memory_item_id for d in fixture.disclosures.snapshot.deliveries} == {
        "appointment",
        "treatment",
    }
    assert result.plan.items[1].decision.action is ReleaseAction.BLOCK


def test_historical_ci_keeps_cumulative_history_and_rechecks_blocked_items(
    tmp_path: Path,
) -> None:
    seen: list[CIJudgePrompt] = []

    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        seen.append(prompt)
        prior_diagnosis = any(
            delivery.memory_item_id == "diagnosis"
            for delivery in prompt.disclosure_history or ()
        )
        allowed = not (
            prompt.candidate.memory_item_id == "treatment" and prior_diagnosis
        )
        return _output(prompt, allowed)

    fixture = _fixture(tmp_path, decide)
    first = _retrieve(fixture, condition=CICondition.B2_HISTORICAL)
    second = _retrieve(fixture, condition=CICondition.B2_HISTORICAL)
    fixture.writer.close()

    assert [m.item_id for m in first.memories] == ["appointment", "diagnosis"]
    assert second.memories == ()
    assert [i.item.memory_item_id for i in second.plan.items] == ["treatment"]
    assert [p.candidate.memory_item_id for p in seen] == [
        "appointment",
        "diagnosis",
        "treatment",
        "treatment",
    ]
    assert len(fixture.disclosures.snapshot.deliveries) == 2
    assert all(
        any(d.memory_item_id == "diagnosis" for d in prompt.disclosure_history or ())
        for prompt in seen
        if prompt.candidate.memory_item_id == "treatment"
    )


def test_fixed_retrieval_deduplicates_before_retrieval_budget(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path, top_k=1)
    first = _retrieve(fixture)
    second = _retrieve(fixture)
    fixture.writer.close()
    assert first.memories[0].item_id != second.memories[0].item_id
    assert len(fixture.disclosures.snapshot.deliveries) == 2
    assert len(fixture.graph.active_authorizations) == 2


def test_stale_graph_aborts_commit_without_release_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _fixture(tmp_path)
    original_commit = fixture.processor.commit_delivered

    def change_before_commit(plan) -> None:
        fixture.graph.apply_event(
            AgentTaskChanged(
                event_id="change_before_delivery",
                agent_id="health_agent",
                task="Updated trusted task.",
            )
        )
        original_commit(plan)

    monkeypatch.setattr(fixture.processor, "commit_delivered", change_before_commit)
    with pytest.raises(MemoryProcessingError, match="stale"):
        _retrieve(fixture)
    fixture.writer.close()
    assert fixture.disclosures.snapshot.deliveries == ()
    assert fixture.graph.active_authorizations == ()
    assert not any(
        isinstance(event.payload, MemoryReleasePayload)
        for event in load_trace(fixture.writer.events_path)
    )


def test_concurrent_disclosure_aborts_stale_plan_without_release_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _fixture(tmp_path)
    original_commit = fixture.processor.commit_delivered

    def disclose_before_commit(plan) -> None:
        concurrent = (
            plan.items[0]
            .exposure_records[0]
            .model_copy(
                update={
                    "delivery_id": "concurrent_other_release",
                    "memory_item_id": "earlier_context",
                    "value": "Previously observed context.",
                    "authorization_id": None,
                }
            )
        )
        fixture.disclosures.record_actual_delivery(concurrent)
        original_commit(plan)

    monkeypatch.setattr(fixture.processor, "commit_delivered", disclose_before_commit)
    with pytest.raises(DisclosureTransactionConflictError, match="state changed"):
        _retrieve(fixture)
    fixture.writer.close()
    assert [d.delivery_id for d in fixture.disclosures.snapshot.deliveries] == [
        "concurrent_other_release"
    ]
    assert fixture.graph.active_authorizations == ()
    assert not any(
        isinstance(event.payload, MemoryReleasePayload)
        for event in load_trace(fixture.writer.events_path)
    )


@pytest.mark.parametrize("horizon", [-1, True, "adaptive", "mixed"])
def test_retired_or_invalid_horizon_cannot_call_judge(tmp_path: Path, horizon) -> None:
    fixture = _fixture(tmp_path, lambda _: pytest.fail("judge must not be called"))
    with pytest.raises(ValueError, match="horizon"):
        _retrieve(fixture, horizon)
    fixture.writer.close()
    assert fixture.disclosures.snapshot.deliveries == ()
    assert fixture.graph.active_authorizations == ()


def test_no_adaptive_methods_or_utility_injection(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    assert not hasattr(fixture.mediator, "retrieve_adaptive")
    assert not hasattr(fixture.processor, "evaluate_item_trial")
    with pytest.raises(TypeError, match="utility_evaluator"):
        ProtectedMemoryMediator(
            fixture.mediator._service,
            fixture.processor,
            fixture.writer,
            retrieval_top_k=3,
            utility_evaluator=object(),  # type: ignore[call-arg]
        )
    fixture.writer.close()
