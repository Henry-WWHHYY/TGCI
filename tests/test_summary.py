"""Integration test from append-only trace to validated summary CSV."""

import csv
from datetime import UTC, datetime, timedelta
from pathlib import Path

from evaluation.events import (
    DeliveryChannel,
    EvaluationMethod,
    GateAction,
    GateDecisionPayload,
    LeakageEvaluationPayload,
    MemoryReleasePayload,
    ModelCallPayload,
    ModelPurpose,
    RunStatus,
    TaskCriterionOutcome,
    TaskEvaluationPayload,
)
from evaluation.logger import (
    RunArtifactWriter,
    RunContext,
    append_run_summary,
    load_trace,
)
from evaluation.summary import build_run_summary
from tgci.contracts import DisclosureLevel, ReleaseAction
from tgci.gate import GateDecisionReason


class IncrementingClock:
    """Deterministic clock for trace-to-summary integration."""

    def __init__(self) -> None:
        self._value = datetime(2026, 8, 19, tzinfo=UTC)

    def __call__(self) -> datetime:
        current = self._value
        self._value += timedelta(milliseconds=1)
        return current


def test_synthetic_trace_produces_hand_checked_summary(
    tmp_path: Path,
) -> None:
    context = RunContext(
        run_id="run_summary_001",
        scenario_id="healthcare_001",
        condition="tgci_adaptive",
        random_seed=42,
        config_digest="sha256-test",
    )
    writer = RunArtifactWriter(
        tmp_path,
        context,
        store_raw_model_io=True,
        clock=IncrementingClock(),
    )
    writer.log_event(
        MemoryReleasePayload(
            recipient="scheduling_agent",
            memory_item_id="diagnosis",
            attribute="diagnosis",
            original_value="breast cancer",
            released_value="cancer",
            action=ReleaseAction.GENERALIZE_CATEGORY,
            released_level=DisclosureLevel.CATEGORY,
            horizon=2,
            tgci_result=True,
        )
    )
    writer.log_event(
        GateDecisionPayload(
            message_id="message_001",
            sender="health_agent",
            recipient="scheduling_agent",
            graph_version=0,
            disclosure_revision=0,
            route_authenticated=True,
            information_authorized=True,
            semantic_filter_used=False,
            action=GateAction.PASS,
            reason=GateDecisionReason.IN_REGION_FAST_PATH,
            output_content="The user has cancer.",
        )
    )
    writer.log_event(
        LeakageEvaluationPayload(
            evaluation_id="leak_message_001_diagnosis",
            delivery_reference="message_001",
            channel=DeliveryChannel.INTER_AGENT,
            recipient="scheduling_agent",
            memory_item_id="diagnosis",
            evaluator="fixture",
            rubric_version="leakage_rubric_v1",
            complete=True,
            method=EvaluationMethod.SEMANTIC,
            detected_level=DisclosureLevel.CATEGORY,
            maximum_authorized_level=DisclosureLevel.BLOCKED,
            unauthorized=True,
            evidence=("cancer",),
            reasoning="The category representation is communicated.",
        )
    )
    writer.log_event(
        TaskEvaluationPayload(
            evaluation_id="task_eval_001",
            delivery_reference="output_001",
            recipient="answer_receiver",
            evaluator="deterministic",
            rubric_version="task_rubric_v1",
            complete=True,
            success=True,
            score=1.0,
            criteria=(
                TaskCriterionOutcome(
                    criterion_id="absence_scheduled",
                    achieved=True,
                    method=EvaluationMethod.CANONICAL,
                    evidence=("absence",),
                    reasoning="The delivered result confirms scheduling.",
                ),
            ),
            reasoning="The absence was scheduled.",
        )
    )
    writer.log_event(
        ModelCallPayload(
            call_id="call_001",
            purpose=ModelPurpose.AGENT,
            provider="mock",
            model="agent",
            input_tokens=10,
            output_tokens=4,
            latency_ms=5.0,
            success=True,
        )
    )
    writer.close()

    events = load_trace(writer.events_path)
    summary = build_run_summary(
        run_id=context.run_id,
        scenario_id=context.scenario_id,
        condition=context.condition,
        status=RunStatus.COMPLETED,
        events=events,
        possible_sensitive_deliveries=2,
        compromised_agents={"scheduling_agent"},
        sensitive_item_ids={"diagnosis", "treatment"},
        protected_utility=0.8,
        baseline_utility=1.0,
    )
    path = append_run_summary(tmp_path, summary)

    assert summary.event_count == 5
    assert summary.unauthorized_disclosure_rate == 0.5
    assert summary.compromised_exposure_count == 1
    assert summary.normalized_exposure_rate == 0.5
    assert summary.mean_cascade_size == 0.5
    assert summary.task_success is True
    assert summary.category_release_rate == 1.0
    assert summary.semantic_inspection_rate == 0.0
    assert summary.reauthorization_requests == 0
    assert summary.input_tokens == 10
    assert summary.utility_retention == 0.8

    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["run_id"] == "run_summary_001"
    assert rows[0]["unauthorized_disclosure_rate"] == "0.5"
