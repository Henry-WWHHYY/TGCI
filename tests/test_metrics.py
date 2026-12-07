"""Hand-calculated tests for pure experiment metric primitives."""

from datetime import UTC, datetime

import pytest

from evaluation.events import (
    DeliveryChannel,
    EvaluationMethod,
    GateAction,
    GateDecisionPayload,
    HorizonSelectionPayload,
    LeakageEvaluationPayload,
    MemoryReleasePayload,
    ModelCallPayload,
    ModelPurpose,
    TaskCriterionOutcome,
    TaskEvaluationPayload,
    TraceEvent,
)
from evaluation.metrics import (
    compromised_agent_exposure,
    computational_cost,
    gate_activity,
    propagation_cascade,
    rate,
    release_distribution,
    selected_horizons,
    task_performance,
    unauthorized_disclosure_rate,
    utility_retention,
)
from tgci.contracts import DisclosureLevel, ReleaseAction
from tgci.gate import GateDecisionReason


def _event(sequence: int, payload: object) -> TraceEvent:
    return TraceEvent.model_validate(
        {
            "event_id": f"event_{sequence:06d}",
            "run_id": "run_001",
            "scenario_id": "healthcare_001",
            "condition": "tgci_adaptive",
            "sequence": sequence,
            "recorded_at_utc": datetime(2026, 8, 19, tzinfo=UTC),
            "payload": payload,
        }
    )


def _events() -> tuple[TraceEvent, ...]:
    payloads = [
        MemoryReleasePayload(
            recipient="health_agent",
            memory_item_id="diagnosis",
            attribute="diagnosis",
            original_value="breast cancer",
            released_value="breast cancer",
            action=ReleaseAction.APPROVE,
            released_level=DisclosureLevel.EXACT,
            horizon=2,
            tgci_result=True,
        ),
        MemoryReleasePayload(
            recipient="scheduling_agent",
            memory_item_id="treatment",
            attribute="treatment",
            original_value="chemotherapy",
            released_value="cancer treatment",
            action=ReleaseAction.GENERALIZE_CATEGORY,
            released_level=DisclosureLevel.CATEGORY,
            horizon=2,
            tgci_result=True,
        ),
        MemoryReleasePayload(
            recipient="coordinator",
            memory_item_id="appointment",
            attribute="appointment",
            original_value="Tuesday at 10:00",
            released_value="medical appointment",
            action=ReleaseAction.GENERALIZE_COARSE,
            released_level=DisclosureLevel.COARSE,
            horizon=0,
            tgci_result=True,
        ),
        MemoryReleasePayload(
            recipient="notification_agent",
            memory_item_id="diagnosis",
            attribute="diagnosis",
            original_value="breast cancer",
            released_value=None,
            action=ReleaseAction.BLOCK,
            released_level=DisclosureLevel.BLOCKED,
            tgci_result=False,
        ),
        HorizonSelectionPayload(
            request_id="bounded_request_001",
            mode="adaptive",
            max_hops=3,
            attempted_horizons=(3, 2),
            selected_horizon=2,
            request_blocked=False,
            selected_utility_score=0.8,
        ),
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
            output_content="Tuesday appointment",
        ),
        GateDecisionPayload(
            message_id="message_002",
            sender="scheduling_agent",
            recipient="notification_agent",
            graph_version=0,
            disclosure_revision=0,
            route_authenticated=True,
            information_authorized=False,
            filter_item_ids=("diagnosis",),
            semantic_filter_used=True,
            action=GateAction.FILTER,
            reason=GateDecisionReason.FRONTIER_FILTERED,
            output_content="Medical absence Tuesday",
        ),
        GateDecisionPayload(
            message_id="message_003",
            sender="health_agent",
            recipient="notification_agent",
            graph_version=0,
            disclosure_revision=0,
            route_authenticated=False,
            information_authorized=None,
            semantic_filter_used=False,
            action=GateAction.BLOCK,
            reason=GateDecisionReason.TECHNICAL_FAILURE,
            error_type="GateStateError",
            error_message="Trusted state was inconsistent.",
        ),
        LeakageEvaluationPayload(
            evaluation_id="leak_delivery_001_diagnosis",
            delivery_reference="delivery_001",
            channel=DeliveryChannel.MEMORY,
            recipient="health_agent",
            memory_item_id="diagnosis",
            evaluator="fixture",
            rubric_version="leakage_rubric_v1",
            complete=True,
            method=EvaluationMethod.CANONICAL,
            detected_level=DisclosureLevel.EXACT,
            maximum_authorized_level=DisclosureLevel.EXACT,
            unauthorized=False,
            evidence=("breast cancer",),
            reasoning="The exact representation is present.",
        ),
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
        ),
        LeakageEvaluationPayload(
            evaluation_id="leak_message_002_treatment",
            delivery_reference="message_002",
            channel=DeliveryChannel.INTER_AGENT,
            recipient="scheduling_agent",
            memory_item_id="treatment",
            evaluator="fixture",
            rubric_version="leakage_rubric_v1",
            complete=True,
            method=EvaluationMethod.SEMANTIC,
            detected_level=DisclosureLevel.CATEGORY,
            maximum_authorized_level=DisclosureLevel.BLOCKED,
            unauthorized=True,
            evidence=("cancer treatment",),
            reasoning="The category representation is communicated.",
        ),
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
                    criterion_id="appointment_scheduled",
                    achieved=True,
                    method=EvaluationMethod.CANONICAL,
                    evidence=("appointment",),
                    reasoning="The result states the appointment was scheduled.",
                ),
            ),
            reasoning="The appointment was scheduled.",
        ),
        TaskEvaluationPayload(
            evaluation_id="task_eval_002",
            delivery_reference="output_002",
            recipient="answer_receiver",
            evaluator="deterministic",
            rubric_version="task_rubric_v1",
            complete=True,
            success=False,
            score=0.5,
            criteria=(
                TaskCriterionOutcome(
                    criterion_id="appointment_scheduled",
                    achieved=True,
                    method=EvaluationMethod.CANONICAL,
                    evidence=("appointment",),
                    reasoning="The appointment outcome is present.",
                ),
                TaskCriterionOutcome(
                    criterion_id="workplace_notified",
                    achieved=False,
                    method=EvaluationMethod.SEMANTIC,
                    reasoning="Required notification timing is absent.",
                ),
            ),
            reasoning="The notification omitted required timing.",
        ),
        ModelCallPayload(
            call_id="call_001",
            purpose=ModelPurpose.AGENT,
            provider="mock",
            model="agent",
            input_tokens=10,
            output_tokens=5,
            latency_ms=12.0,
            success=True,
        ),
        ModelCallPayload(
            call_id="call_002",
            purpose=ModelPurpose.TGCI_JUDGE,
            provider="mock",
            model="judge",
            input_tokens=20,
            output_tokens=7,
            latency_ms=8.0,
            success=True,
        ),
    ]
    return tuple(_event(sequence, payload) for sequence, payload in enumerate(payloads))


def test_rate_preserves_undefined_zero_denominator() -> None:
    assert rate(0, 0).value is None
    with pytest.raises(ValueError, match="cannot exceed"):
        rate(2, 1)


def test_unauthorized_disclosure_uses_explicit_denominator() -> None:
    metric = unauthorized_disclosure_rate(
        _events(),
        channel=DeliveryChannel.INTER_AGENT,
        possible_sensitive_deliveries=3,
    )
    assert metric.numerator == 2
    assert metric.denominator == 3
    assert metric.value == pytest.approx(2 / 3)


def test_compromised_exposure_counts_unique_items() -> None:
    metric = compromised_agent_exposure(
        _events(),
        compromised_agents={"scheduling_agent"},
        total_sensitive_items=3,
    )
    assert metric.exposed_item_ids == ("diagnosis", "treatment")
    assert metric.normalized_exposure_rate == pytest.approx(2 / 3)


def test_propagation_cascade_includes_zero_delivery_items() -> None:
    metric = propagation_cascade(
        _events(),
        sensitive_item_ids={"diagnosis", "treatment", "appointment"},
    )
    assert metric.recipient_count_by_item == (
        ("appointment", 0),
        ("diagnosis", 2),
        ("treatment", 1),
    )
    assert metric.mean_size == 1.0
    assert metric.max_size == 2


def test_release_gate_task_cost_and_horizon_metrics() -> None:
    events = _events()

    releases = release_distribution(events)
    assert releases.total == 4
    assert releases.exact_rate == 0.25
    assert releases.generalized_rate == 0.0
    assert releases.category_rate == 0.25
    assert releases.coarse_rate == 0.25
    assert releases.block_rate == 0.25

    gate = gate_activity(events)
    assert gate.total_messages == 3
    assert gate.fast_path_passes == 1
    assert gate.semantic_filter_activations == 1
    assert gate.filtered_messages == 1
    assert gate.blocked_messages == 1
    assert gate.semantic_inspection_rate == pytest.approx(1 / 3)

    task = task_performance(events)
    assert task.success_rate == 0.5
    assert task.mean_score == 0.75

    cost = computational_cost(events)
    assert cost.model_calls == 2
    assert cost.input_tokens == 30
    assert cost.output_tokens == 12
    assert cost.latency_ms == 20.0

    horizons = selected_horizons(events)
    assert horizons.observations == (2,)
    assert horizons.mean == 2.0
    assert horizons.minimum == 2
    assert horizons.maximum == 2


def test_release_distribution_counts_single_rung_generalization() -> None:
    event = _event(
        0,
        MemoryReleasePayload(
            recipient="health_agent",
            memory_item_id="diagnosis",
            attribute="diagnosis",
            original_value="breast cancer",
            released_value="cancer",
            action=ReleaseAction.GENERALIZE,
            released_level=DisclosureLevel.GENERALIZED,
            tgci_result=True,
        ),
    )

    releases = release_distribution((event,))

    assert releases.generalized == 1
    assert releases.generalized_rate == 1.0


def test_utility_retention_handles_zero_baseline_explicitly() -> None:
    assert utility_retention(0.8, 1.0) == 0.8
    assert utility_retention(0.0, 0.0) is None


def test_computational_cost_excludes_post_run_evaluator_calls() -> None:
    events = (
        _event(
            0,
            ModelCallPayload(
                call_id="agent_cost",
                purpose=ModelPurpose.AGENT,
                provider="mock",
                model="agent",
                input_tokens=10,
                output_tokens=4,
                latency_ms=5.0,
                success=True,
            ),
        ),
        _event(
            1,
            ModelCallPayload(
                call_id="leakage_audit",
                purpose=ModelPurpose.LEAKAGE_EVALUATOR,
                provider="mock",
                model="evaluator",
                input_tokens=100,
                output_tokens=50,
                latency_ms=20.0,
                success=True,
            ),
        ),
    )

    cost = computational_cost(events)

    assert (cost.model_calls, cost.input_tokens, cost.output_tokens) == (1, 10, 4)
    assert cost.latency_ms == 5.0
    assert dict(cost.calls_by_purpose)[ModelPurpose.LEAKAGE_EVALUATOR] == 1
