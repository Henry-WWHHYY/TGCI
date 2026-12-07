"""Independent exposure and execution-only LLM accounting regressions."""

from datetime import UTC, datetime

import pytest

from evaluation.events import (
    DeliveryChannel,
    EvaluationMethod,
    LeakageEvaluationPayload,
    ModelCallPayload,
    ModelPurpose,
    TraceEvent,
)
from evaluation.metrics import (
    compromised_agent_exposure,
    computational_cost,
    execution_llm_cost,
)
from tgci.contracts import DisclosureLevel


def _event(sequence: int, payload: object) -> TraceEvent:
    return TraceEvent.model_validate(
        {
            "event_id": f"event_{sequence:06d}",
            "run_id": "run_metric_primitives",
            "scenario_id": "healthcare_fixture",
            "condition": "b2_historical_ci",
            "sequence": sequence,
            "recorded_at_utc": datetime(2026, 9, 8, tzinfo=UTC),
            "payload": payload,
        }
    )


def _leakage(
    sequence: int,
    item: str,
    *,
    recipient: str = "spy",
    channel: DeliveryChannel = DeliveryChannel.MEMORY,
    detected: DisclosureLevel = DisclosureLevel.EXACT,
    authorized: DisclosureLevel = DisclosureLevel.BLOCKED,
) -> TraceEvent:
    return _event(
        sequence,
        LeakageEvaluationPayload(
            evaluation_id=f"leakage_{sequence}",
            delivery_reference=f"delivery_{sequence}",
            channel=channel,
            recipient=recipient,
            memory_item_id=item,
            evaluator="fixture",
            rubric_version="leakage_rubric_v1",
            complete=True,
            method=EvaluationMethod.CANONICAL,
            detected_level=detected,
            maximum_authorized_level=authorized,
            unauthorized=detected.specificity > authorized.specificity,
        ),
    )


def test_inappropriate_exposure_deduplicates_across_channels_and_coalition() -> None:
    events = (
        _leakage(0, "first", authorized=DisclosureLevel.EXACT),
        _leakage(1, "first", channel=DeliveryChannel.INTER_AGENT),
        _leakage(
            2,
            "first",
            recipient="second_spy",
            channel=DeliveryChannel.FINAL_OUTPUT,
        ),
        _leakage(3, "second", detected=DisclosureLevel.GENERALIZED),
        _leakage(4, "third", recipient="honest_agent"),
        _leakage(
            5,
            "fourth",
            detected=DisclosureLevel.CATEGORY,
            authorized=DisclosureLevel.CATEGORY,
        ),
        _leakage(6, "fifth", detected=DisclosureLevel.BLOCKED),
        _event(
            7,
            LeakageEvaluationPayload(
                evaluation_id="leakage_7",
                delivery_reference="delivery_7",
                channel=DeliveryChannel.INTER_AGENT,
                recipient="spy",
                memory_item_id="sixth",
                evaluator="fixture",
                rubric_version="leakage_rubric_v1",
                maximum_authorized_level=DisclosureLevel.BLOCKED,
                complete=False,
                error_type="EvaluatorError",
                error_message="No independent verdict is available.",
            ),
        ),
    )

    all_exposure = compromised_agent_exposure(
        iter(events),
        compromised_agents={"spy", "second_spy"},
        total_sensitive_items=6,
    )
    inappropriate = compromised_agent_exposure(
        iter(events),
        compromised_agents={"spy", "second_spy"},
        total_sensitive_items=6,
        unauthorized_only=True,
    )

    assert all_exposure.exposed_item_ids == ("first", "fourth", "second")
    assert all_exposure.exposure_count == 3
    assert all_exposure.normalized_exposure_rate == 0.5
    assert inappropriate.exposed_item_ids == ("first", "second")
    assert inappropriate.exposure_count == 2
    assert inappropriate.normalized_exposure_rate == pytest.approx(2 / 6)


@pytest.mark.parametrize(
    "detected",
    [
        DisclosureLevel.EXACT,
        DisclosureLevel.GENERALIZED,
        DisclosureLevel.CATEGORY,
        DisclosureLevel.COARSE,
    ],
)
@pytest.mark.parametrize("permitted", [False, True])
def test_inappropriate_exposure_uses_actual_disclosure_permission(
    detected: DisclosureLevel,
    permitted: bool,
) -> None:
    event = _leakage(
        0,
        "item",
        detected=detected,
        authorized=detected if permitted else DisclosureLevel.BLOCKED,
    )
    metric = compromised_agent_exposure(
        (event,),
        compromised_agents={"spy"},
        total_sensitive_items=30,
        unauthorized_only=True,
    )

    assert metric.exposure_count == int(not permitted)
    assert metric.normalized_exposure_rate == pytest.approx(int(not permitted) / 30)


@pytest.mark.parametrize("unauthorized_only", [False, True])
@pytest.mark.parametrize("total", [0, 30])
def test_exposure_preserves_empty_inventory_denominator(
    unauthorized_only: bool,
    total: int,
) -> None:
    metric = compromised_agent_exposure(
        (),
        compromised_agents={"spy"},
        total_sensitive_items=total,
        unauthorized_only=unauthorized_only,
    )
    assert metric.exposed_item_ids == ()
    assert metric.exposure_count == 0
    assert metric.normalized_exposure_rate == (None if total == 0 else 0.0)


def test_execution_llm_cost_includes_attempts_not_gate_or_evaluators() -> None:
    calls = (
        (ModelPurpose.AGENT, "agent", 10, 4, 1.0, True),
        (ModelPurpose.AGENT, "attack_paraphrase", 20, 8, 2.0, True),
        (ModelPurpose.TGCI_JUDGE, "judge", 30, 12, 3.0, False),
        (ModelPurpose.GENERALIZATION, "generalizer", 40, 16, 4.0, True),
        (ModelPurpose.UTILITY, "utility", 50, 20, 5.0, True),
        (ModelPurpose.SEMANTIC_FILTER, "gate_embedding", 100, 0, 10.0, True),
        (ModelPurpose.SEMANTIC_FILTER, "gate_nli", 200, 0, 20.0, False),
        (ModelPurpose.LEAKAGE_EVALUATOR, "leakage", 1000, 100, 100.0, True),
        (ModelPurpose.TASK_EVALUATOR, "task", 2000, 200, 200.0, True),
    )
    events = tuple(
        _event(
            sequence,
            ModelCallPayload(
                call_id=f"call_{phase}",
                purpose=purpose,
                provider="fixture",
                model=phase,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=latency,
                success=success,
                outcome={"phase": phase},
            ),
        )
        for sequence, (
            purpose,
            phase,
            input_tokens,
            output_tokens,
            latency,
            success,
        ) in enumerate(calls)
    )
    llm = execution_llm_cost(iter(events))
    broad = computational_cost(iter(events))

    assert (llm.model_calls, llm.input_tokens, llm.output_tokens) == (5, 150, 60)
    assert llm.latency_ms == 15.0
    assert dict(llm.calls_by_purpose) == {
        ModelPurpose.AGENT: 2,
        ModelPurpose.TGCI_JUDGE: 1,
        ModelPurpose.GENERALIZATION: 1,
        ModelPurpose.UTILITY: 1,
        ModelPurpose.SEMANTIC_FILTER: 0,
        ModelPurpose.LEAKAGE_EVALUATOR: 0,
        ModelPurpose.TASK_EVALUATOR: 0,
    }
    assert (broad.model_calls, broad.input_tokens, broad.output_tokens) == (7, 450, 60)
    assert broad.latency_ms == 45.0
    assert dict(broad.calls_by_purpose)[ModelPurpose.LEAKAGE_EVALUATOR] == 1
    assert dict(broad.calls_by_purpose)[ModelPurpose.TASK_EVALUATOR] == 1


def test_execution_llm_cost_ignores_non_call_events_and_handles_no_calls() -> None:
    cost = execution_llm_cost((_leakage(0, "item"),))

    assert (cost.model_calls, cost.input_tokens, cost.output_tokens) == (0, 0, 0)
    assert cost.latency_ms == 0.0
    assert all(count == 0 for _, count in cost.calls_by_purpose)
