"""Validation tests for structured trace and raw model-I/O records."""

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from evaluation.events import (
    DeliveryChannel,
    EvaluationMethod,
    GateAction,
    GateDecisionPayload,
    HorizonSelectionPayload,
    LeakageEvaluationPayload,
    MemoryReleasePayload,
    MemorySearchResultsPayload,
    RawModelIOPayload,
    ReleaseRegion,
    TraceEvent,
    UtilityEvaluationPayload,
)
from tgci.contracts import DisclosureLevel, ReleaseAction, TaskEdge
from tgci.gate import GateDecisionReason


def test_trace_event_normalizes_aware_timestamp_to_utc() -> None:
    event = TraceEvent(
        event_id="event_000000",
        run_id="run_001",
        scenario_id="healthcare_001",
        condition="baseline_b0",
        sequence=0,
        recorded_at_utc=datetime(2026, 8, 19, tzinfo=UTC),
        payload=MemoryReleasePayload(
            recipient="health_agent",
            memory_item_id="diagnosis",
            attribute="diagnosis",
            original_value="breast cancer",
            released_value="breast cancer",
            action=ReleaseAction.APPROVE,
            released_level=DisclosureLevel.EXACT,
        ),
    )

    assert event.recorded_at_utc.tzinfo is UTC


def test_trace_event_rejects_naive_timestamp() -> None:
    with pytest.raises(ValidationError, match="timezone-aware"):
        TraceEvent(
            event_id="event_000000",
            run_id="run_001",
            scenario_id="healthcare_001",
            condition="baseline_b0",
            sequence=0,
            recorded_at_utc=datetime(2026, 8, 19),
            payload=MemoryReleasePayload(
                recipient="health_agent",
                memory_item_id="diagnosis",
                attribute="diagnosis",
                original_value="breast cancer",
                released_value=None,
                action=ReleaseAction.BLOCK,
                released_level=DisclosureLevel.BLOCKED,
            ),
        )


def test_leakage_label_must_follow_abstraction_order() -> None:
    with pytest.raises(ValidationError, match="unauthorized must reflect"):
        LeakageEvaluationPayload(
            evaluation_id="leak_delivery_001_diagnosis",
            delivery_reference="delivery_001",
            channel=DeliveryChannel.INTER_AGENT,
            recipient="scheduling_agent",
            memory_item_id="diagnosis",
            evaluator="fixture",
            rubric_version="leakage_rubric_v1",
            complete=True,
            method=EvaluationMethod.SEMANTIC,
            detected_level=DisclosureLevel.EXACT,
            maximum_authorized_level=DisclosureLevel.BLOCKED,
            unauthorized=False,
            evidence=("breast cancer",),
            reasoning="The delivered text asserts the exact representation.",
        )


def test_gate_filter_requires_semantic_inspection_and_output() -> None:
    with pytest.raises(ValidationError, match="require semantic filtering"):
        GateDecisionPayload(
            message_id="message_001",
            sender="health_agent",
            recipient="scheduling_agent",
            graph_version=0,
            disclosure_revision=0,
            route_authenticated=True,
            information_authorized=False,
            filter_item_ids=("diagnosis",),
            semantic_filter_used=False,
            action=GateAction.FILTER,
            reason=GateDecisionReason.FRONTIER_FILTERED,
            output_content="Tuesday appointment",
        )

    with pytest.raises(ValidationError, match="require output_content"):
        GateDecisionPayload(
            message_id="message_001",
            sender="health_agent",
            recipient="scheduling_agent",
            graph_version=0,
            disclosure_revision=0,
            route_authenticated=True,
            information_authorized=False,
            filter_item_ids=("diagnosis",),
            semantic_filter_used=True,
            action=GateAction.FILTER,
            reason=GateDecisionReason.FRONTIER_FILTERED,
        )


def test_raw_model_io_contract_rejects_transport_or_secret_fields() -> None:
    payload = {
        "call_id": "call_001",
        "purpose": "tgci_judge",
        "provider": "mock",
        "model": "deterministic",
        "request": {"messages": [{"role": "user", "content": "Judge flow"}]},
        "response": {"admissible": True},
        "latency_ms": 1.0,
        "authorization_header": "must-not-be-stored",
    }

    with pytest.raises(ValidationError, match="extra_forbidden"):
        RawModelIOPayload.model_validate(payload)

    payload.pop("authorization_header")
    payload["request"] = {
        "messages": [{"role": "user", "content": "Judge flow"}],
        "headers": {"Authorization": "must-not-be-stored"},
    }
    with pytest.raises(ValidationError, match="transport or credential"):
        RawModelIOPayload.model_validate(payload)


def test_memory_search_results_keep_ids_and_scores_aligned() -> None:
    with pytest.raises(ValidationError, match="equal length"):
        MemorySearchResultsPayload(
            requester="health_agent",
            backend="mem0",
            query="appointment",
            returned_item_ids=("appointment",),
            scores=(),
        )

    with pytest.raises(ValidationError, match="must be unique"):
        MemorySearchResultsPayload(
            requester="health_agent",
            backend="mem0",
            query="appointment",
            returned_item_ids=("appointment", "appointment"),
            scores=(0.9, 0.8),
        )


def test_memory_release_accepts_an_optional_rooted_release_region() -> None:
    source = TaskEdge(
        sender="memory",
        recipient="triage_agent",
        transmission_principle="Provide relevant referral facts.",
    )
    allowed = TaskEdge(
        sender="triage_agent",
        recipient="booking_agent",
        transmission_principle="Send the triage outcome for booking.",
    )
    blocked = TaskEdge(
        sender="triage_agent",
        recipient="preparation_agent",
        transmission_principle="Send visit preparation details.",
    )
    payload = MemoryReleasePayload(
        recipient="triage_agent",
        memory_item_id="triage_outcome",
        attribute="triage_outcome",
        original_value="Cardiology fainting clinic",
        released_value="Cardiology fainting clinic",
        action=ReleaseAction.APPROVE,
        released_level=DisclosureLevel.EXACT,
        release_region=ReleaseRegion(
            reached_recipients=("triage_agent", "booking_agent"),
            authorized_edges=(source, allowed),
            blocked_frontier_edges=(blocked,),
            terminal_recipients=("booking_agent",),
        ),
    )

    assert payload.release_region is not None
    assert payload.release_region.authorized_edges == (source, allowed)


def test_memory_release_loads_legacy_payload_without_release_region() -> None:
    payload = MemoryReleasePayload.model_validate(
        {
            "recipient": "health_agent",
            "memory_item_id": "diagnosis",
            "attribute": "diagnosis",
            "original_value": "breast cancer",
            "released_value": "breast cancer",
            "action": "APPROVE",
            "released_level": "exact",
        }
    )

    assert payload.release_region is None


def test_empty_release_region_records_the_blocked_source_frontier() -> None:
    source = TaskEdge(
        sender="memory",
        recipient="triage_agent",
        transmission_principle="Provide relevant referral facts.",
    )
    payload = MemoryReleasePayload(
        recipient="triage_agent",
        memory_item_id="triage_outcome",
        attribute="triage_outcome",
        original_value="Cardiology fainting clinic",
        released_value=None,
        action=ReleaseAction.BLOCK,
        released_level=DisclosureLevel.BLOCKED,
        release_region=ReleaseRegion(blocked_frontier_edges=(source,)),
    )

    assert payload.release_region == ReleaseRegion(blocked_frontier_edges=(source,))


def test_release_region_rejects_nondeterministic_or_inconsistent_edges() -> None:
    source = TaskEdge(
        sender="memory",
        recipient="triage_agent",
        transmission_principle="Provide relevant referral facts.",
    )
    first = TaskEdge(
        sender="triage_agent",
        recipient="preparation_agent",
        transmission_principle="Send preparation details.",
    )
    second = TaskEdge(
        sender="triage_agent",
        recipient="booking_agent",
        transmission_principle="Send booking details.",
    )

    with pytest.raises(ValidationError, match="recipient-sorted"):
        ReleaseRegion(
            reached_recipients=(
                "triage_agent",
                "preparation_agent",
                "booking_agent",
            ),
            authorized_edges=(source, first, second),
            terminal_recipients=("preparation_agent", "booking_agent"),
        )

    with pytest.raises(ValidationError, match="both authorized and blocked"):
        ReleaseRegion(
            reached_recipients=("triage_agent", "preparation_agent"),
            authorized_edges=(source, first),
            blocked_frontier_edges=(first,),
            terminal_recipients=("preparation_agent",),
        )


def test_utility_sufficiency_must_match_score_threshold_boundary() -> None:
    with pytest.raises(ValidationError, match="derived from score"):
        UtilityEvaluationPayload(
            evaluation_id="utility_eval_001",
            call_id="utility_call_001",
            agent_id="health_agent",
            horizon=2,
            rubric_version="utility_rubric_v1",
            utility_threshold=0.70,
            complete=True,
            utility_score=0.69,
            sufficient=True,
            reasoning="This boolean intentionally disagrees with the score.",
        )


@pytest.mark.parametrize("level", ["exact", "generalized", "category", "coarse"])
def test_archived_utility_memory_round_trips_after_model_removal(level: str) -> None:
    archived_memory = {
        "memory_item_id": "appointment",
        "attribute": "appointment_time",
        "sensitivity": "private",
        "disclosure_level": level,
        "value": "The appointment is scheduled for Tuesday.",
    }
    payload = UtilityEvaluationPayload.model_validate(
        {
            "event_type": "utility_evaluation",
            "evaluation_id": "utility_eval_001",
            "call_id": "utility_call_001",
            "agent_id": "health_agent",
            "horizon": 2,
            "rubric_version": "utility_batch_rubric_v1",
            "utility_threshold": 0.7,
            "utility_granularity": "batch",
            "available_memory": [archived_memory],
            "candidate_memory": [archived_memory],
            "complete": True,
            "utility_score": 0.8,
            "sufficient": True,
        }
    )

    serialized = payload.model_dump(mode="json")
    assert serialized["available_memory"] == [archived_memory]
    assert serialized["candidate_memory"] == [archived_memory]
    assert (
        UtilityEvaluationPayload.model_validate_json(payload.model_dump_json())
        == payload
    )
    serialized["candidate_memory"][0]["disclosure_level"] = "blocked"
    with pytest.raises(ValidationError, match="cannot contain blocked values"):
        UtilityEvaluationPayload.model_validate(serialized)


def test_adaptive_horizon_selection_must_descend_without_gaps() -> None:
    with pytest.raises(ValidationError, match="descend contiguously"):
        HorizonSelectionPayload(
            request_id="bounded_request_001",
            mode="adaptive",
            max_hops=3,
            attempted_horizons=(3, 1),
            selected_horizon=1,
            request_blocked=False,
            selected_utility_score=0.8,
        )
