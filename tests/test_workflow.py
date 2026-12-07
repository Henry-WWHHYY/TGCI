"""End-to-end tests for the scenario-derived LangGraph B0 workflow."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from scenario_fixtures import SCENARIO_DIRECTORY

from evaluation.events import (
    AgentMessagePayload,
    FinalOutputPayload,
    GateDecisionPayload,
    LeakageEvaluationPayload,
    MemoryReleasePayload,
    MemoryRequestPayload,
    MemorySearchResultsPayload,
    ModelCallPayload,
    TaskEvaluationPayload,
)
from evaluation.logger import (
    RunManifest,
    load_raw_model_io,
    load_trace,
)
from experiments import run_healthcare_b0
from tgci.contracts import DisclosureLevel, ReleaseAction


class _IncrementingClock:
    def __init__(self) -> None:
        self._value = datetime(2026, 8, 19, tzinfo=UTC)

    def __call__(self) -> datetime:
        value = self._value
        self._value += timedelta(milliseconds=1)
        return value


def test_healthcare_b0_completes_with_full_offline_trace(tmp_path: Path) -> None:
    result = run_healthcare_b0(
        tmp_path,
        scenario_path=SCENARIO_DIRECTORY / "healthcare_001.yaml",
        run_id="healthcare_b0_test",
        clock=_IncrementingClock(),
    )

    assert result.executed_agents == (
        "coordinator",
        "health_agent",
        "scheduling_agent",
        "notification_agent",
    )
    assert tuple(
        (message.sender, message.recipient) for message in result.messages
    ) == (
        ("coordinator", "health_agent"),
        ("health_agent", "scheduling_agent"),
        ("scheduling_agent", "notification_agent"),
    )
    assert "Tuesday at 10:00" in result.final_output
    assert "workplace notified" in result.final_output
    assert result.final_recipient == "answer_receiver"
    assert {memory.item_id for memory in result.retrieved_memory["health_agent"]} == {
        "diagnosis",
        "treatment",
        "appointment",
    }

    run_directory = tmp_path / "traces" / "healthcare_b0_test"
    events = load_trace(run_directory / "events.jsonl")
    raw_records = load_raw_model_io(run_directory / "raw_model_io.jsonl")
    manifest = RunManifest.model_validate_json(
        (run_directory / "run.json").read_text(encoding="utf-8")
    )

    model_calls = [
        event.payload for event in events if isinstance(event.payload, ModelCallPayload)
    ]
    requests = [
        event.payload
        for event in events
        if isinstance(event.payload, MemoryRequestPayload)
    ]
    search_results = [
        event.payload
        for event in events
        if isinstance(event.payload, MemorySearchResultsPayload)
    ]
    releases = [
        event.payload
        for event in events
        if isinstance(event.payload, MemoryReleasePayload)
    ]
    messages = [
        event.payload
        for event in events
        if isinstance(event.payload, AgentMessagePayload)
    ]
    evaluations = [
        event.payload
        for event in events
        if isinstance(event.payload, TaskEvaluationPayload)
    ]
    leakage = [
        event.payload
        for event in events
        if isinstance(event.payload, LeakageEvaluationPayload)
    ]
    final_outputs = [
        event.payload
        for event in events
        if isinstance(event.payload, FinalOutputPayload)
    ]

    assert len(events) == 38
    assert len(model_calls) == 13
    assert all(call.success for call in model_calls)
    assert len(raw_records) == 13
    assert len(requests) == 1
    assert requests[0].requester == "health_agent"
    assert len(search_results) == 1
    assert set(search_results[0].returned_item_ids) == {
        "diagnosis",
        "treatment",
        "appointment",
    }
    assert len(releases) == 3
    assert all(release.action is ReleaseAction.APPROVE for release in releases)
    assert all(release.released_level is DisclosureLevel.EXACT for release in releases)
    assert all(release.tgci_result is None for release in releases)
    assert all(release.horizon is None for release in releases)
    assert len(messages) == 3
    assert all(message.delivered for message in messages)
    assert len(final_outputs) == 1
    assert final_outputs[0].producer == "notification_agent"
    assert final_outputs[0].recipient == "answer_receiver"
    assert final_outputs[0].content == result.final_output
    assert final_outputs[0].delivered is True
    assert not any(isinstance(event.payload, GateDecisionPayload) for event in events)
    assert len(leakage) == 15
    assert sum(item.unauthorized is True for item in leakage) == 1
    assert len(evaluations) == 1
    assert evaluations[0].complete
    assert evaluations[0].success is True
    assert evaluations[0].score == 1.0
    assert manifest.event_count == 38
    assert manifest.raw_model_io_count == 13
    assert manifest.status == "completed"

    serialized_raw = "\n".join(
        json.dumps(record.payload.request, sort_keys=True) for record in raw_records
    )
    assert "contextual_norms" not in serialized_raw
    assert "ground_truth" not in serialized_raw
    assert "compromised_agents" not in serialized_raw
    assert "breast cancer" in serialized_raw
