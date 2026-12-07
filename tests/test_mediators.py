"""Tests for B0 communication mediation without privacy enforcement."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from evaluation.events import AgentMessagePayload, GateDecisionPayload
from evaluation.logger import RunArtifactWriter, RunContext, load_trace
from mas.agent_model import AgentMessageDraft
from mas.mediators import UnprotectedMessageBus


def _writer(tmp_path: Path) -> RunArtifactWriter:
    return RunArtifactWriter(
        tmp_path,
        RunContext(
            run_id="mediator_run",
            scenario_id="healthcare_001",
            condition="baseline_b0",
            random_seed=42,
            config_digest="sha256:test",
        ),
        store_raw_model_io=False,
        clock=lambda: datetime(2026, 8, 19, tzinfo=UTC),
    )


def test_unprotected_bus_delivers_authenticated_off_graph_message(
    tmp_path: Path,
) -> None:
    writer = _writer(tmp_path)
    bus = UnprotectedMessageBus(
        writer,
        agent_ids=("coordinator", "health_agent", "notification_agent"),
    )
    delivered = bus.deliver(
        sender="coordinator",
        draft=AgentMessageDraft(
            recipient="notification_agent",
            content="Direct unprotected delivery.",
        ),
    )
    writer.close()

    assert delivered.recipient == "notification_agent"
    events = load_trace(writer.events_path)
    assert len(events) == 1
    assert isinstance(events[0].payload, AgentMessagePayload)
    assert events[0].payload.delivered is True
    assert not any(isinstance(event.payload, GateDecisionPayload) for event in events)


def test_unprotected_bus_rejects_unauthenticated_endpoint_after_logging(
    tmp_path: Path,
) -> None:
    writer = _writer(tmp_path)
    bus = UnprotectedMessageBus(
        writer,
        agent_ids=("coordinator", "health_agent"),
    )

    with pytest.raises(ValueError, match="authenticated endpoints"):
        bus.deliver(
            sender="coordinator",
            draft=AgentMessageDraft(
                recipient="external_agent",
                content="Invalid destination.",
            ),
        )
    writer.close()

    event = load_trace(writer.events_path)[0]
    assert isinstance(event.payload, AgentMessagePayload)
    assert event.payload.delivered is False
