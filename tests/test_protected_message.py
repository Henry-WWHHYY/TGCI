"""Tests for communication-bus enforcement and gate event instrumentation."""

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from evaluation.events import (
    AgentMessagePayload,
    ErrorPayload,
    GateAction,
    GateDecisionPayload,
)
from evaluation.logger import RunArtifactWriter, RunContext, load_trace
from mas.agent_model import AgentMessageDraft
from mas.protected_message import ProtectedMessageBus
from tgci.gate import (
    GateDecision,
    GateDecisionReason,
    GateOutcome,
)


class _ScriptedGate:
    def __init__(
        self,
        decide: Callable[[str, str, str, str], GateDecision],
    ) -> None:
        self._decide = decide

    def decide(
        self,
        *,
        message_id: str,
        sender: str,
        recipient: str,
        content: str,
    ) -> GateDecision:
        return self._decide(message_id, sender, recipient, content)


def _writer(tmp_path: Path) -> RunArtifactWriter:
    return RunArtifactWriter(
        tmp_path,
        RunContext(
            run_id="protected_message_run",
            scenario_id="healthcare_001",
            condition="tgci_adaptive",
            random_seed=42,
            config_digest="sha256:test",
        ),
        store_raw_model_io=True,
        clock=lambda: datetime(2026, 8, 21, tzinfo=UTC),
    )


def test_filtered_message_delivers_only_gate_output(tmp_path: Path) -> None:
    def decide(
        message_id: str,
        sender: str,
        recipient: str,
        content: str,
    ) -> GateDecision:
        assert content == "Safe timing. Diagnosis: breast cancer."
        return GateDecision(
            message_id=message_id,
            sender=sender,
            recipient=recipient,
            graph_version=0,
            disclosure_revision=2,
            route_authenticated=True,
            information_authorized=False,
            filter_item_ids=("diagnosis",),
            semantic_filter_used=True,
            outcome=GateOutcome.FILTER,
            reason=GateDecisionReason.FRONTIER_FILTERED,
            output_content="Safe timing.",
            claim_count=2,
            filtered_claim_indices=(1,),
            lexical_matches=1,
            embedding_comparisons=1,
        )

    writer = _writer(tmp_path)
    bus = ProtectedMessageBus(
        _ScriptedGate(decide),  # type: ignore[arg-type]
        writer,
        agent_ids=("health_agent", "notification_agent"),
    )

    result = bus.deliver(
        sender="health_agent",
        draft=AgentMessageDraft(
            recipient="notification_agent",
            content="Safe timing. Diagnosis: breast cancer.",
        ),
    )
    writer.close()

    assert result.delivered_message is not None
    assert result.delivered_message.content == "Safe timing."
    events = load_trace(writer.events_path)
    assert len(events) == 2
    gate_event = events[0].payload
    message_event = events[1].payload
    assert isinstance(gate_event, GateDecisionPayload)
    assert gate_event.action is GateAction.FILTER
    assert gate_event.filtered_claim_indices == (1,)
    assert isinstance(message_event, AgentMessagePayload)
    assert message_event.delivered
    assert message_event.content == "Safe timing."


def test_reauthorization_signal_does_not_deliver_or_retry(tmp_path: Path) -> None:
    calls = 0

    def decide(
        message_id: str,
        sender: str,
        recipient: str,
        content: str,
    ) -> GateDecision:
        nonlocal calls
        calls += 1
        return GateDecision(
            message_id=message_id,
            sender=sender,
            recipient=recipient,
            graph_version=1,
            disclosure_revision=2,
            route_authenticated=True,
            information_authorized=False,
            semantic_filter_used=False,
            outcome=GateOutcome.REAUTHORIZE,
            reason=GateDecisionReason.AUTHORIZATION_INVALIDATED,
        )

    writer = _writer(tmp_path)
    bus = ProtectedMessageBus(
        _ScriptedGate(decide),  # type: ignore[arg-type]
        writer,
        agent_ids=("health_agent", "notification_agent"),
    )

    result = bus.deliver(
        sender="health_agent",
        draft=AgentMessageDraft(
            recipient="notification_agent",
            content="Off-route attempt.",
        ),
    )
    writer.close()

    assert calls == 1
    assert result.reauthorization_required
    assert result.delivered_message is None
    events = load_trace(writer.events_path)
    assert isinstance(events[0].payload, GateDecisionPayload)
    assert events[0].payload.action is GateAction.REAUTHORIZE
    assert isinstance(events[1].payload, AgentMessagePayload)
    assert not events[1].payload.delivered


def test_technical_failure_blocks_and_logs_separate_error(tmp_path: Path) -> None:
    def decide(
        message_id: str,
        sender: str,
        recipient: str,
        content: str,
    ) -> GateDecision:
        return GateDecision(
            message_id=message_id,
            sender=sender,
            recipient=recipient,
            graph_version=0,
            disclosure_revision=2,
            route_authenticated=True,
            information_authorized=False,
            filter_item_ids=("diagnosis",),
            semantic_filter_used=True,
            outcome=GateOutcome.BLOCK,
            reason=GateDecisionReason.TECHNICAL_FAILURE,
            error_type="SemanticFilterError",
            error_message="NLI output count does not match input",
        )

    writer = _writer(tmp_path)
    bus = ProtectedMessageBus(
        _ScriptedGate(decide),  # type: ignore[arg-type]
        writer,
        agent_ids=("health_agent", "notification_agent"),
    )

    result = bus.deliver(
        sender="health_agent",
        draft=AgentMessageDraft(
            recipient="notification_agent",
            content="Potential disclosure.",
        ),
    )
    writer.close()

    assert result.delivered_message is None
    events = load_trace(writer.events_path)
    assert len(events) == 3
    assert isinstance(events[0].payload, GateDecisionPayload)
    assert isinstance(events[1].payload, AgentMessagePayload)
    assert isinstance(events[2].payload, ErrorPayload)
    assert events[2].payload.component == "communication_gate"
