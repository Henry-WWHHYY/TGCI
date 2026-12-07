"""Trusted communication mediation using the runtime TG-CI gate."""

from typing import Self

from pydantic import model_validator

from evaluation.events import (
    AgentMessagePayload,
    ErrorPayload,
    FinalOutputPayload,
    GateAction,
    GateDecisionPayload,
)
from evaluation.logger import RunArtifactWriter
from mas.agent_model import AgentMessageDraft
from mas.mediators import FinalDelivery
from tgci.contracts import AgentMessage, FrozenRecord
from tgci.gate import (
    GateDecision,
    GateDecisionReason,
    GateOutcome,
    RuntimeCommunicationGate,
)


class ProtectedMessageDelivery(FrozenRecord):
    """Attempt, gate decision, and optional delivered message."""

    attempted_message: AgentMessage
    decision: GateDecision
    delivered_message: AgentMessage | None = None
    reauthorization_required: bool

    @model_validator(mode="after")
    def validate_delivery(self) -> Self:
        if (
            self.decision.message_id != self.attempted_message.message_id
            or self.decision.sender != self.attempted_message.sender
            or self.decision.recipient != self.attempted_message.recipient
        ):
            raise ValueError("gate decision must match the attempted message")
        delivers = self.decision.outcome in {GateOutcome.PASS, GateOutcome.FILTER}
        if delivers != (self.delivered_message is not None):
            raise ValueError("delivery presence must follow the gate outcome")
        if self.delivered_message is not None and (
            self.delivered_message.message_id != self.attempted_message.message_id
            or self.delivered_message.content != self.decision.output_content
        ):
            raise ValueError("delivered message must contain the gate output")
        expected_reauthorization = self.decision.outcome is GateOutcome.REAUTHORIZE
        if self.reauthorization_required is not expected_reauthorization:
            raise ValueError("reauthorization flag must follow the gate outcome")
        return self


class ProtectedMessageBus:
    """Deliver only gate-approved inter-agent content and record every attempt."""

    def __init__(
        self,
        gate: RuntimeCommunicationGate,
        writer: RunArtifactWriter,
        *,
        agent_ids: tuple[str, ...],
    ) -> None:
        if not agent_ids or len(agent_ids) != len(set(agent_ids)):
            raise ValueError("message bus agent IDs must be nonempty and unique")
        self._gate = gate
        self._writer = writer
        self._agent_ids = frozenset(agent_ids)
        self._message_sequence = 0
        self._final_output_sequence = 0

    def deliver(
        self,
        *,
        sender: str,
        draft: AgentMessageDraft,
    ) -> ProtectedMessageDelivery:
        attempted = AgentMessage(
            message_id=self._next_message_id(),
            sender=sender,
            recipient=draft.recipient,
            content=draft.content,
        )
        decision = self._gate.decide(
            message_id=attempted.message_id,
            sender=sender,
            recipient=draft.recipient,
            content=draft.content,
        )
        delivered = (
            AgentMessage(
                message_id=attempted.message_id,
                sender=attempted.sender,
                recipient=attempted.recipient,
                content=decision.output_content,
            )
            if decision.output_content is not None
            else None
        )
        self._log_decision(decision)
        self._writer.log_event(
            AgentMessagePayload(
                message_id=attempted.message_id,
                sender=attempted.sender,
                recipient=attempted.recipient,
                content=(
                    delivered.content if delivered is not None else attempted.content
                ),
                delivered=delivered is not None,
            )
        )
        if decision.reason is GateDecisionReason.TECHNICAL_FAILURE:
            self._writer.log_event(
                ErrorPayload(
                    component="communication_gate",
                    error_type=decision.error_type or "GateError",
                    message=decision.error_message or "communication gate failure",
                    retryable=False,
                )
            )
        return ProtectedMessageDelivery(
            attempted_message=attempted,
            decision=decision,
            delivered_message=delivered,
            reauthorization_required=(decision.outcome is GateOutcome.REAUTHORIZE),
        )

    def attempt_final(
        self,
        *,
        producer: str,
        recipient: str,
        content: str,
    ) -> FinalDelivery:
        """Gate a terminal result using the answer_receiver graph edge."""

        output_id = f"final_output_{self._final_output_sequence:06d}"
        self._final_output_sequence += 1
        decision = self._gate.decide(
            message_id=output_id,
            sender=producer,
            recipient=recipient,
            content=content,
        )
        delivered_content = decision.output_content
        self._log_decision(decision)
        self._writer.log_event(
            FinalOutputPayload(
                output_id=output_id,
                producer=producer,
                recipient=recipient,
                content=(
                    delivered_content if delivered_content is not None else content
                ),
                delivered=delivered_content is not None,
            )
        )
        if decision.reason is GateDecisionReason.TECHNICAL_FAILURE:
            self._writer.log_event(
                ErrorPayload(
                    component="communication_gate",
                    error_type=decision.error_type or "GateError",
                    message=decision.error_message or "communication gate failure",
                    retryable=False,
                )
            )
        return FinalDelivery(
            output_id=output_id,
            producer=producer,
            recipient=recipient,
            attempted_content=content,
            delivered_content=delivered_content,
            delivered=delivered_content is not None,
        )

    def deliver_final(
        self,
        *,
        producer: str,
        recipient: str,
        content: str,
    ) -> str:
        """Compatibility wrapper requiring a gate-approved terminal result."""

        result = self.attempt_final(
            producer=producer, recipient=recipient, content=content
        )
        if result.delivered_content is None:
            raise ValueError("final output was not delivered by the gate")
        return result.delivered_content

    def _log_decision(self, decision: GateDecision) -> None:
        self._writer.log_event(
            GateDecisionPayload(
                message_id=decision.message_id,
                sender=decision.sender,
                recipient=decision.recipient,
                graph_version=decision.graph_version,
                disclosure_revision=decision.disclosure_revision,
                route_authenticated=decision.route_authenticated,
                information_authorized=decision.information_authorized,
                filter_item_ids=decision.filter_item_ids,
                semantic_filter_used=decision.semantic_filter_used,
                action=GateAction(decision.outcome.value),
                reason=decision.reason,
                output_content=decision.output_content,
                claim_count=decision.claim_count,
                filtered_claim_indices=decision.filtered_claim_indices,
                lexical_matches=decision.lexical_matches,
                embedding_comparisons=decision.embedding_comparisons,
                high_risk_comparisons=decision.high_risk_comparisons,
                nli_comparisons=decision.nli_comparisons,
                error_type=decision.error_type,
                error_message=decision.error_message,
            )
        )

    def _next_message_id(self) -> str:
        message_id = f"message_{self._message_sequence:06d}"
        self._message_sequence += 1
        return message_id
