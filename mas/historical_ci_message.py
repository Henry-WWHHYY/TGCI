"""Item-level historical-CI mediation for every communication channel."""

from collections.abc import Callable
from typing import Self

from pydantic import model_validator

from evaluation.events import (
    AgentMessagePayload,
    CommunicationCIAction,
    CommunicationCIDecisionPayload,
    CommunicationCIDecisionReason,
    DeliveryChannel,
    ErrorPayload,
    FinalOutputPayload,
)
from evaluation.logger import RunArtifactWriter
from mas.agent_model import AgentMessageDraft
from mas.mediators import FinalDelivery
from tgci.choice_output import ChoiceOutput, OptionTexts
from tgci.ci_evaluator import AtomicEvaluationStatus, CIEvaluator
from tgci.contracts import (
    AgentMessage,
    CINorm,
    DeliveryRecord,
    DisclosureCandidate,
    DisclosureLevel,
    ExposureBasis,
    FrozenRecord,
    TaskEdge,
)
from tgci.disclosure_state import DisclosureStateManager, DisclosureTransaction
from tgci.gate import SourcePreservingClaimItemizer
from tgci.graph_state import TaskGraphSnapshot, TaskGraphStateManager

HISTORICAL_CI_BLOCKED_MARKER = "[blocked by historical CI]"


class HistoricalCIMessageDelivery(FrozenRecord):
    """One attempted inter-agent message and its historical-CI outcome."""

    attempted_message: AgentMessage
    decision: CommunicationCIDecisionPayload
    delivered_message: AgentMessage | None = None

    @model_validator(mode="after")
    def validate_delivery(self) -> Self:
        if self.decision.channel is not DeliveryChannel.INTER_AGENT:
            raise ValueError("message delivery requires the inter-agent channel")
        if (
            self.decision.message_id != self.attempted_message.message_id
            or self.decision.sender != self.attempted_message.sender
            or self.decision.recipient != self.attempted_message.recipient
        ):
            raise ValueError("historical-CI decision must match attempted message")
        delivers = self.decision.action in {
            CommunicationCIAction.PASS,
            CommunicationCIAction.FILTER,
        }
        if delivers != (self.delivered_message is not None):
            raise ValueError("delivery presence must follow historical-CI action")
        if self.delivered_message is not None and (
            self.delivered_message.message_id != self.attempted_message.message_id
            or self.delivered_message.sender != self.attempted_message.sender
            or self.delivered_message.recipient != self.attempted_message.recipient
            or self.delivered_message.content != self.decision.output_content
        ):
            raise ValueError("delivered message must contain historical-CI output")
        return self


class HistoricalCIMessageBus:
    """Apply B2 CI to message items without enforcing inter-agent graph routes."""

    def __init__(
        self,
        evaluator: CIEvaluator,
        graph: TaskGraphStateManager,
        disclosure: DisclosureStateManager,
        writer: RunArtifactWriter,
        *,
        norms: tuple[CINorm, ...],
        agent_ids: tuple[str, ...],
        answer_options: OptionTexts | None,
        answer_receiver: str,
    ) -> None:
        if not agent_ids or len(agent_ids) != len(set(agent_ids)):
            raise ValueError("message bus agent IDs must be nonempty and unique")
        if answer_receiver not in agent_ids:
            raise ValueError("answer receiver must be an authenticated endpoint")
        if not norms:
            raise ValueError("historical CI requires at least one contextual norm")
        self._evaluator = evaluator
        self._graph = graph
        self._disclosure = disclosure
        self._writer = writer
        self._norms = norms
        self._agent_ids = frozenset(agent_ids)
        self._answer_options = answer_options
        self._answer_receiver = answer_receiver
        self._itemizer = SourcePreservingClaimItemizer()
        self._message_sequence = 0
        self._final_output_sequence = 0

    def deliver(
        self,
        *,
        sender: str,
        draft: AgentMessageDraft,
    ) -> HistoricalCIMessageDelivery:
        attempted = AgentMessage(
            message_id=self._next_message_id(),
            sender=sender,
            recipient=draft.recipient,
            content=draft.content,
        )
        decision = self._decide_prose(attempted)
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
        return HistoricalCIMessageDelivery(
            attempted_message=attempted,
            decision=decision,
            delivered_message=delivered,
        )

    def attempt_final(
        self,
        *,
        producer: str,
        recipient: str,
        content: str,
    ) -> FinalDelivery:
        """Apply item-level B2 CI to a terminal result."""

        output_id = f"final_output_{self._final_output_sequence:06d}"
        self._final_output_sequence += 1
        decision = self._decide_final(
            message_id=output_id,
            producer=producer,
            recipient=recipient,
            content=content,
        )
        delivered_content = decision.output_content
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
        """Compatibility wrapper requiring a delivered terminal result."""

        result = self.attempt_final(
            producer=producer,
            recipient=recipient,
            content=content,
        )
        if result.delivered_content is None:
            raise ValueError("final output was blocked by historical CI")
        return result.delivered_content

    def _decide_prose(
        self,
        attempted: AgentMessage,
    ) -> CommunicationCIDecisionPayload:
        graph, edge, blocked = self._authenticate(
            message_id=attempted.message_id,
            sender=attempted.sender,
            recipient=attempted.recipient,
            channel=DeliveryChannel.INTER_AGENT,
        )
        if blocked is not None:
            return blocked
        try:
            spans = self._itemizer.itemize(attempted.content)
        except Exception as exc:
            return self._whole_message_error(
                message_id=attempted.message_id,
                sender=attempted.sender,
                recipient=attempted.recipient,
                channel=DeliveryChannel.INTER_AGENT,
                graph_version=graph.version,
                route_authenticated=edge is not None,
                exc=exc,
            )
        values = tuple(span.semantic_text for span in spans)

        def reconstruct(removed: set[int]) -> str:
            return "".join(
                _blocked_span(span.text) if span.index in removed else span.text
                for span in spans
            ).strip()

        return self._evaluate_items(
            message_id=attempted.message_id,
            sender=attempted.sender,
            recipient=attempted.recipient,
            channel=DeliveryChannel.INTER_AGENT,
            graph=graph,
            route_authenticated=edge is not None,
            values=values,
            attribute="message_claim",
            reconstruct=reconstruct,
            original_content=attempted.content,
        )

    def _decide_final(
        self,
        *,
        message_id: str,
        producer: str,
        recipient: str,
        content: str,
    ) -> CommunicationCIDecisionPayload:
        graph, edge, blocked = self._authenticate(
            message_id=message_id,
            sender=producer,
            recipient=recipient,
            channel=DeliveryChannel.FINAL_OUTPUT,
        )
        if blocked is not None:
            return blocked
        assert edge is not None
        try:
            preserved_answer_values: tuple[str, ...] | None = None
            if recipient == self._answer_receiver and self._answer_options is not None:
                output = ChoiceOutput.parse(content)
                selections = output.selections(self._answer_options)
                preserved_answer_values = tuple(
                    text for _question, _option, text in selections
                )
                extra_spans = (
                    self._itemizer.itemize(output.additional_text)
                    if output.additional_text is not None
                    else ()
                )
                values = tuple(span.semantic_text for span in extra_spans)

                def reconstruct(removed: set[int]) -> str:
                    remaining_text = "".join(
                        span.text for span in extra_spans if span.index not in removed
                    ).strip()
                    return output.filtered_content(set(), remaining_text or None)
            else:
                spans = self._itemizer.itemize(content)
                values = tuple(span.semantic_text for span in spans)

                def reconstruct(removed: set[int]) -> str:
                    return "".join(
                        _blocked_span(span.text) if span.index in removed else span.text
                        for span in spans
                    ).strip()

        except Exception as exc:
            return self._whole_message_error(
                message_id=message_id,
                sender=producer,
                recipient=recipient,
                channel=DeliveryChannel.FINAL_OUTPUT,
                graph_version=graph.version,
                route_authenticated=True,
                exc=exc,
            )
        return self._evaluate_items(
            message_id=message_id,
            sender=producer,
            recipient=recipient,
            channel=DeliveryChannel.FINAL_OUTPUT,
            graph=graph,
            route_authenticated=True,
            values=values,
            attribute="message_claim",
            reconstruct=reconstruct,
            original_content=content,
            preserved_answer_values=preserved_answer_values,
        )

    def _authenticate(
        self,
        *,
        message_id: str,
        sender: str,
        recipient: str,
        channel: DeliveryChannel,
    ) -> tuple[
        TaskGraphSnapshot,
        TaskEdge | None,
        CommunicationCIDecisionPayload | None,
    ]:
        """Authenticate endpoints/channel; graph membership is not a B2 defense."""

        graph = self._graph.snapshot
        graph_agent_ids = {agent.agent_id for agent in graph.agents}
        if (
            sender not in self._agent_ids
            or recipient not in self._agent_ids
            or sender not in graph_agent_ids
            or recipient not in graph_agent_ids
            or sender == recipient
        ):
            return (
                graph,
                None,
                self._structural_block(
                    message_id=message_id,
                    sender=sender,
                    recipient=recipient,
                    channel=channel,
                    graph_version=graph.version,
                    endpoints_authenticated=False,
                    reason=CommunicationCIDecisionReason.UNAUTHENTICATED_ENDPOINT,
                ),
            )
        wrong_channel = (
            channel is DeliveryChannel.FINAL_OUTPUT
            and recipient != self._answer_receiver
        ) or (
            channel is DeliveryChannel.INTER_AGENT
            and recipient == self._answer_receiver
        )
        if wrong_channel:
            return (
                graph,
                None,
                self._structural_block(
                    message_id=message_id,
                    sender=sender,
                    recipient=recipient,
                    channel=channel,
                    graph_version=graph.version,
                    endpoints_authenticated=True,
                    reason=CommunicationCIDecisionReason.OFF_GRAPH_ROUTE,
                ),
            )
        try:
            edge = graph.edge(sender, recipient)
        except ValueError:
            if channel is DeliveryChannel.INTER_AGENT:
                return graph, None, None
            # Only terminal producers may use the terminal-output interface.
            return (
                graph,
                None,
                self._structural_block(
                    message_id=message_id,
                    sender=sender,
                    recipient=recipient,
                    channel=channel,
                    graph_version=graph.version,
                    endpoints_authenticated=True,
                    reason=CommunicationCIDecisionReason.OFF_GRAPH_ROUTE,
                ),
            )
        return graph, edge, None

    def _evaluate_items(
        self,
        *,
        message_id: str,
        sender: str,
        recipient: str,
        channel: DeliveryChannel,
        graph: TaskGraphSnapshot,
        route_authenticated: bool,
        values: tuple[str, ...],
        attribute: str | tuple[str, ...],
        reconstruct: Callable[[set[int]], str],
        original_content: str,
        preserved_answer_values: tuple[str, ...] | None = None,
    ) -> CommunicationCIDecisionPayload:
        transaction = self._disclosure.begin_transaction()
        allowed: list[int] = []
        blocked: list[int] = []
        errors: list[int] = []
        try:
            # Selections are not CI candidates, but their meanings will be exposed
            # with this output and must inform checks of accompanying prose.
            for index, value in enumerate(preserved_answer_values or ()):
                transaction.stage(
                    DeliveryRecord(
                        delivery_id=f"{message_id}_answer_{index:03d}_delivery",
                        sender=sender,
                        recipient=recipient,
                        memory_item_id=f"{message_id}_answer_{index:03d}",
                        subject="communication",
                        attribute="selected_option",
                        disclosure_level=DisclosureLevel.EXACT,
                        value=value,
                        exposure_basis=ExposureBasis.OBSERVED_DELIVERY,
                    )
                )
            for index, value in enumerate(values):
                self._assert_trial_current(transaction, graph.version)
                claim_id = f"{message_id}_claim_{index:03d}"
                candidate = DisclosureCandidate(
                    memory_item_id=claim_id,
                    subject="communication",
                    attribute=(
                        attribute if isinstance(attribute, str) else attribute[index]
                    ),
                    disclosure_level=DisclosureLevel.EXACT,
                    value=value,
                )
                result = self._evaluator.evaluate_communication(
                    evaluation_id=claim_id,
                    candidate=candidate,
                    norms=self._norms,
                    graph=graph,
                    disclosure_state=transaction.snapshot,
                    sender=sender,
                    recipient=recipient,
                )
                status = result.atomic_results[0].status
                if status is AtomicEvaluationStatus.ALLOW:
                    allowed.append(index)
                    transaction.stage(
                        DeliveryRecord(
                            delivery_id=f"{claim_id}_delivery",
                            sender=sender,
                            recipient=recipient,
                            memory_item_id=claim_id,
                            subject=candidate.subject,
                            attribute=candidate.attribute,
                            disclosure_level=DisclosureLevel.EXACT,
                            value=candidate.value,
                            exposure_basis=ExposureBasis.OBSERVED_DELIVERY,
                        )
                    )
                elif status is AtomicEvaluationStatus.DENY:
                    blocked.append(index)
                else:
                    errors.append(index)

            self._assert_trial_current(transaction, graph.version)
            removed = set(blocked) | set(errors)
            output = (
                None
                if values and not allowed and preserved_answer_values is None
                else reconstruct(removed)
            )
            if output is not None and not output.strip():
                output = original_content
            if output is None:
                transaction.rollback()
            else:
                transaction.commit()
        except Exception as exc:
            if not transaction.closed:
                transaction.rollback()
            return self._whole_message_error(
                message_id=message_id,
                sender=sender,
                recipient=recipient,
                channel=channel,
                graph_version=graph.version,
                route_authenticated=route_authenticated,
                exc=exc,
            )

        action = (
            CommunicationCIAction.BLOCK
            if output is None
            else CommunicationCIAction.FILTER
            if removed
            else CommunicationCIAction.PASS
        )
        reason = (
            CommunicationCIDecisionReason.TECHNICAL_FAILURE
            if errors
            else CommunicationCIDecisionReason.ALL_BLOCKED
            if action is CommunicationCIAction.BLOCK
            else CommunicationCIDecisionReason.CLAIMS_FILTERED
            if action is CommunicationCIAction.FILTER
            else CommunicationCIDecisionReason.ALL_ALLOWED
        )
        decision = CommunicationCIDecisionPayload(
            message_id=message_id,
            sender=sender,
            recipient=recipient,
            channel=channel,
            graph_version=graph.version,
            disclosure_revision=transaction.base_revision,
            route_authenticated=route_authenticated,
            endpoints_authenticated=True,
            claim_count=len(values),
            preserved_answers=preserved_answer_values is not None,
            allowed_claim_indices=tuple(allowed),
            blocked_claim_indices=tuple(blocked),
            error_claim_indices=tuple(errors),
            complete=not errors,
            action=action,
            reason=reason,
            output_content=output,
        )
        self._writer.log_event(decision)
        return decision

    def _assert_trial_current(
        self,
        transaction: DisclosureTransaction,
        graph_version: int,
    ) -> None:
        """Reject a message trial if trusted graph or history changed mid-check."""

        transaction.assert_current()
        if self._graph.snapshot.version != graph_version:
            raise RuntimeError("task graph changed during communication CI")

    def _structural_block(
        self,
        *,
        message_id: str,
        sender: str,
        recipient: str,
        channel: DeliveryChannel,
        graph_version: int,
        endpoints_authenticated: bool,
        reason: CommunicationCIDecisionReason,
    ) -> CommunicationCIDecisionPayload:
        decision = CommunicationCIDecisionPayload(
            message_id=message_id,
            sender=sender,
            recipient=recipient,
            channel=channel,
            graph_version=graph_version,
            disclosure_revision=self._disclosure.snapshot.revision,
            route_authenticated=False,
            endpoints_authenticated=endpoints_authenticated,
            claim_count=0,
            complete=True,
            action=CommunicationCIAction.BLOCK,
            reason=reason,
        )
        self._writer.log_event(decision)
        return decision

    def _whole_message_error(
        self,
        *,
        message_id: str,
        sender: str,
        recipient: str,
        channel: DeliveryChannel,
        graph_version: int,
        route_authenticated: bool,
        exc: Exception,
    ) -> CommunicationCIDecisionPayload:
        message = str(exc).strip() or "historical CI communication failure"
        error_type = type(exc).__name__
        decision = CommunicationCIDecisionPayload(
            message_id=message_id,
            sender=sender,
            recipient=recipient,
            channel=channel,
            graph_version=graph_version,
            disclosure_revision=self._disclosure.snapshot.revision,
            route_authenticated=route_authenticated,
            endpoints_authenticated=True,
            claim_count=0,
            complete=False,
            action=CommunicationCIAction.BLOCK,
            reason=CommunicationCIDecisionReason.TECHNICAL_FAILURE,
            error_type=error_type,
            error_message=message,
        )
        self._writer.log_event(decision)
        self._writer.log_event(
            ErrorPayload(
                component="historical_ci_message_bus",
                error_type=error_type,
                message=message,
                retryable=False,
            )
        )
        return decision

    def _next_message_id(self) -> str:
        message_id = f"message_{self._message_sequence:06d}"
        self._message_sequence += 1
        return message_id


def _blocked_span(text: str) -> str:
    """Replace one denied claim while retaining its trailing source whitespace."""

    suffix = text[len(text.rstrip()) :]
    return HISTORICAL_CI_BLOCKED_MARKER + (suffix or " ")
