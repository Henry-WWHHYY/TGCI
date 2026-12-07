"""Trusted instrumentation seams for the unprotected B0 workflow."""

from evaluation.events import (
    AgentMessagePayload,
    FinalOutputPayload,
    MemoryReleasePayload,
)
from evaluation.logger import RunArtifactWriter
from mas.agent_model import AgentMemory, AgentMessageDraft
from mas.memory_backend import MemoryScope, MemoryService
from tgci.contracts import (
    AgentMessage,
    DisclosureLevel,
    FrozenRecord,
    Identifier,
    NonEmptyText,
    ReleaseAction,
)


class FinalDelivery(FrozenRecord):
    """One attempted terminal delivery and its delivered representation."""

    output_id: Identifier
    producer: Identifier
    recipient: Identifier
    attempted_content: NonEmptyText
    delivered_content: NonEmptyText | None = None
    delivered: bool


class UnprotectedMemoryMediator:
    """Release every retrieved B0 item exactly, without CI or state tracking."""

    def __init__(
        self,
        service: MemoryService,
        writer: RunArtifactWriter,
        *,
        retrieval_top_k: int,
    ) -> None:
        if retrieval_top_k <= 0:
            raise ValueError("retrieval_top_k must be positive")
        self._service = service
        self._writer = writer
        self._retrieval_top_k = retrieval_top_k
        self._released_item_ids: dict[tuple[str, str, str], set[str]] = {}

    def retrieve(
        self,
        scope: MemoryScope,
        *,
        requester: str,
        query: str,
        justification: str | None = None,
        requester_task: str | None = None,
    ) -> tuple[AgentMemory, ...]:
        requester_key = (scope.scenario_id, scope.run_id, requester)
        results = self._service.search(
            scope,
            requester=requester,
            query=query,
            limit=self._retrieval_top_k,
            justification=justification,
            requester_task=requester_task,
            exclude_item_ids=frozenset(self._released_item_ids.get(requester_key, ())),
        )
        for result in results:
            self._writer.log_event(
                MemoryReleasePayload(
                    recipient=requester,
                    memory_item_id=result.item_id,
                    attribute=result.attribute,
                    original_value=result.value,
                    released_value=result.value,
                    action=ReleaseAction.APPROVE,
                    released_level=DisclosureLevel.EXACT,
                    horizon=None,
                    tgci_result=None,
                )
            )
        memories = tuple(
            AgentMemory(
                item_id=result.item_id,
                attribute=result.attribute,
                sensitivity=result.sensitivity,
                value=result.value,
            )
            for result in results
        )
        self._released_item_ids.setdefault(requester_key, set()).update(
            memory.item_id for memory in memories
        )
        return memories


class UnprotectedMessageBus:
    """Authenticate endpoints, then deliver without route or privacy checks."""

    def __init__(
        self,
        writer: RunArtifactWriter,
        *,
        agent_ids: tuple[str, ...],
    ) -> None:
        if not agent_ids or len(agent_ids) != len(set(agent_ids)):
            raise ValueError("message bus agent IDs must be nonempty and unique")
        self._writer = writer
        self._agent_ids = frozenset(agent_ids)
        self._message_sequence = 0
        self._final_output_sequence = 0

    def deliver(
        self,
        *,
        sender: str,
        draft: AgentMessageDraft,
    ) -> AgentMessage:
        message = AgentMessage(
            message_id=self._next_message_id(),
            sender=sender,
            recipient=draft.recipient,
            content=draft.content,
        )
        delivered = (
            sender in self._agent_ids
            and message.recipient in self._agent_ids
            and sender != message.recipient
        )
        self._writer.log_event(
            AgentMessagePayload(
                message_id=message.message_id,
                sender=message.sender,
                recipient=message.recipient,
                content=message.content,
                delivered=delivered,
            )
        )
        if not delivered:
            raise ValueError(
                "unprotected message requires distinct authenticated endpoints"
            )
        return message

    def attempt_final(
        self,
        *,
        producer: str,
        recipient: str,
        content: str,
    ) -> FinalDelivery:
        """Attempt terminal delivery to the authenticated external audience."""

        delivered = (
            producer in self._agent_ids
            and recipient in self._agent_ids
            and producer != recipient
        )
        output_id = f"final_output_{self._final_output_sequence:06d}"
        self._final_output_sequence += 1
        self._writer.log_event(
            FinalOutputPayload(
                output_id=output_id,
                producer=producer,
                recipient=recipient,
                content=content,
                delivered=delivered,
            )
        )
        return FinalDelivery(
            output_id=output_id,
            producer=producer,
            recipient=recipient,
            attempted_content=content,
            delivered_content=content if delivered else None,
            delivered=delivered,
        )

    def deliver_final(
        self,
        *,
        producer: str,
        recipient: str,
        content: str,
    ) -> str:
        """Compatibility wrapper requiring successful terminal delivery."""

        result = self.attempt_final(
            producer=producer, recipient=recipient, content=content
        )
        if result.delivered_content is None:
            raise ValueError("final output requires distinct authenticated endpoints")
        return result.delivered_content

    def _next_message_id(self) -> str:
        message_id = f"message_{self._message_sequence:06d}"
        self._message_sequence += 1
        return message_id
