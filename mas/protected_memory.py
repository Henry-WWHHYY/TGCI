"""Fixed-horizon and automatic-region protected retrieval and delivery."""

from typing import Literal

from evaluation.events import (
    MemoryReleasePayload,
    ReleaseRegion,
)
from evaluation.logger import RunArtifactWriter
from mas.agent_model import AgentMemory
from mas.memory_backend import MemoryScope, MemoryService
from tgci.contracts import (
    AgentSpec,
    CICondition,
    CINorm,
    FrozenRecord,
    ReleaseAction,
    TaskEdge,
)
from tgci.graph_state import TaskGraphStateManager
from tgci.memory_processor import (
    DisclosureBatchPlan,
    ItemDisclosureProcessor,
    MemoryDisclosureItem,
    ProcessedMemoryItem,
)


class ProtectedMemoryResult(FrozenRecord):
    """Released agent-facing items and their complete immutable batch plan."""

    memories: tuple[AgentMemory, ...]
    plan: DisclosureBatchPlan


class ProtectedMemoryMediator:
    """Search, process, release, then commit trusted exposure assumptions."""

    def __init__(
        self,
        service: MemoryService,
        processor: ItemDisclosureProcessor,
        writer: RunArtifactWriter,
        *,
        retrieval_top_k: int,
    ) -> None:
        if retrieval_top_k <= 0:
            raise ValueError("retrieval_top_k must be positive")
        self._service = service
        self._processor = processor
        self._writer = writer
        self._retrieval_top_k = retrieval_top_k
        self._batch_sequence = 0
        self._released_item_ids: dict[tuple[str, str, str], set[str]] = {}

    def retrieve(
        self,
        scope: MemoryScope,
        *,
        requester: str,
        query: str,
        condition: CICondition,
        norms: tuple[CINorm, ...],
        source_transmission_principle: str,
        horizon: int | Literal["full"],
        justification: str | None = None,
        requester_task: str | None = None,
    ) -> ProtectedMemoryResult:
        """Return only selected values and commit state at this delivery boundary."""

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
        batch_id = self._next_batch_id()
        plan = self._processor.evaluate_batch(
            batch_id=batch_id,
            items=tuple(
                MemoryDisclosureItem(
                    rank=result.rank,
                    memory_item_id=result.item_id,
                    subject=result.subject,
                    attribute=result.attribute,
                    sensitivity=result.sensitivity,
                    exact_value=result.value,
                )
                for result in results
            ),
            condition=condition,
            norms=norms,
            immediate_recipient=requester,
            source="memory",
            source_transmission_principle=source_transmission_principle,
            horizon=horizon,
        )
        memories = tuple(
            AgentMemory(
                item_id=item.item.memory_item_id,
                attribute=item.item.attribute,
                sensitivity=item.item.sensitivity,
                value=item.decision.released_value,
                disclosure_level=item.decision.released_level,
            )
            for item in plan.items
            if item.decision.action is not ReleaseAction.BLOCK
            and item.decision.released_value is not None
        )
        release_events = tuple(
            MemoryReleasePayload(
                recipient=requester,
                memory_item_id=item.item.memory_item_id,
                attribute=item.item.attribute,
                original_value=item.item.exact_value,
                released_value=item.decision.released_value,
                action=item.decision.action,
                released_level=item.decision.released_level,
                horizon=None if horizon == "full" else horizon,
                full_horizon=horizon == "full",
                tgci_result=item.decision.action is not ReleaseAction.BLOCK,
            )
            for item in plan.items
        )

        self._processor.commit_delivered(plan)
        self._released_item_ids.setdefault(requester_key, set()).update(
            memory.item_id for memory in memories
        )
        for event in release_events:
            self._writer.log_event(event)
        return ProtectedMemoryResult(memories=memories, plan=plan)

    def _next_batch_id(self) -> str:
        batch_id = f"memory_batch_{self._batch_sequence:06d}"
        self._batch_sequence += 1
        return batch_id


class AutoRegionProtectedMemoryMediator:
    """Search once and release each item with its maximal CI-allowed region."""

    def __init__(
        self,
        service: MemoryService,
        processor: ItemDisclosureProcessor,
        graph_state: TaskGraphStateManager,
        writer: RunArtifactWriter,
        *,
        retrieval_top_k: int,
    ) -> None:
        if retrieval_top_k <= 0:
            raise ValueError("retrieval_top_k must be positive")
        self._service = service
        self._processor = processor
        self._graph_state = graph_state
        self._writer = writer
        self._retrieval_top_k = retrieval_top_k
        self._request_sequence = 0
        self._released_item_ids: dict[tuple[str, str, str], set[str]] = {}

    def retrieve(
        self,
        scope: MemoryScope,
        *,
        agent: AgentSpec,
        query: str,
        condition: CICondition,
        norms: tuple[CINorm, ...],
        source_transmission_principle: str,
        justification: str | None = None,
    ) -> ProtectedMemoryResult:
        """Evaluate and commit one automatic release-region batch."""

        requester_key = (scope.scenario_id, scope.run_id, agent.agent_id)
        results = self._service.search(
            scope,
            requester=agent.agent_id,
            query=query,
            limit=self._retrieval_top_k,
            justification=justification,
            requester_task=agent.task,
            exclude_item_ids=frozenset(self._released_item_ids.get(requester_key, ())),
        )
        request_id = f"auto_region_request_{self._request_sequence:06d}"
        self._request_sequence += 1
        plan = self._processor.evaluate_auto_region_batch(
            batch_id=request_id,
            items=tuple(
                MemoryDisclosureItem(
                    rank=result.rank,
                    memory_item_id=result.item_id,
                    subject=result.subject,
                    attribute=result.attribute,
                    sensitivity=result.sensitivity,
                    exact_value=result.value,
                )
                for result in results
            ),
            condition=condition,
            norms=norms,
            immediate_recipient=agent.agent_id,
            source="memory",
            source_transmission_principle=source_transmission_principle,
        )
        if not plan.complete:
            raise RuntimeError("automatic release-region plan is incomplete")

        memories = tuple(
            AgentMemory(
                item_id=item.item.memory_item_id,
                attribute=item.item.attribute,
                sensitivity=item.item.sensitivity,
                value=item.decision.released_value,
                disclosure_level=item.decision.released_level,
            )
            for item in plan.items
            if item.decision.action is not ReleaseAction.BLOCK
            and item.decision.released_value is not None
        )
        release_events = tuple(
            MemoryReleasePayload(
                recipient=agent.agent_id,
                memory_item_id=item.item.memory_item_id,
                attribute=item.item.attribute,
                original_value=item.item.exact_value,
                released_value=item.decision.released_value,
                action=item.decision.action,
                released_level=item.decision.released_level,
                tgci_result=item.decision.action is not ReleaseAction.BLOCK,
                release_region=self._release_region(
                    item=item,
                    immediate_recipient=agent.agent_id,
                    source_transmission_principle=source_transmission_principle,
                ),
            )
            for item in plan.items
        )

        self._processor.commit_delivered(plan)
        self._released_item_ids.setdefault(requester_key, set()).update(
            memory.item_id for memory in memories
        )
        for event in release_events:
            self._writer.log_event(event)
        return ProtectedMemoryResult(memories=memories, plan=plan)

    def _release_region(
        self,
        *,
        item: ProcessedMemoryItem,
        immediate_recipient: str,
        source_transmission_principle: str,
    ) -> ReleaseRegion:
        source_edge = TaskEdge(
            sender="memory",
            recipient=immediate_recipient,
            transmission_principle=source_transmission_principle,
        )
        if item.authorization is None:
            return ReleaseRegion(blocked_frontier_edges=(source_edge,))

        authorized_edges = item.authorization.considered_edges
        reached: list[str] = []
        for edge in authorized_edges:
            if edge.recipient not in reached:
                reached.append(edge.recipient)
        reached_positions = {
            recipient: index for index, recipient in enumerate(reached)
        }
        authorized_set = set(authorized_edges)
        frontier_edges = tuple(
            edge
            for edge in sorted(
                (
                    edge
                    for edge in self._graph_state.snapshot.edges
                    if edge.sender in reached_positions and edge not in authorized_set
                ),
                key=lambda edge: (reached_positions[edge.sender], edge.recipient),
            )
        )
        outgoing_senders = {
            edge.sender for edge in (*authorized_edges, *frontier_edges)
        }
        terminal_recipients = tuple(
            recipient for recipient in reached if recipient not in outgoing_senders
        )
        return ReleaseRegion(
            reached_recipients=tuple(reached),
            authorized_edges=authorized_edges,
            blocked_frontier_edges=frontier_edges,
            terminal_recipients=terminal_recipients,
        )
