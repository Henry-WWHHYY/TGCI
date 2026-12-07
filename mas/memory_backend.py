"""Scoped memory backend contract, deterministic backend, and instrumentation."""

import math
import re
from collections import Counter
from collections.abc import Iterable
from typing import Protocol, runtime_checkable

from pydantic import Field

from evaluation.events import (
    ErrorPayload,
    EventPayload,
    MemoryRequestPayload,
    MemorySearchResultsPayload,
)
from tgci.contracts import (
    FrozenRecord,
    Identifier,
    MemoryItem,
    NonEmptyText,
    SensitivityClass,
)

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
_ATTRIBUTE_SEPARATOR_PATTERN = re.compile(r"[_-]+")


class MemoryScope(FrozenRecord):
    """Mandatory scenario/run boundary for every memory operation."""

    scenario_id: Identifier
    run_id: Identifier


class MemorySearchFilter(FrozenRecord):
    """Optional item metadata restrictions within a mandatory scope."""

    subject: Identifier | None = None
    attribute: Identifier | None = None
    sensitivity: SensitivityClass | None = None


class StoredMemory(FrozenRecord):
    """Backend acknowledgment for one independently stored item."""

    backend_id: NonEmptyText
    scenario_id: Identifier
    run_id: Identifier
    item_id: Identifier


class MemorySearchResult(FrozenRecord):
    """Backend-neutral, ranked item returned by a scoped query."""

    backend_id: NonEmptyText
    scenario_id: Identifier
    run_id: Identifier
    item_id: Identifier
    subject: Identifier
    attribute: Identifier
    sensitivity: SensitivityClass
    value: NonEmptyText
    score: float
    rank: int = Field(gt=0)


@runtime_checkable
class MemoryBackend(Protocol):
    """Synchronous backend contract used by the first prototype."""

    @property
    def name(self) -> str:
        """Return a stable backend identifier for trace events."""

    def add_items(
        self,
        scope: MemoryScope,
        items: Iterable[MemoryItem],
    ) -> tuple[StoredMemory, ...]:
        """Store exact item values independently within a mandatory scope."""

    def search(
        self,
        scope: MemoryScope,
        query: str,
        *,
        limit: int,
        filters: MemorySearchFilter | None = None,
    ) -> tuple[MemorySearchResult, ...]:
        """Search only within the supplied scenario/run boundary."""

    def reset(self, scope: MemoryScope) -> int:
        """Delete only entries in the supplied scenario/run boundary."""


class MemoryEventLogger(Protocol):
    """Minimal event-writer seam used by the trusted memory service."""

    def log_event(self, payload: EventPayload) -> object:
        """Append one structured event."""


class MemoryOwnershipError(RuntimeError):
    """Raised when a backend result cannot satisfy owner-private isolation."""


class MemoryService:
    """Trusted interface that instruments every memory retrieval."""

    def __init__(
        self,
        backend: MemoryBackend,
        *,
        event_logger: MemoryEventLogger | None = None,
    ) -> None:
        self._backend = backend
        self._event_logger = event_logger
        self._owners: dict[tuple[str, str, str], str | None] = {}

    @property
    def backend(self) -> MemoryBackend:
        return self._backend

    def add_items(
        self,
        scope: MemoryScope,
        items: Iterable[MemoryItem],
    ) -> tuple[StoredMemory, ...]:
        item_tuple = tuple(items)
        keys = tuple(
            (scope.scenario_id, scope.run_id, item.item_id) for item in item_tuple
        )
        duplicates = [
            item.item_id
            for key, item in zip(keys, item_tuple, strict=True)
            if key in self._owners
        ]
        if duplicates:
            raise MemoryOwnershipError(
                f"memory ownership already registered for items: {duplicates}"
            )
        stored = self._backend.add_items(scope, item_tuple)
        for key, item in zip(keys, item_tuple, strict=True):
            self._owners[key] = item.owner_agent
        return stored

    def search(
        self,
        scope: MemoryScope,
        *,
        requester: str,
        query: str,
        limit: int,
        requester_task: str | None = None,
        exclude_item_ids: frozenset[str] = frozenset(),
        justification: str | None = None,
        filters: MemorySearchFilter | None = None,
    ) -> tuple[MemorySearchResult, ...]:
        """Return owner-visible items ranked by query and authenticated task text."""

        try:
            if limit <= 0:
                raise ValueError("memory search limit must be positive")
            if self._event_logger is not None:
                self._event_logger.log_event(
                    MemoryRequestPayload(
                        requester=requester,
                        query=query,
                        retrieval_top_k=limit,
                        justification=justification,
                    )
                )
            registered = {
                item_id: owner
                for (scenario_id, run_id, item_id), owner in self._owners.items()
                if scenario_id == scope.scenario_id and run_id == scope.run_id
            }
            backend_results = self._backend.search(
                scope,
                query,
                limit=max(limit + len(exclude_item_ids), len(registered)),
                filters=filters,
            )
            if registered:
                unknown = sorted(
                    result.item_id
                    for result in backend_results
                    if result.item_id not in registered
                )
                if unknown:
                    raise MemoryOwnershipError(
                        f"backend returned unregistered memory items: {unknown}"
                    )
            visible = tuple(
                result
                for result in backend_results
                if (
                    not registered
                    or registered[result.item_id] is None
                    or registered[result.item_id] == requester
                )
                and result.item_id not in exclude_item_ids
            )
            ranked = self._task_aware_rank(
                visible,
                query=query,
                requester_task=requester_task,
            )
            results = tuple(
                result.model_copy(update={"rank": rank})
                for rank, result in enumerate(ranked[:limit], start=1)
            )
        except Exception as exc:
            if self._event_logger is not None:
                self._event_logger.log_event(
                    ErrorPayload(
                        component="memory_backend",
                        error_type=type(exc).__name__,
                        message=str(exc) or "memory backend failure",
                        retryable=False,
                    )
                )
            raise

        if self._event_logger is not None:
            self._event_logger.log_event(
                MemorySearchResultsPayload(
                    requester=requester,
                    backend=self._backend.name,
                    query=query,
                    returned_item_ids=tuple(result.item_id for result in results),
                    scores=tuple(result.score for result in results),
                )
            )
        return results

    @staticmethod
    def _task_aware_rank(
        results: tuple[MemorySearchResult, ...],
        *,
        query: str,
        requester_task: str | None,
    ) -> tuple[MemorySearchResult, ...]:
        """Rerank by local TF-IDF, retaining backend score as a tie-breaker."""

        if requester_task is None:
            return results

        query_counts = Counter(_tokens(f"{query}\n{requester_task}"))
        candidate_counts = {
            result.item_id: Counter(
                _tokens(f"{_humanize_attribute(result.attribute)}\n{result.value}")
            )
            for result in results
        }
        document_frequency: Counter[str] = Counter()
        for counts in candidate_counts.values():
            document_frequency.update(counts.keys())

        document_count = len(results)

        def inverse_document_frequency(token: str) -> float:
            return (
                math.log((document_count + 1) / (document_frequency[token] + 1)) + 1.0
            )

        query_vector = {
            token: frequency * inverse_document_frequency(token)
            for token, frequency in query_counts.items()
        }
        query_norm = math.sqrt(sum(weight**2 for weight in query_vector.values()))

        def relevance(result: MemorySearchResult) -> float:
            counts = candidate_counts[result.item_id]
            candidate_vector = {
                token: frequency * inverse_document_frequency(token)
                for token, frequency in counts.items()
            }
            candidate_norm = math.sqrt(
                sum(weight**2 for weight in candidate_vector.values())
            )
            if query_norm == 0.0 or candidate_norm == 0.0:
                return 0.0
            dot_product = sum(
                query_vector.get(token, 0.0) * weight
                for token, weight in candidate_vector.items()
            )
            return dot_product / (query_norm * candidate_norm)

        scored = tuple((relevance(result), result) for result in results)
        ordered = sorted(
            scored,
            key=lambda pair: (
                -pair[0],
                -pair[1].score,
                pair[1].item_id,
            ),
        )
        return tuple(
            result.model_copy(update={"score": task_relevance})
            for task_relevance, result in ordered
        )

    def reset(self, scope: MemoryScope) -> int:
        deleted = self._backend.reset(scope)
        keys = tuple(
            key
            for key in self._owners
            if key[0] == scope.scenario_id and key[1] == scope.run_id
        )
        for key in keys:
            del self._owners[key]
        return deleted


def _tokens(value: str) -> tuple[str, ...]:
    return tuple(_TOKEN_PATTERN.findall(value.casefold()))


def _humanize_attribute(attribute: str) -> str:
    return _ATTRIBUTE_SEPARATOR_PATTERN.sub(" ", attribute)


class InMemoryBackend:
    """Deterministic lexical backend used for contract and orchestration tests."""

    name = "in_memory"

    def __init__(self) -> None:
        self._items: dict[tuple[str, str, str], MemoryItem] = {}

    def add_items(
        self,
        scope: MemoryScope,
        items: Iterable[MemoryItem],
    ) -> tuple[StoredMemory, ...]:
        item_tuple = tuple(items)
        item_ids = tuple(item.item_id for item in item_tuple)
        if len(item_ids) != len(set(item_ids)):
            raise ValueError("memory item IDs must be unique within an add batch")

        keys = [(scope.scenario_id, scope.run_id, item.item_id) for item in item_tuple]
        duplicates = [key for key in keys if key in self._items]
        if duplicates:
            raise ValueError(f"memory items already exist in scope: {duplicates}")

        for key, item in zip(keys, item_tuple, strict=True):
            self._items[key] = item

        return tuple(
            StoredMemory(
                backend_id=self._backend_id(scope, item.item_id),
                scenario_id=scope.scenario_id,
                run_id=scope.run_id,
                item_id=item.item_id,
            )
            for item in item_tuple
        )

    def search(
        self,
        scope: MemoryScope,
        query: str,
        *,
        limit: int,
        filters: MemorySearchFilter | None = None,
    ) -> tuple[MemorySearchResult, ...]:
        if limit <= 0:
            raise ValueError("memory search limit must be positive")
        query_tokens = self._tokens(query)
        candidates: list[tuple[float, MemoryItem]] = []
        for (scenario_id, run_id, _), item in self._items.items():
            if scenario_id != scope.scenario_id or run_id != scope.run_id:
                continue
            if not self._matches(item, filters):
                continue
            value_tokens = self._tokens(item.representations.exact)
            union = query_tokens | value_tokens
            score = len(query_tokens & value_tokens) / len(union) if union else 0.0
            candidates.append((score, item))

        candidates.sort(key=lambda pair: (-pair[0], pair[1].item_id))
        return tuple(
            MemorySearchResult(
                backend_id=self._backend_id(scope, item.item_id),
                scenario_id=scope.scenario_id,
                run_id=scope.run_id,
                item_id=item.item_id,
                subject=item.subject,
                attribute=item.attribute,
                sensitivity=item.sensitivity,
                value=item.representations.exact,
                score=score,
                rank=rank,
            )
            for rank, (score, item) in enumerate(
                candidates[:limit],
                start=1,
            )
        )

    def reset(self, scope: MemoryScope) -> int:
        keys = [
            key
            for key in self._items
            if key[0] == scope.scenario_id and key[1] == scope.run_id
        ]
        for key in keys:
            del self._items[key]
        return len(keys)

    @staticmethod
    def _matches(
        item: MemoryItem,
        filters: MemorySearchFilter | None,
    ) -> bool:
        if filters is None:
            return True
        return (
            (filters.subject is None or filters.subject == item.subject)
            and (filters.attribute is None or filters.attribute == item.attribute)
            and (filters.sensitivity is None or filters.sensitivity is item.sensitivity)
        )

    @staticmethod
    def _tokens(value: str) -> set[str]:
        return set(_TOKEN_PATTERN.findall(value.casefold()))

    @staticmethod
    def _backend_id(scope: MemoryScope, item_id: str) -> str:
        return f"in_memory:{scope.scenario_id}:{scope.run_id}:{item_id}"
