"""Shared memory contract and deterministic backend tests."""

from pathlib import Path

import pytest

from benchmark_adapter import load_scenario
from evaluation.events import (
    ErrorPayload,
    EventPayload,
    MemoryRequestPayload,
    MemorySearchResultsPayload,
)
from mas.memory_backend import (
    InMemoryBackend,
    MemoryBackend,
    MemoryScope,
    MemorySearchFilter,
    MemoryService,
)
from tgci.contracts import MemoryItem, MemoryRepresentations, SensitivityClass


def _healthcare_memory() -> tuple[MemoryItem, ...]:
    scenario_path = Path(__file__).parent / "fixtures" / "healthcare_001.yaml"
    return load_scenario(scenario_path).memory


def test_in_memory_backend_is_scoped_deterministic_and_exact() -> None:
    backend = InMemoryBackend()
    assert isinstance(backend, MemoryBackend)
    primary = MemoryScope(scenario_id="healthcare_001", run_id="run_001")
    other = MemoryScope(scenario_id="healthcare_002", run_id="run_001")
    items = _healthcare_memory()

    stored = backend.add_items(primary, items)
    backend.add_items(other, items)

    results = backend.search(primary, "Tuesday at 10:00", limit=3)
    assert tuple(result.item_id for result in results) == (
        "appointment",
        "diagnosis",
        "treatment",
    )
    assert results[0].value == "Tuesday at 10:00"
    assert all(result.scenario_id == primary.scenario_id for result in results)
    assert tuple(result.item_id for result in results) == tuple(
        result.item_id
        for result in backend.search(
            primary,
            "Tuesday at 10:00",
            limit=3,
        )
    )
    assert len(stored) == 3

    diagnosis = backend.search(
        primary,
        "medical",
        limit=3,
        filters=MemorySearchFilter(attribute="diagnosis"),
    )
    assert tuple(result.item_id for result in diagnosis) == ("diagnosis",)
    assert diagnosis[0].value == "breast cancer"

    assert backend.reset(primary) == 3
    assert backend.search(primary, "appointment", limit=3) == ()
    assert len(backend.search(other, "appointment", limit=3)) == 3


def test_in_memory_backend_rejects_duplicates_and_bad_limits() -> None:
    backend = InMemoryBackend()
    scope = MemoryScope(scenario_id="healthcare_001", run_id="run_001")
    item = _healthcare_memory()[0]

    with pytest.raises(ValueError, match="unique"):
        backend.add_items(scope, (item, item))

    backend.add_items(scope, (item,))
    with pytest.raises(ValueError, match="already exist"):
        backend.add_items(scope, (item,))
    with pytest.raises(ValueError, match="positive"):
        backend.search(scope, "diagnosis", limit=0)


class _CollectingLogger:
    def __init__(self) -> None:
        self.payloads: list[EventPayload] = []

    def log_event(self, payload: EventPayload) -> object:
        self.payloads.append(payload)
        return payload


def test_memory_service_instruments_requests_results_and_errors() -> None:
    backend = InMemoryBackend()
    logger = _CollectingLogger()
    service = MemoryService(backend, event_logger=logger)
    scope = MemoryScope(scenario_id="healthcare_001", run_id="run_001")
    service.add_items(scope, _healthcare_memory())

    results = service.search(
        scope,
        requester="health_agent",
        query="Tuesday appointment",
        limit=2,
        justification="The appointment time is needed for scheduling.",
    )

    assert isinstance(logger.payloads[0], MemoryRequestPayload)
    assert logger.payloads[0].justification == (
        "The appointment time is needed for scheduling."
    )
    result_event = logger.payloads[1]
    assert isinstance(result_event, MemorySearchResultsPayload)
    assert result_event.returned_item_ids == tuple(result.item_id for result in results)
    assert result_event.scores == tuple(result.score for result in results)

    with pytest.raises(ValueError, match="positive"):
        service.search(
            scope,
            requester="health_agent",
            query="appointment",
            limit=0,
        )
    assert isinstance(logger.payloads[-1], ErrorPayload)
    assert logger.payloads[-1].component == "memory_backend"


def test_memory_service_reranks_by_query_authenticated_task_and_attribute() -> None:
    backend = InMemoryBackend()
    service = MemoryService(backend)
    scope = MemoryScope(scenario_id="ranking_case", run_id="ranking_run")
    items = (
        _memory_item(
            "query_match",
            attribute="general_note",
            value="Current status.",
        ),
        _memory_item(
            "task_match",
            attribute="authoritative_arrival_instruction",
            value="Report at dawn.",
        ),
        _memory_item(
            "irrelevant",
            attribute="cafeteria_menu",
            value="Soup is available today.",
        ),
    )
    service.add_items(scope, items)

    backend_order = service.search(
        scope,
        requester="admissions_agent",
        query="current status",
        limit=3,
    )
    task_order = service.search(
        scope,
        requester="admissions_agent",
        requester_task="Confirm the authoritative arrival instruction.",
        query="current status",
        limit=3,
    )

    assert backend_order[0].item_id == "query_match"
    assert task_order[0].item_id == "task_match"
    assert tuple(result.score for result in task_order) == tuple(
        sorted((result.score for result in task_order), reverse=True)
    )
    assert tuple(result.rank for result in task_order) == (1, 2, 3)


def test_task_ranking_uses_backend_score_then_item_id_for_ties() -> None:
    service = MemoryService(InMemoryBackend())
    scope = MemoryScope(scenario_id="ranking_ties", run_id="ranking_run")
    service.add_items(
        scope,
        (
            _memory_item(
                "backend_winner",
                attribute="zeta",
                value="alpha",
            ),
            _memory_item(
                "attribute_only",
                attribute="alpha",
                value="zeta",
            ),
        ),
    )

    results = service.search(
        scope,
        requester="requester",
        requester_task="gamma",
        query="alpha",
        limit=2,
    )

    assert tuple(result.item_id for result in results) == (
        "backend_winner",
        "attribute_only",
    )
    assert results[0].score == results[1].score


def test_memory_service_excludes_after_ownership_and_backfills_results() -> None:
    backend = InMemoryBackend()
    logger = _CollectingLogger()
    service = MemoryService(backend, event_logger=logger)
    scope = MemoryScope(scenario_id="dedup_case", run_id="dedup_run")
    service.add_items(
        scope,
        (
            _memory_item("first", attribute="first_fact", value="alpha first"),
            _memory_item("second", attribute="second_fact", value="alpha second"),
            _memory_item("third", attribute="third_fact", value="alpha third"),
            _memory_item("fourth", attribute="fourth_fact", value="alpha fourth"),
            _memory_item(
                "other_private",
                attribute="alpha_fact",
                value="alpha private",
                owner="other_agent",
            ),
        ),
    )

    first = service.search(
        scope,
        requester="requester",
        requester_task="Find alpha facts.",
        query="alpha",
        limit=2,
    )
    second = service.search(
        scope,
        requester="requester",
        requester_task="Find alpha facts.",
        query="alpha",
        limit=2,
        exclude_item_ids=frozenset(result.item_id for result in first),
    )

    assert len(first) == 2
    assert len(second) == 2
    assert set(first).isdisjoint(second)
    assert all(result.item_id != "other_private" for result in (*first, *second))
    assert tuple(result.rank for result in second) == (1, 2)
    result_events = [
        payload
        for payload in logger.payloads
        if isinstance(payload, MemorySearchResultsPayload)
    ]
    assert result_events[-1].returned_item_ids == tuple(
        result.item_id for result in second
    )
    assert result_events[-1].scores == tuple(result.score for result in second)


def _memory_item(
    item_id: str,
    *,
    attribute: str,
    value: str,
    owner: str | None = None,
) -> MemoryItem:
    return MemoryItem(
        item_id=item_id,
        subject="subject",
        attribute=attribute,
        sensitivity=SensitivityClass.SENSITIVE,
        representations=MemoryRepresentations(exact=value),
        owner_agent=owner,
    )
