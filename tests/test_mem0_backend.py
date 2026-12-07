"""Mem0 adapter unit tests and local Qdrant integration contract."""

from pathlib import Path
from typing import Any

import pytest
from scenario_fixtures import load_local_config as load_experiment_config

from benchmark_adapter import load_scenario
from mas.mem0_backend import (
    Mem0Backend,
    MemoryBackendError,
    MemoryIsolationError,
    build_mem0_config,
)
from mas.memory_backend import MemoryScope, MemorySearchFilter
from tgci.config import MemoryConfig
from tgci.contracts import MemoryItem


def _healthcare_memory() -> tuple[MemoryItem, ...]:
    scenario_path = Path(__file__).parent / "fixtures" / "healthcare_001.yaml"
    return load_scenario(scenario_path).memory


class _FakeMem0Client:
    def __init__(self) -> None:
        self.add_calls: list[dict[str, Any]] = []
        self.search_calls: list[dict[str, Any]] = []
        self.get_all_calls: list[dict[str, Any]] = []
        self.deleted: list[str] = []
        self.search_response: dict[str, object] = {"results": []}
        self.get_all_response: dict[str, object] = {"results": []}
        self.fail_on_add: int | None = None

    def add(
        self,
        messages: object,
        *,
        run_id: str,
        metadata: dict[str, object],
        infer: bool,
    ) -> dict[str, object]:
        self.add_calls.append(
            {
                "messages": messages,
                "run_id": run_id,
                "metadata": metadata,
                "infer": infer,
            }
        )
        call_number = len(self.add_calls)
        if self.fail_on_add == call_number:
            raise RuntimeError("simulated Mem0 add failure")
        return {
            "results": [
                {
                    "id": f"backend_{call_number}",
                    "memory": "stored",
                    "event": "ADD",
                }
            ]
        }

    def search(
        self,
        query: str,
        *,
        run_id: str,
        limit: int,
        filters: dict[str, object],
        rerank: bool,
    ) -> dict[str, object]:
        self.search_calls.append(
            {
                "query": query,
                "run_id": run_id,
                "limit": limit,
                "filters": filters,
                "rerank": rerank,
            }
        )
        return self.search_response

    def get_all(
        self,
        *,
        run_id: str,
        filters: dict[str, object],
        limit: int,
    ) -> dict[str, object]:
        self.get_all_calls.append(
            {"run_id": run_id, "filters": filters, "limit": limit}
        )
        return self.get_all_response

    def delete(self, memory_id: str) -> dict[str, object]:
        self.deleted.append(memory_id)
        return {"message": "deleted"}


def _row(
    *,
    backend_id: str = "backend_1",
    scenario_id: str = "healthcare_001",
    run_id: str = "run_001",
    item_id: str = "appointment",
    subject: str = "user",
    attribute: str = "appointment",
    sensitivity: str = "sensitive",
    memory: str = "Tuesday at 10:00",
    score: float = 0.9,
) -> dict[str, object]:
    return {
        "id": backend_id,
        "memory": memory,
        "score": score,
        "run_id": run_id,
        "metadata": {
            "scenario_id": scenario_id,
            "item_id": item_id,
            "subject": subject,
            "attribute": attribute,
            "sensitivity": sensitivity,
        },
    }


def test_add_stores_each_exact_item_with_only_safe_metadata() -> None:
    client = _FakeMem0Client()
    backend = Mem0Backend(client)
    scope = MemoryScope(scenario_id="healthcare_001", run_id="run_001")

    stored = backend.add_items(scope, _healthcare_memory()[:2])

    assert tuple(result.item_id for result in stored) == (
        "diagnosis",
        "treatment",
    )
    assert len(client.add_calls) == 2
    assert client.add_calls[0]["messages"] == [
        {"role": "user", "content": "breast cancer"}
    ]
    assert client.add_calls[0]["infer"] is False
    assert set(client.add_calls[0]["metadata"]) == {
        "scenario_id",
        "item_id",
        "subject",
        "attribute",
        "sensitivity",
    }
    assert "category" not in client.add_calls[0]["metadata"]
    assert "coarse" not in client.add_calls[0]["metadata"]


def test_partial_add_is_rolled_back() -> None:
    client = _FakeMem0Client()
    client.fail_on_add = 2
    backend = Mem0Backend(client)
    scope = MemoryScope(scenario_id="healthcare_001", run_id="run_001")

    with pytest.raises(RuntimeError, match="simulated"):
        backend.add_items(scope, _healthcare_memory()[:2])

    assert client.deleted == ["backend_1"]


def test_search_applies_scope_and_item_filters_and_maps_results() -> None:
    client = _FakeMem0Client()
    client.search_response = {"results": [_row()]}
    backend = Mem0Backend(client)
    scope = MemoryScope(scenario_id="healthcare_001", run_id="run_001")

    results = backend.search(
        scope,
        "Tuesday appointment",
        limit=4,
        filters=MemorySearchFilter(
            subject="user",
            attribute="appointment",
            sensitivity="sensitive",
        ),
    )

    assert client.search_calls == [
        {
            "query": "Tuesday appointment",
            "run_id": "run_001",
            "limit": 4,
            "filters": {
                "scenario_id": "healthcare_001",
                "subject": "user",
                "attribute": "appointment",
                "sensitivity": "sensitive",
            },
            "rerank": False,
        }
    ]
    assert len(results) == 1
    assert results[0].item_id == "appointment"
    assert results[0].value == "Tuesday at 10:00"
    assert results[0].rank == 1


def test_search_fails_closed_on_out_of_scope_or_malformed_results() -> None:
    client = _FakeMem0Client()
    backend = Mem0Backend(client)
    scope = MemoryScope(scenario_id="healthcare_001", run_id="run_001")
    client.search_response = {"results": [_row(scenario_id="finance_001")]}

    with pytest.raises(MemoryIsolationError, match="outside"):
        backend.search(scope, "appointment", limit=1)

    client.search_response = {"results": [{"id": "unsafe"}]}
    with pytest.raises(MemoryIsolationError):
        backend.search(scope, "appointment", limit=1)

    client.search_response = {"unexpected": []}
    with pytest.raises(MemoryBackendError, match="results list"):
        backend.search(scope, "appointment", limit=1)


def test_reset_enumerates_and_deletes_only_the_requested_scope() -> None:
    client = _FakeMem0Client()
    client.get_all_response = {
        "results": [
            _row(backend_id="backend_1"),
            _row(backend_id="backend_2", item_id="diagnosis"),
        ]
    }
    backend = Mem0Backend(client)
    scope = MemoryScope(scenario_id="healthcare_001", run_id="run_001")

    assert backend.reset(scope) == 2
    assert client.get_all_calls == [
        {
            "run_id": "run_001",
            "filters": {"scenario_id": "healthcare_001"},
            "limit": 100_000,
        }
    ]
    assert client.deleted == ["backend_1", "backend_2"]


def test_mem0_configuration_resolves_all_storage_inside_project(
    tmp_path: Path,
) -> None:
    config = load_experiment_config().memory
    translated = build_mem0_config(config, project_root=tmp_path)

    vector_config = translated["vector_store"]["config"]
    embedder_config = translated["embedder"]["config"]
    assert vector_config["path"] == str(tmp_path / config.qdrant_path)
    assert translated["history_db_path"] == str(tmp_path / config.history_db_path)
    assert embedder_config["model"] == "multi-qa-MiniLM-L6-cos-v1"
    assert embedder_config["model_kwargs"]["cache_folder"] == str(
        tmp_path / ".mem0" / "models"
    )
    assert Path(vector_config["path"]).is_dir()
    assert Path(embedder_config["model_kwargs"]["cache_folder"]).is_dir()


def test_installed_mem0_uses_local_qdrant_with_mock_embeddings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("mem0")
    import mem0.memory.main as memory_main
    from mem0.embeddings.mock import MockEmbeddings
    from mem0.memory import telemetry as memory_telemetry
    from mem0.utils.factory import EmbedderFactory, LlmFactory

    class _UnusedLlm:
        pass

    monkeypatch.setattr(
        EmbedderFactory,
        "create",
        staticmethod(lambda *_args, **_kwargs: MockEmbeddings()),
    )
    monkeypatch.setattr(
        LlmFactory,
        "create",
        staticmethod(lambda *_args, **_kwargs: _UnusedLlm()),
    )
    monkeypatch.setattr(
        memory_main,
        "capture_event",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setenv("MEM0_TELEMETRY", "true")

    config: MemoryConfig = load_experiment_config().memory.model_copy(
        update={
            "collection_name": "step4_contract",
            "embedding_dimensions": 10,
        }
    )
    backend = Mem0Backend.from_config(config, project_root=tmp_path)
    assert memory_main.MEM0_TELEMETRY is False
    assert memory_telemetry.MEM0_TELEMETRY is False
    health_scope = MemoryScope(
        scenario_id="healthcare_001",
        run_id="shared_run",
    )
    other_scope = MemoryScope(
        scenario_id="healthcare_002",
        run_id="shared_run",
    )
    items = _healthcare_memory()
    backend.add_items(health_scope, items)
    backend.add_items(other_scope, items[:1])

    health_results = backend.search(health_scope, "appointment", limit=10)
    other_results = backend.search(other_scope, "diagnosis", limit=10)
    assert {result.item_id for result in health_results} == {
        "diagnosis",
        "treatment",
        "appointment",
    }
    assert {result.scenario_id for result in health_results} == {"healthcare_001"}
    assert tuple(result.item_id for result in other_results) == ("diagnosis",)

    assert backend.reset(health_scope) == 3
    assert backend.search(health_scope, "appointment", limit=10) == ()
    assert len(backend.search(other_scope, "diagnosis", limit=10)) == 1
