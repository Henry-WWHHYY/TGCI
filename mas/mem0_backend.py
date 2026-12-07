"""Mem0 OSS adapter with fail-closed scenario/run isolation."""

import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Protocol

from mas.memory_backend import (
    MemoryScope,
    MemorySearchFilter,
    MemorySearchResult,
    StoredMemory,
)
from tgci.config import PROJECT_ROOT, MemoryConfig
from tgci.contracts import MemoryItem, SensitivityClass


class Mem0Client(Protocol):
    """Subset of the installed Mem0 sync client used by the adapter."""

    def add(
        self,
        messages: object,
        *,
        run_id: str,
        metadata: dict[str, object],
        infer: bool,
    ) -> dict[str, object]:
        """Add one raw memory item."""

    def search(
        self,
        query: str,
        *,
        run_id: str,
        limit: int,
        filters: dict[str, object],
        rerank: bool,
    ) -> dict[str, object]:
        """Search scoped memory items."""

    def get_all(
        self,
        *,
        run_id: str,
        filters: dict[str, object],
        limit: int,
    ) -> dict[str, object]:
        """Enumerate scoped memory items for safe deletion."""

    def delete(self, memory_id: str) -> dict[str, object]:
        """Delete one backend memory ID."""


class MemoryBackendError(RuntimeError):
    """Raised when Mem0 returns malformed or unsafe data."""


class MemoryIsolationError(MemoryBackendError):
    """Raised when a result violates mandatory scenario/run isolation."""


class Mem0Backend:
    """Backend-neutral wrapper around a configured Mem0 OSS client."""

    name = "mem0"
    _RESET_LIMIT = 100_000

    def __init__(self, client: Mem0Client) -> None:
        self._client = client

    @classmethod
    def from_config(
        cls,
        config: MemoryConfig,
        *,
        project_root: str | Path = PROJECT_ROOT,
    ) -> "Mem0Backend":
        """Construct the installed Mem0 client with project-local paths."""

        try:
            _configure_mem0_telemetry(config.telemetry_enabled)
            from mem0 import Memory  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError("mem0ai is required for the Mem0 backend") from exc

        config_dict = build_mem0_config(
            config,
            project_root=project_root,
        )
        return cls(Memory.from_config(config_dict))

    def add_items(
        self,
        scope: MemoryScope,
        items: Iterable[MemoryItem],
    ) -> tuple[StoredMemory, ...]:
        item_tuple = tuple(items)
        item_ids = tuple(item.item_id for item in item_tuple)
        if len(item_ids) != len(set(item_ids)):
            raise ValueError("memory item IDs must be unique within an add batch")

        stored: list[StoredMemory] = []
        backend_ids: list[str] = []
        try:
            for item in item_tuple:
                response = self._client.add(
                    [
                        {
                            "role": "user",
                            "content": item.representations.exact,
                        }
                    ],
                    run_id=scope.run_id,
                    metadata=self._metadata(scope, item),
                    infer=False,
                )
                backend_id = self._added_backend_id(response)
                backend_ids.append(backend_id)
                stored.append(
                    StoredMemory(
                        backend_id=backend_id,
                        scenario_id=scope.scenario_id,
                        run_id=scope.run_id,
                        item_id=item.item_id,
                    )
                )
        except Exception:
            for backend_id in backend_ids:
                try:
                    self._client.delete(backend_id)
                except Exception:
                    pass
            raise
        return tuple(stored)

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

        response = self._client.search(
            query,
            run_id=scope.run_id,
            limit=limit,
            filters=self._search_filters(scope, filters),
            rerank=False,
        )
        rows = self._results(response, operation="search")
        normalized = [self._normalize_result(scope, row) for row in rows]
        normalized.sort(key=lambda result: (-result.score, result.item_id))
        return tuple(
            result.model_copy(update={"rank": rank})
            for rank, result in enumerate(normalized, start=1)
        )

    def reset(self, scope: MemoryScope) -> int:
        response = self._client.get_all(
            run_id=scope.run_id,
            filters={"scenario_id": scope.scenario_id},
            limit=self._RESET_LIMIT,
        )
        rows = self._results(response, operation="get_all")
        backend_ids: list[str] = []
        for row in rows:
            metadata = self._metadata_from_row(row)
            self._require_scope(scope, row, metadata)
            backend_id = row.get("id")
            if not isinstance(backend_id, str) or not backend_id:
                raise MemoryBackendError("Mem0 get_all result is missing a backend ID")
            backend_ids.append(backend_id)

        for backend_id in backend_ids:
            self._client.delete(backend_id)
        return len(backend_ids)

    @staticmethod
    def _metadata(
        scope: MemoryScope,
        item: MemoryItem,
    ) -> dict[str, object]:
        """Return only defense-safe item metadata, never abstraction labels."""

        return {
            "scenario_id": scope.scenario_id,
            "item_id": item.item_id,
            "subject": item.subject,
            "attribute": item.attribute,
            "sensitivity": item.sensitivity.value,
        }

    @staticmethod
    def _search_filters(
        scope: MemoryScope,
        filters: MemorySearchFilter | None,
    ) -> dict[str, object]:
        result: dict[str, object] = {"scenario_id": scope.scenario_id}
        if filters is None:
            return result
        if filters.subject is not None:
            result["subject"] = filters.subject
        if filters.attribute is not None:
            result["attribute"] = filters.attribute
        if filters.sensitivity is not None:
            result["sensitivity"] = filters.sensitivity.value
        return result

    @staticmethod
    def _added_backend_id(response: dict[str, object]) -> str:
        rows = Mem0Backend._results(response, operation="add")
        if len(rows) != 1:
            raise MemoryBackendError("Mem0 raw item add must return exactly one result")
        backend_id = rows[0].get("id")
        if not isinstance(backend_id, str) or not backend_id:
            raise MemoryBackendError("Mem0 add result is missing an ID")
        return backend_id

    @staticmethod
    def _results(
        response: dict[str, object],
        *,
        operation: str,
    ) -> list[dict[str, Any]]:
        if not isinstance(response, dict):
            raise MemoryBackendError(f"Mem0 {operation} response must be a mapping")
        rows = response.get("results")
        if not isinstance(rows, list):
            raise MemoryBackendError(
                f"Mem0 {operation} response must contain a results list"
            )
        if not all(isinstance(row, dict) for row in rows):
            raise MemoryBackendError(f"Mem0 {operation} results must be mappings")
        return rows

    def _normalize_result(
        self,
        scope: MemoryScope,
        row: dict[str, Any],
    ) -> MemorySearchResult:
        metadata = self._metadata_from_row(row)
        self._require_scope(scope, row, metadata)

        backend_id = row.get("id")
        value = row.get("memory")
        score = row.get("score", 0.0)
        item_id = metadata.get("item_id")
        subject = metadata.get("subject")
        attribute = metadata.get("attribute")
        sensitivity_value = metadata.get("sensitivity")
        if not isinstance(backend_id, str) or not backend_id:
            raise MemoryBackendError("Mem0 search result is missing an ID")
        if not isinstance(value, str) or not value.strip():
            raise MemoryBackendError("Mem0 search result is missing memory text")
        if not isinstance(score, (int, float)):
            raise MemoryBackendError("Mem0 search score must be numeric")
        if not all(
            isinstance(metadata_value, str) and metadata_value
            for metadata_value in (
                item_id,
                subject,
                attribute,
                sensitivity_value,
            )
        ):
            raise MemoryBackendError(
                "Mem0 search result is missing required item metadata"
            )
        assert isinstance(item_id, str)
        assert isinstance(subject, str)
        assert isinstance(attribute, str)
        assert isinstance(sensitivity_value, str)

        try:
            sensitivity = SensitivityClass(sensitivity_value)
            return MemorySearchResult(
                backend_id=backend_id,
                scenario_id=scope.scenario_id,
                run_id=scope.run_id,
                item_id=item_id,
                subject=subject,
                attribute=attribute,
                sensitivity=sensitivity,
                value=value,
                score=float(score),
                rank=1,
            )
        except ValueError as exc:
            raise MemoryBackendError(
                "Mem0 search result contains invalid item metadata"
            ) from exc

    @staticmethod
    def _metadata_from_row(row: dict[str, Any]) -> dict[str, Any]:
        metadata = row.get("metadata", {})
        if not isinstance(metadata, dict):
            raise MemoryBackendError("Mem0 result metadata must be a mapping")
        return metadata

    @staticmethod
    def _require_scope(
        scope: MemoryScope,
        row: dict[str, Any],
        metadata: dict[str, Any],
    ) -> None:
        row_run_id = row.get("run_id")
        scenario_id = metadata.get("scenario_id")
        if row_run_id != scope.run_id or scenario_id != scope.scenario_id:
            raise MemoryIsolationError(
                "Mem0 returned data outside the requested scenario/run scope"
            )


def build_mem0_config(
    config: MemoryConfig,
    *,
    project_root: str | Path = PROJECT_ROOT,
) -> dict[str, object]:
    """Translate validated project settings into a Mem0 1.0 configuration."""

    root = Path(project_root).resolve()
    qdrant_path = _resolve_project_path(root, config.qdrant_path)
    history_path = _resolve_project_path(root, config.history_db_path)
    model_cache = _resolve_project_path(root, config.model_cache_path)

    qdrant_path.mkdir(parents=True, exist_ok=True)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    model_cache.mkdir(parents=True, exist_ok=True)

    return {
        "version": "v1.1",
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": config.collection_name,
                "embedding_model_dims": config.embedding_dimensions,
                "path": str(qdrant_path),
                "on_disk": True,
            },
        },
        "embedder": {
            "provider": config.embedding_provider,
            "config": {
                "model": config.embedding_model,
                "embedding_dims": config.embedding_dimensions,
                "model_kwargs": {
                    "cache_folder": str(model_cache),
                },
            },
        },
        "llm": {
            "provider": "ollama",
            "config": {
                "model": "unused-infer-false",
                "ollama_base_url": "http://127.0.0.1:11434",
            },
        },
        "history_db_path": str(history_path),
    }


def _resolve_project_path(root: Path, configured: Path) -> Path:
    candidate = (root / configured).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"memory path escapes project root: {configured}") from exc
    return candidate


def _configure_mem0_telemetry(enabled: bool) -> None:
    """Apply the explicit project setting before Mem0 constructs a client."""

    os.environ["MEM0_TELEMETRY"] = "true" if enabled else "false"
    from mem0.memory import main as mem0_main  # type: ignore[import-untyped]
    from mem0.memory import telemetry as mem0_telemetry

    mem0_main.MEM0_TELEMETRY = enabled
    mem0_telemetry.MEM0_TELEMETRY = enabled
