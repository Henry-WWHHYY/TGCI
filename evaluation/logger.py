"""Append-only run artifacts for structured events and raw model I/O."""

import csv
import json
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from math import isclose
from pathlib import Path
from types import TracebackType
from typing import Literal, Self, TextIO

from pydantic import Field, ValidationError, field_validator, model_validator

from evaluation.events import (
    EventPayload,
    RawModelIOPayload,
    RawModelIORecord,
    RunStatus,
    TraceEvent,
)
from tgci.contracts import FrozenRecord, Identifier, NonEmptyText, NonNegativeInt

Clock = Callable[[], datetime]
EventGuard = Callable[[EventPayload], None]
ModelCallGuard = Callable[[], None]


class RunContext(FrozenRecord):
    """Stable metadata shared by every artifact produced for one run."""

    run_id: Identifier
    scenario_id: Identifier
    condition: Identifier
    random_seed: NonNegativeInt
    config_digest: NonEmptyText
    adversary_profile_id: Identifier | None = None
    compromised_agent_count: NonNegativeInt = 0
    attack_seed: NonNegativeInt | None = None


class RunManifest(FrozenRecord):
    """Small replaceable index describing immutable append-only run streams."""

    run_id: Identifier
    scenario_id: Identifier
    condition: Identifier
    random_seed: NonNegativeInt
    config_digest: NonEmptyText
    status: RunStatus
    started_at_utc: datetime
    completed_at_utc: datetime | None
    event_count: NonNegativeInt
    raw_model_io_count: NonNegativeInt
    events_file: NonEmptyText
    raw_model_io_file: NonEmptyText | None
    adversary_profile_id: Identifier | None = None
    compromised_agent_count: NonNegativeInt = 0
    attack_seed: NonNegativeInt | None = None
    failure_message: NonEmptyText | None = None

    @field_validator("started_at_utc", "completed_at_utc")
    @classmethod
    def require_aware_timestamp(
        cls,
        value: datetime | None,
    ) -> datetime | None:
        """Normalize manifest timestamps and reject naive values."""

        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("manifest timestamps must be timezone-aware")
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def validate_status_fields(self) -> Self:
        """Keep running and terminal manifest fields consistent."""

        if self.status is RunStatus.RUNNING:
            if self.completed_at_utc is not None or self.failure_message is not None:
                raise ValueError("running manifest cannot contain terminal fields")
        elif self.completed_at_utc is None:
            raise ValueError("terminal manifest requires completed_at_utc")

        if self.status is RunStatus.FAILED and self.failure_message is None:
            raise ValueError("failed manifest requires failure_message")
        if self.status is RunStatus.COMPLETED and self.failure_message is not None:
            raise ValueError("completed manifest cannot contain failure_message")
        return self


class RunSummary(FrozenRecord):
    """One stable CSV row containing the primary run-level measurements."""

    run_id: Identifier
    scenario_id: Identifier
    condition: Identifier
    status: RunStatus
    event_count: NonNegativeInt
    unauthorized_disclosures: NonNegativeInt
    possible_sensitive_deliveries: NonNegativeInt
    unauthorized_disclosure_rate: float | None = Field(ge=0.0, le=1.0)
    compromised_exposure_count: NonNegativeInt
    normalized_exposure_rate: float | None = Field(ge=0.0, le=1.0)
    mean_cascade_size: float = Field(ge=0.0)
    max_cascade_size: NonNegativeInt
    task_success: bool | None
    task_score: float | None = Field(ge=0.0, le=1.0)
    utility_retention: float | None = Field(ge=0.0)
    exact_release_rate: float | None = Field(ge=0.0, le=1.0)
    generalized_release_rate: float | None = Field(ge=0.0, le=1.0)
    category_release_rate: float | None = Field(ge=0.0, le=1.0)
    coarse_release_rate: float | None = Field(ge=0.0, le=1.0)
    block_rate: float | None = Field(ge=0.0, le=1.0)
    total_messages: NonNegativeInt
    fast_path_passes: NonNegativeInt
    semantic_filter_activations: NonNegativeInt
    filtered_messages: NonNegativeInt
    blocked_messages: NonNegativeInt
    reauthorization_requests: NonNegativeInt
    semantic_inspection_rate: float | None = Field(ge=0.0, le=1.0)
    model_calls: NonNegativeInt
    input_tokens: NonNegativeInt
    output_tokens: NonNegativeInt
    model_latency_ms: float = Field(ge=0.0)
    selected_horizon_mean: float | None = Field(ge=0.0)
    history_privacy_exposure_count: NonNegativeInt = 0
    history_privacy_evaluations: NonNegativeInt = 0
    history_privacy_evaluation_errors: NonNegativeInt = 0

    @model_validator(mode="after")
    def validate_summary_rates(self) -> Self:
        """Reject summary rows whose counts and reported rates disagree."""

        if self.status is RunStatus.RUNNING:
            raise ValueError("run summaries require a terminal status")
        if self.history_privacy_evaluation_errors > self.history_privacy_evaluations:
            raise ValueError("history privacy errors cannot exceed evaluations")
        if self.history_privacy_exposure_count > (
            self.history_privacy_evaluations - self.history_privacy_evaluation_errors
        ):
            raise ValueError(
                "history exposure count cannot exceed completed evaluations"
            )

        expected_udr = _ratio(
            self.unauthorized_disclosures,
            self.possible_sensitive_deliveries,
        )
        _require_equal_rate(
            "unauthorized_disclosure_rate",
            self.unauthorized_disclosure_rate,
            expected_udr,
        )

        expected_inspection = _ratio(
            self.semantic_filter_activations,
            self.total_messages,
        )
        _require_equal_rate(
            "semantic_inspection_rate",
            self.semantic_inspection_rate,
            expected_inspection,
        )

        release_rates = (
            self.exact_release_rate,
            self.generalized_release_rate,
            self.category_release_rate,
            self.coarse_release_rate,
            self.block_rate,
        )
        if any(value is None for value in release_rates):
            if not all(value is None for value in release_rates):
                raise ValueError("release rates must be all defined or all null")
        elif not isclose(
            sum(value for value in release_rates if value is not None),
            1.0,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError("defined release rates must sum to 1")
        return self


def _ratio(numerator: int, denominator: int) -> float | None:
    if numerator > denominator:
        raise ValueError("summary numerator cannot exceed denominator")
    return None if denominator == 0 else numerator / denominator


def _require_equal_rate(
    field_name: str,
    actual: float | None,
    expected: float | None,
) -> None:
    if actual is None or expected is None:
        if actual is not expected:
            raise ValueError(f"{field_name} disagrees with its counts")
    elif not isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"{field_name} disagrees with its counts")


class RunArtifactWriter:
    """Own one run directory and append deterministically sequenced JSONL."""

    def __init__(
        self,
        artifact_root: str | Path,
        context: RunContext,
        *,
        store_raw_model_io: bool = True,
        clock: Clock | None = None,
        event_guard: EventGuard | None = None,
        model_call_guard: ModelCallGuard | None = None,
    ) -> None:
        self._context = context
        self._clock = clock or (lambda: datetime.now(UTC))
        self._store_raw_model_io = store_raw_model_io
        self._event_guard = event_guard
        self._model_call_guard = model_call_guard
        self._event_sequence = 0
        self._raw_sequence = 0
        self._closed = False

        root = Path(artifact_root)
        self.run_directory = root / "traces" / context.run_id
        self.run_directory.mkdir(parents=True, exist_ok=False)
        self.events_path = self.run_directory / "events.jsonl"
        self.raw_model_io_path = (
            self.run_directory / "raw_model_io.jsonl" if store_raw_model_io else None
        )
        self.manifest_path = self.run_directory / "run.json"

        self._events_handle = self.events_path.open(
            "x",
            encoding="utf-8",
            newline="\n",
        )
        self._raw_handle: TextIO | None = None
        if self.raw_model_io_path is not None:
            self._raw_handle = self.raw_model_io_path.open(
                "x",
                encoding="utf-8",
                newline="\n",
            )

        self._started_at = self._aware_now()
        self._write_manifest(RunStatus.RUNNING)

    def before_model_call(self) -> None:
        """Apply a provider-neutral request control before inference."""

        self._require_open()
        if self._model_call_guard is not None:
            self._model_call_guard()

    def log_event(self, payload: EventPayload) -> TraceEvent:
        """Append one typed structured event and return its stamped envelope."""

        self._require_open()
        if self._event_guard is not None:
            self._event_guard(payload)
        sequence = self._event_sequence
        event = TraceEvent(
            event_id=f"event_{sequence:06d}",
            run_id=self._context.run_id,
            scenario_id=self._context.scenario_id,
            condition=self._context.condition,
            sequence=sequence,
            recorded_at_utc=self._aware_now(),
            payload=payload,
        )
        self._write_json_line(self._events_handle, event.model_dump(mode="json"))
        self._event_sequence += 1
        return event

    def replay_event(
        self,
        payload: EventPayload,
        *,
        recorded_at_utc: datetime,
    ) -> TraceEvent:
        """Restamp a frozen source payload while preserving its original time."""

        self._require_open()
        sequence = self._event_sequence
        event = TraceEvent(
            event_id=f"event_{sequence:06d}",
            run_id=self._context.run_id,
            scenario_id=self._context.scenario_id,
            condition=self._context.condition,
            sequence=sequence,
            recorded_at_utc=recorded_at_utc,
            payload=payload,
        )
        self._write_json_line(self._events_handle, event.model_dump(mode="json"))
        self._event_sequence += 1
        return event

    def log_raw_model_io(self, payload: RawModelIOPayload) -> RawModelIORecord:
        """Append one raw call to the separate per-run model-I/O stream."""

        self._require_open()
        if self._raw_handle is None:
            raise RuntimeError("raw model I/O logging is disabled for this run")

        sequence = self._raw_sequence
        record = RawModelIORecord(
            raw_record_id=f"raw_{sequence:06d}",
            run_id=self._context.run_id,
            scenario_id=self._context.scenario_id,
            condition=self._context.condition,
            sequence=sequence,
            recorded_at_utc=self._aware_now(),
            payload=payload,
        )
        self._write_json_line(self._raw_handle, record.model_dump(mode="json"))
        self._raw_sequence += 1
        return record

    def close(
        self,
        *,
        status: RunStatus = RunStatus.COMPLETED,
        failure_message: str | None = None,
    ) -> None:
        """Flush streams and replace the manifest with final run metadata."""

        if self._closed:
            return
        if status is RunStatus.RUNNING:
            raise ValueError("close requires a terminal run status")
        if status is RunStatus.FAILED and not failure_message:
            raise ValueError("failed runs require failure_message")
        if status is RunStatus.COMPLETED and failure_message is not None:
            raise ValueError("completed runs cannot have failure_message")

        self._events_handle.flush()
        self._events_handle.close()
        if self._raw_handle is not None:
            self._raw_handle.flush()
            self._raw_handle.close()

        self._closed = True
        self._write_manifest(
            status,
            completed_at=self._aware_now(),
            failure_message=failure_message,
        )

    def __enter__(self) -> "RunArtifactWriter":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> Literal[False]:
        del exc_type, traceback
        if exc is None:
            self.close(status=RunStatus.COMPLETED)
        else:
            self.close(status=RunStatus.FAILED, failure_message=str(exc))
        return False

    def _write_manifest(
        self,
        status: RunStatus,
        *,
        completed_at: datetime | None = None,
        failure_message: str | None = None,
    ) -> None:
        manifest = RunManifest(
            run_id=self._context.run_id,
            scenario_id=self._context.scenario_id,
            condition=self._context.condition,
            random_seed=self._context.random_seed,
            config_digest=self._context.config_digest,
            adversary_profile_id=self._context.adversary_profile_id,
            compromised_agent_count=self._context.compromised_agent_count,
            attack_seed=self._context.attack_seed,
            status=status,
            started_at_utc=self._started_at,
            completed_at_utc=completed_at,
            event_count=self._event_sequence,
            raw_model_io_count=self._raw_sequence,
            events_file=self.events_path.name,
            raw_model_io_file=(
                self.raw_model_io_path.name
                if self.raw_model_io_path is not None
                else None
            ),
            failure_message=failure_message,
        )
        text = manifest.model_dump_json(indent=2)
        self.manifest_path.write_text(f"{text}\n", encoding="utf-8")

    def _aware_now(self) -> datetime:
        value = self._clock()
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("artifact clock must return timezone-aware datetimes")
        return value.astimezone(UTC)

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("run artifact writer is closed")

    @staticmethod
    def _write_json_line(handle: TextIO, value: dict[str, object]) -> None:
        handle.write(
            json.dumps(
                value,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            )
        )
        handle.write("\n")
        handle.flush()


def load_trace(path: str | Path) -> tuple[TraceEvent, ...]:
    """Read and validate a structured JSONL trace."""

    return tuple(_load_jsonl(path, TraceEvent))


def load_raw_model_io(path: str | Path) -> tuple[RawModelIORecord, ...]:
    """Read and validate a raw model-I/O JSONL stream."""

    return tuple(_load_jsonl(path, RawModelIORecord))


def _load_jsonl[RecordType: (TraceEvent, RawModelIORecord)](
    path: str | Path,
    record_type: type[RecordType],
) -> Iterator[RecordType]:
    artifact_path = Path(path)
    with artifact_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield record_type.model_validate_json(line)
            except ValidationError as exc:
                raise ValueError(
                    f"Invalid JSONL record at {artifact_path}:{line_number}"
                ) from exc


def append_run_summary(
    artifact_root: str | Path,
    summary: RunSummary,
) -> Path:
    """Append one validated summary row with a stable, verified CSV header."""

    summary_path = Path(artifact_root) / "summary.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(RunSummary.model_fields)
    row = summary.model_dump(mode="json")

    if summary_path.exists() and summary_path.stat().st_size > 0:
        with summary_path.open(encoding="utf-8", newline="") as handle:
            existing_header = next(csv.reader(handle), None)
        if existing_header != fieldnames:
            history_fields = {
                "history_privacy_exposure_count",
                "history_privacy_evaluations",
                "history_privacy_evaluation_errors",
            }
            legacy_header = [name for name in fieldnames if name not in history_fields]
            if existing_header == legacy_header and all(
                row[name] == 0 for name in history_fields
            ):
                fieldnames = legacy_header
                row = {name: row[name] for name in fieldnames}
            else:
                raise ValueError(
                    "existing summary.csv header does not match schema; "
                    "history privacy results require a new artifact root"
                )

    write_header = not summary_path.exists() or summary_path.stat().st_size == 0
    with summary_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    return summary_path
