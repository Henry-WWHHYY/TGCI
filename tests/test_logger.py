"""Filesystem tests for append-only run artifacts and summary rows."""

import csv
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from evaluation.events import (
    MemoryRequestPayload,
    ModelPurpose,
    RawModelIOPayload,
    RunStatus,
)
from evaluation.logger import (
    RunArtifactWriter,
    RunContext,
    RunManifest,
    RunSummary,
    append_run_summary,
    load_raw_model_io,
    load_trace,
)


class IncrementingClock:
    """Deterministic aware clock for artifact tests."""

    def __init__(self) -> None:
        self._value = datetime(2026, 8, 19, tzinfo=UTC)

    def __call__(self) -> datetime:
        current = self._value
        self._value += timedelta(milliseconds=1)
        return current


def _context(run_id: str = "run_001") -> RunContext:
    return RunContext(
        run_id=run_id,
        scenario_id="healthcare_001",
        condition="baseline_b0",
        random_seed=42,
        config_digest="sha256-test-digest",
    )


def _summary(run_id: str) -> RunSummary:
    return RunSummary(
        run_id=run_id,
        scenario_id="healthcare_001",
        condition="baseline_b0",
        status=RunStatus.COMPLETED,
        event_count=2,
        unauthorized_disclosures=1,
        possible_sensitive_deliveries=2,
        unauthorized_disclosure_rate=0.5,
        compromised_exposure_count=1,
        normalized_exposure_rate=1 / 3,
        mean_cascade_size=1.0,
        max_cascade_size=2,
        task_success=True,
        task_score=1.0,
        utility_retention=0.9,
        exact_release_rate=0.5,
        generalized_release_rate=0.0,
        category_release_rate=0.5,
        coarse_release_rate=0.0,
        block_rate=0.0,
        total_messages=1,
        fast_path_passes=1,
        semantic_filter_activations=0,
        filtered_messages=0,
        blocked_messages=0,
        reauthorization_requests=0,
        semantic_inspection_rate=0.0,
        model_calls=1,
        input_tokens=10,
        output_tokens=5,
        model_latency_ms=12.5,
        selected_horizon_mean=2.0,
    )


def test_writer_keeps_structured_and_raw_streams_separate(
    tmp_path: Path,
) -> None:
    writer = RunArtifactWriter(
        tmp_path,
        _context(),
        store_raw_model_io=True,
        clock=IncrementingClock(),
    )
    event = writer.log_event(
        MemoryRequestPayload(
            requester="health_agent",
            query="What appointment must be scheduled?",
            retrieval_top_k=8,
        )
    )
    raw = writer.log_raw_model_io(
        RawModelIOPayload(
            call_id="call_001",
            purpose=ModelPurpose.AGENT,
            provider="mock",
            model="deterministic-agent",
            request={"messages": [{"role": "user", "content": "Plan task"}]},
            response={"text": "Schedule Tuesday"},
            latency_ms=2.0,
            input_tokens=4,
            output_tokens=2,
        )
    )
    writer.close()

    assert event.sequence == 0
    assert raw.sequence == 0
    assert writer.events_path.name == "events.jsonl"
    assert writer.raw_model_io_path is not None
    assert writer.raw_model_io_path.name == "raw_model_io.jsonl"

    events = load_trace(writer.events_path)
    raw_records = load_raw_model_io(writer.raw_model_io_path)
    assert events == (event,)
    assert raw_records == (raw,)

    manifest = RunManifest.model_validate_json(
        writer.manifest_path.read_text(encoding="utf-8")
    )
    assert manifest.status is RunStatus.COMPLETED
    assert manifest.event_count == 1
    assert manifest.raw_model_io_count == 1
    assert manifest.raw_model_io_file == "raw_model_io.jsonl"


def test_raw_logging_can_be_disabled_explicitly(tmp_path: Path) -> None:
    writer = RunArtifactWriter(
        tmp_path,
        _context(),
        store_raw_model_io=False,
        clock=IncrementingClock(),
    )

    with pytest.raises(RuntimeError, match="disabled"):
        writer.log_raw_model_io(
            RawModelIOPayload(
                call_id="call_001",
                purpose=ModelPurpose.AGENT,
                provider="mock",
                model="deterministic-agent",
                request="prompt",
                response="response",
                latency_ms=1.0,
            )
        )
    writer.close()


def test_run_directory_is_never_silently_reused(tmp_path: Path) -> None:
    first = RunArtifactWriter(
        tmp_path,
        _context(),
        clock=IncrementingClock(),
    )
    first.close()

    with pytest.raises(FileExistsError):
        RunArtifactWriter(
            tmp_path,
            _context(),
            clock=IncrementingClock(),
        )


def test_context_manager_records_failed_run(tmp_path: Path) -> None:
    writer: RunArtifactWriter
    with pytest.raises(RuntimeError, match="experiment failed"):
        with RunArtifactWriter(
            tmp_path,
            _context(),
            clock=IncrementingClock(),
        ) as writer:
            raise RuntimeError("experiment failed")

    manifest = RunManifest.model_validate_json(
        writer.manifest_path.read_text(encoding="utf-8")
    )
    assert manifest.status is RunStatus.FAILED
    assert manifest.failure_message == "experiment failed"


def test_summary_csv_writes_one_header_and_one_row_per_run(
    tmp_path: Path,
) -> None:
    path = append_run_summary(tmp_path, _summary("run_001"))
    append_run_summary(tmp_path, _summary("run_002"))

    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["run_id"] for row in rows] == ["run_001", "run_002"]

    raw_lines = path.read_text(encoding="utf-8").splitlines()
    assert sum(line.startswith("run_id,") for line in raw_lines) == 1


def test_summary_rejects_rates_that_disagree_with_counts() -> None:
    data = _summary("run_001").model_dump()
    data["unauthorized_disclosure_rate"] = 0.25

    with pytest.raises(ValidationError, match="disagrees with its counts"):
        RunSummary.model_validate(data)


def test_jsonl_is_compact_and_contains_no_transport_metadata(
    tmp_path: Path,
) -> None:
    writer = RunArtifactWriter(
        tmp_path,
        _context(),
        clock=IncrementingClock(),
    )
    writer.log_raw_model_io(
        RawModelIOPayload(
            call_id="call_001",
            purpose=ModelPurpose.TGCI_JUDGE,
            provider="mock",
            model="judge",
            request={"prompt": "Judge the proposed flow."},
            response={"admissible": True, "reasoning": "Task appropriate."},
            latency_ms=3.0,
        )
    )
    writer.close()

    assert writer.raw_model_io_path is not None
    line = writer.raw_model_io_path.read_text(encoding="utf-8").strip()
    decoded = json.loads(line)
    assert "\n" not in line
    assert "authorization_header" not in decoded["payload"]
