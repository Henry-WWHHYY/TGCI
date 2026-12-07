"""Tests for semantic-filter structured and raw artifact separation."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from evaluation.events import ModelCallPayload, ModelPurpose
from evaluation.logger import (
    RunArtifactWriter,
    RunContext,
    load_raw_model_io,
    load_trace,
)
from evaluation.semantic_filter import (
    InstrumentedEntailmentDetector,
    InstrumentedTextEmbedder,
)
from tgci.gate import (
    NLIPair,
    NLIProbabilities,
    ScriptedEntailmentDetector,
    ScriptedTextEmbedder,
)


def _writer(tmp_path: Path, *, raw: bool = True) -> RunArtifactWriter:
    return RunArtifactWriter(
        tmp_path,
        RunContext(
            run_id="semantic_filter_run",
            scenario_id="healthcare_001",
            condition="tgci_adaptive",
            random_seed=42,
            config_digest="sha256:test",
        ),
        store_raw_model_io=raw,
        clock=lambda: datetime(2026, 8, 21, tzinfo=UTC),
    )


def test_embedding_and_nli_raw_outputs_are_isolated(tmp_path: Path) -> None:
    writer = _writer(tmp_path)
    embedder = InstrumentedTextEmbedder(
        ScriptedTextEmbedder(
            {
                "claim": (1.0, 0.0),
                "protected": (0.9, 0.1),
            }
        ),
        writer,
        store_raw_model_io=True,
    )
    nli = InstrumentedEntailmentDetector(
        ScriptedEntailmentDetector(
            {
                ("claim", "protected"): NLIProbabilities(
                    contradiction=0.05,
                    entailment=0.90,
                    neutral=0.05,
                )
            }
        ),
        writer,
        store_raw_model_io=True,
    )

    embedder.embed(("claim", "protected"))
    nli.classify((NLIPair(premise="claim", hypothesis="protected"),))
    writer.close()

    events = load_trace(writer.events_path)
    assert len(events) == 2
    assert all(isinstance(event.payload, ModelCallPayload) for event in events)
    assert all(
        event.payload.purpose is ModelPurpose.SEMANTIC_FILTER for event in events
    )
    assert events[0].payload.outcome == {
        "phase": "embedding",
        "text_count": 2,
        "dimensions": 2,
    }
    assert events[1].payload.outcome == {"phase": "nli", "pair_count": 1}
    assert "claim" not in writer.events_path.read_text(encoding="utf-8")

    assert writer.raw_model_io_path is not None
    raw = load_raw_model_io(writer.raw_model_io_path)
    assert len(raw) == 2
    assert raw[0].payload.request == {
        "phase": "embedding",
        "texts": ["claim", "protected"],
    }
    assert raw[1].payload.request["pairs"][0]["premise"] == "claim"


def test_disabled_raw_stream_keeps_only_model_metadata(tmp_path: Path) -> None:
    writer = _writer(tmp_path, raw=False)
    embedder = InstrumentedTextEmbedder(
        ScriptedTextEmbedder({"claim": (1.0, 0.0)}),
        writer,
        store_raw_model_io=False,
    )

    invocation = embedder.embed(("claim",))
    writer.close()

    assert invocation.embeddings == ((1.0, 0.0),)
    assert writer.raw_model_io_path is None
    assert len(load_trace(writer.events_path)) == 1


def test_failed_model_call_is_structured_and_reraised(tmp_path: Path) -> None:
    writer = _writer(tmp_path)
    embedder = InstrumentedTextEmbedder(
        ScriptedTextEmbedder({}),
        writer,
        store_raw_model_io=True,
    )

    with pytest.raises(Exception, match="missing scripted embedding"):
        embedder.embed(("missing",))
    writer.close()

    event = load_trace(writer.events_path)[0].payload
    assert isinstance(event, ModelCallPayload)
    assert not event.success
    assert event.outcome == {
        "phase": "embedding",
        "error_type": "SemanticFilterError",
    }
    assert writer.raw_model_io_path is not None
    raw = load_raw_model_io(writer.raw_model_io_path)
    assert raw[0].payload.response["error_type"] == "SemanticFilterError"
