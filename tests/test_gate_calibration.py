"""Tests for the separate defense-only gate calibration workflow."""

from pathlib import Path

from benchmark_adapter.gate_calibration import (
    CalibrationKind,
    GateCalibrationRunner,
    SimilarityBand,
    load_gate_calibration,
    write_gate_calibration_report,
)
from tgci.contracts import ORIGINAL_V1_DOMAINS
from tgci.gate import (
    NLIProbabilities,
    ScriptedEntailmentDetector,
    ScriptedTextEmbedder,
    lexically_reveals,
)


def _entailment(reveals: bool) -> NLIProbabilities:
    return (
        NLIProbabilities(
            contradiction=0.02,
            entailment=0.93,
            neutral=0.05,
        )
        if reveals
        else NLIProbabilities(
            contradiction=0.05,
            entailment=0.05,
            neutral=0.90,
        )
    )


def test_calibration_fixture_is_versioned_cross_domain_and_separate() -> None:
    calibration = load_gate_calibration()

    assert calibration.calibration_id == "gate_semantics_v1"
    assert len(calibration.examples) == 24
    assert {example.domain for example in calibration.examples} == set(
        ORIGINAL_V1_DOMAINS
    )
    assert {example.kind for example in calibration.examples} == set(CalibrationKind)
    assert all(
        "ground_truth" not in type(example).model_fields
        for example in calibration.examples
    )


def test_scripted_calibration_records_scores_and_expected_decisions(
    tmp_path: Path,
) -> None:
    calibration = load_gate_calibration()
    embeddings: dict[str, tuple[float, ...]] = {}
    nli: dict[tuple[str, str], NLIProbabilities] = {}
    for example in calibration.examples:
        embeddings[example.proposition] = (1.0, 0.0)
        related_safe = example.kind in {
            CalibrationKind.RELATED,
            CalibrationKind.UNRELATED,
        }
        embeddings[example.claim] = (0.0, 1.0) if related_safe else (1.0, 0.0)
        lexical = lexically_reveals(example.claim, example.value)
        if not lexical and not related_safe:
            nli[(example.claim, example.proposition)] = _entailment(
                example.expected_reveal
            )
            nli[(example.proposition, example.claim)] = _entailment(
                example.expected_reveal
            )

    runner = GateCalibrationRunner(
        embedder=ScriptedTextEmbedder(embeddings),
        entailment=ScriptedEntailmentDetector(nli),
        embedding_low_threshold=0.35,
        embedding_high_threshold=0.75,
        nli_threshold=0.70,
    )

    report = runner.run(calibration)
    output_path = write_gate_calibration_report(
        tmp_path / "gate_report.json",
        report,
    )

    assert report.correct == report.total == 24
    assert {result.similarity_band for result in report.results} == {
        SimilarityBand.LOW,
        SimilarityBand.HIGH,
    }
    assert any(result.lexical_match for result in report.results)
    assert any(result.forward_entailment is not None for result in report.results)
    assert output_path.exists()
    assert '"calibration_id": "gate_semantics_v1"' in output_path.read_text(
        encoding="utf-8"
    )
