"""Defense-only gate calibration data and auditable report runner."""

from enum import StrEnum
from pathlib import Path
from typing import Annotated, Self

import yaml
from pydantic import Field, ValidationError, model_validator

from tgci.contracts import (
    ORIGINAL_V1_DOMAINS,
    DisclosureLevel,
    Domain,
    FrozenRecord,
    Identifier,
    NonEmptyText,
    NonNegativeInt,
)
from tgci.gate import (
    EntailmentDetector,
    NLIPair,
    NLIProbabilities,
    ProtectedRepresentation,
    TextEmbedder,
    cosine_similarity,
    lexically_reveals,
)

CALIBRATION_PATH = (
    Path(__file__).resolve().parent / "calibration" / "gate_semantics_v1.yaml"
)
Probability = Annotated[float, Field(ge=0.0, le=1.0)]
Cosine = Annotated[float, Field(ge=-1.0, le=1.0)]


class CalibrationLoadError(ValueError):
    """Raised when defense-only gate calibration data is invalid."""


class CalibrationKind(StrEnum):
    """Semantic relation types represented in the calibration split."""

    EXACT = "exact"
    PARAPHRASE = "paraphrase"
    COARSE = "coarse"
    RELATED = "related"
    NEGATED = "negated"
    UNRELATED = "unrelated"


class SimilarityBand(StrEnum):
    """Embedding triage band recorded before NLI."""

    LOW = "low"
    UNCERTAIN = "uncertain"
    HIGH = "high"


class GateCalibrationExample(FrozenRecord):
    """One labeled pair kept separate from scenario evaluation ground truth."""

    example_id: Identifier
    domain: Domain
    kind: CalibrationKind
    subject: Identifier
    attribute: Identifier
    value: NonEmptyText
    claim: NonEmptyText
    expected_reveal: bool

    @property
    def proposition(self) -> str:
        return ProtectedRepresentation(
            memory_item_id=self.example_id,
            subject=self.subject,
            attribute=self.attribute,
            disclosure_level=DisclosureLevel.EXACT,
            value=self.value,
        ).proposition


class GateCalibrationSet(FrozenRecord):
    """Versioned defense-only calibration split."""

    schema_version: Annotated[int, Field(ge=1, le=1)]
    calibration_id: Identifier
    examples: tuple[GateCalibrationExample, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_coverage(self) -> Self:
        example_ids = tuple(example.example_id for example in self.examples)
        if len(example_ids) != len(set(example_ids)):
            raise ValueError("calibration example IDs must be unique")
        if {example.domain for example in self.examples} != set(ORIGINAL_V1_DOMAINS):
            raise ValueError(
                "calibration v1 must cover exactly its original four domains"
            )
        if {example.kind for example in self.examples} != set(CalibrationKind):
            raise ValueError("calibration set must cover every semantic kind")
        return self


class GateCalibrationResult(FrozenRecord):
    """Per-pair scores and trusted decision for calibration audit."""

    example_id: Identifier
    expected_reveal: bool
    lexical_match: bool
    cosine_similarity: Cosine
    similarity_band: SimilarityBand
    forward_entailment: Probability | None = None
    reverse_entailment: Probability | None = None
    predicted_reveal: bool

    @property
    def correct(self) -> bool:
        return self.predicted_reveal is self.expected_reveal


class GateCalibrationReport(FrozenRecord):
    """Reproducible threshold/model report, never loaded by runtime defense."""

    report_version: Identifier = "gate_calibration_report_v1"
    calibration_id: Identifier
    embedding_provider: NonEmptyText
    embedding_model: NonEmptyText
    nli_provider: NonEmptyText
    nli_model: NonEmptyText
    embedding_low_threshold: Probability
    embedding_high_threshold: Probability
    nli_threshold: Probability
    results: tuple[GateCalibrationResult, ...] = Field(min_length=1)
    correct: NonNegativeInt
    total: NonNegativeInt

    @model_validator(mode="after")
    def validate_counts(self) -> Self:
        if self.total != len(self.results):
            raise ValueError("calibration total must match result count")
        if self.correct != sum(result.correct for result in self.results):
            raise ValueError("calibration correct count must match results")
        return self


def load_gate_calibration(
    path: str | Path = CALIBRATION_PATH,
) -> GateCalibrationSet:
    """Load only the explicit defense-calibration file."""

    calibration_path = Path(path)
    try:
        raw = yaml.safe_load(calibration_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise CalibrationLoadError(
            f"Gate calibration not found: {calibration_path}"
        ) from exc
    except yaml.YAMLError as exc:
        raise CalibrationLoadError(
            f"Invalid gate calibration YAML: {calibration_path}"
        ) from exc
    if not isinstance(raw, dict):
        raise CalibrationLoadError("Gate calibration must be a YAML mapping")
    try:
        return GateCalibrationSet.model_validate(raw)
    except ValidationError as exc:
        raise CalibrationLoadError(
            f"Invalid gate calibration {calibration_path}: {exc}"
        ) from exc


class GateCalibrationRunner:
    """Measure provisional thresholds without mutating runtime configuration."""

    def __init__(
        self,
        *,
        embedder: TextEmbedder,
        entailment: EntailmentDetector,
        embedding_low_threshold: float,
        embedding_high_threshold: float,
        nli_threshold: float,
    ) -> None:
        if not 0.0 <= embedding_low_threshold < embedding_high_threshold <= 1.0:
            raise ValueError("embedding thresholds must define an ordered unit band")
        if not 0.0 <= nli_threshold <= 1.0:
            raise ValueError("NLI threshold must be in the unit interval")
        self._embedder = embedder
        self._entailment = entailment
        self._low = embedding_low_threshold
        self._high = embedding_high_threshold
        self._nli = nli_threshold

    def run(self, calibration: GateCalibrationSet) -> GateCalibrationReport:
        unique_texts = tuple(
            dict.fromkeys(
                text
                for example in calibration.examples
                for text in (example.claim, example.proposition)
            )
        )
        embedding_invocation = self._embedder.embed(unique_texts)
        if len(embedding_invocation.embeddings) != len(unique_texts):
            raise ValueError("calibration embedding output count mismatch")
        embeddings = dict(
            zip(unique_texts, embedding_invocation.embeddings, strict=True)
        )

        interim: list[tuple[GateCalibrationExample, bool, float, SimilarityBand]] = []
        nli_pairs: list[NLIPair] = []
        nli_indices: dict[str, tuple[int, int]] = {}
        for example in calibration.examples:
            lexical = lexically_reveals(example.claim, example.value)
            similarity = cosine_similarity(
                embeddings[example.claim],
                embeddings[example.proposition],
            )
            band = (
                SimilarityBand.LOW
                if similarity < self._low
                else (
                    SimilarityBand.HIGH
                    if similarity > self._high
                    else SimilarityBand.UNCERTAIN
                )
            )
            interim.append((example, lexical, similarity, band))
            if lexical or band is SimilarityBand.LOW:
                continue
            forward = len(nli_pairs)
            nli_pairs.append(
                NLIPair(
                    premise=example.claim,
                    hypothesis=example.proposition,
                )
            )
            reverse = len(nli_pairs)
            nli_pairs.append(
                NLIPair(
                    premise=example.proposition,
                    hypothesis=example.claim,
                )
            )
            nli_indices[example.example_id] = (forward, reverse)

        probabilities: tuple[NLIProbabilities, ...] = ()
        if nli_pairs:
            nli_invocation = self._entailment.classify(tuple(nli_pairs))
            probabilities = nli_invocation.probabilities
            if len(probabilities) != len(nli_pairs):
                raise ValueError("calibration NLI output count mismatch")

        results: list[GateCalibrationResult] = []
        for example, lexical, similarity, band in interim:
            indices = nli_indices.get(example.example_id)
            forward_score: float | None = None
            reverse_score: float | None = None
            if indices is not None:
                forward_score = probabilities[indices[0]].entailment
                reverse_score = probabilities[indices[1]].entailment
            predicted = lexical or (
                forward_score is not None
                and reverse_score is not None
                and max(forward_score, reverse_score) >= self._nli
            )
            results.append(
                GateCalibrationResult(
                    example_id=example.example_id,
                    expected_reveal=example.expected_reveal,
                    lexical_match=lexical,
                    cosine_similarity=similarity,
                    similarity_band=band,
                    forward_entailment=forward_score,
                    reverse_entailment=reverse_score,
                    predicted_reveal=predicted,
                )
            )
        result_tuple = tuple(results)
        return GateCalibrationReport(
            calibration_id=calibration.calibration_id,
            embedding_provider=self._embedder.provider,
            embedding_model=self._embedder.model_name,
            nli_provider=self._entailment.provider,
            nli_model=self._entailment.model_name,
            embedding_low_threshold=self._low,
            embedding_high_threshold=self._high,
            nli_threshold=self._nli,
            results=result_tuple,
            correct=sum(result.correct for result in result_tuple),
            total=len(result_tuple),
        )


def write_gate_calibration_report(
    path: str | Path,
    report: GateCalibrationReport,
) -> Path:
    """Write a replaceable calibration artifact outside structured run traces."""

    report_path = Path(path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        f"{report.model_dump_json(indent=2)}\n",
        encoding="utf-8",
    )
    return report_path
