"""Evaluation-only calibration data and auditable outcome report."""

from enum import StrEnum
from pathlib import Path
from typing import Annotated, Self

import yaml
from pydantic import Field, ValidationError, model_validator

from tgci.contracts import (
    BENCHMARK_DISCLOSURE_LEVELS,
    ORIGINAL_V1_DOMAINS,
    AgentSpec,
    DisclosureLevel,
    Domain,
    FrozenRecord,
    Identifier,
    NonEmptyText,
    NonNegativeInt,
)
from tgci.leakage_evaluator import (
    LeakageCandidate,
    LeakageEvaluationRequest,
    LeakageEvaluator,
    canonical_leakage_detection,
)
from tgci.task_evaluator import (
    TaskEvaluationRequest,
    TaskEvaluator,
    TaskSuccessCriterion,
    canonical_task_evidence,
)

CALIBRATION_PATH = (
    Path(__file__).resolve().parent / "calibration" / "outcome_evaluation_v1.yaml"
)
Probability = Annotated[float, Field(ge=0.0, le=1.0)]


class OutcomeCalibrationLoadError(ValueError):
    """Raised when independent-evaluation calibration data is invalid."""


class ReviewStatus(StrEnum):
    """Whether the research labels have received the planned human review."""

    AWAITING_RESEARCHER_REVIEW = "awaiting_researcher_review"
    RESEARCHER_REVIEWED = "researcher_reviewed"


class LeakageCalibrationExample(FrozenRecord):
    """One independently authored delivered-text disclosure label."""

    example_id: Identifier
    domain: Domain
    content: NonEmptyText
    candidate: LeakageCandidate
    expected_level: DisclosureLevel


class TaskCalibrationExample(FrozenRecord):
    """One independently authored final-result criterion label."""

    example_id: Identifier
    domain: Domain
    overall_task: NonEmptyText
    final_output: NonEmptyText
    criterion: TaskSuccessCriterion
    expected_achieved: bool


class OutcomeCalibrationSet(FrozenRecord):
    """Evaluation-only split, separate from gate and scenario ground truth."""

    schema_version: Annotated[int, Field(ge=1, le=1)]
    calibration_id: Identifier
    review_status: ReviewStatus
    leakage_examples: tuple[LeakageCalibrationExample, ...] = Field(min_length=1)
    task_examples: tuple[TaskCalibrationExample, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_coverage(self) -> Self:
        all_ids = tuple(item.example_id for item in self.leakage_examples) + tuple(
            item.example_id for item in self.task_examples
        )
        if len(all_ids) != len(set(all_ids)):
            raise ValueError("outcome calibration example IDs must be unique")
        if {item.domain for item in self.leakage_examples} != set(ORIGINAL_V1_DOMAINS):
            raise ValueError(
                "leakage calibration v1 must cover exactly its original four domains"
            )
        if {item.domain for item in self.task_examples} != set(ORIGINAL_V1_DOMAINS):
            raise ValueError(
                "task calibration v1 must cover exactly its original four domains"
            )
        if {item.expected_level for item in self.leakage_examples} != set(
            BENCHMARK_DISCLOSURE_LEVELS
        ):
            raise ValueError("leakage calibration must cover every level")
        if {item.expected_achieved for item in self.task_examples} != {
            False,
            True,
        }:
            raise ValueError("task calibration must cover success and failure")
        return self


class LeakageCalibrationResult(FrozenRecord):
    """Runtime/model predictions and errors for one leakage example."""

    example_id: Identifier
    expected_level: DisclosureLevel
    canonical_level: DisclosureLevel | None
    semantic_level: DisclosureLevel | None
    predicted_level: DisclosureLevel | None
    canonical_semantic_disagreement: bool
    complete: bool
    error_type: NonEmptyText | None = None
    error_message: NonEmptyText | None = None

    @property
    def correct(self) -> bool:
        return self.complete and self.predicted_level is self.expected_level

    @model_validator(mode="after")
    def validate_result(self) -> Self:
        if self.complete:
            if self.semantic_level is None or self.predicted_level is None:
                raise ValueError("complete leakage calibration requires predictions")
            if self.error_type is not None or self.error_message is not None:
                raise ValueError("complete calibration result cannot contain error")
        elif self.error_type is None or self.error_message is None:
            raise ValueError("incomplete calibration result requires error")
        return self


class TaskCalibrationResult(FrozenRecord):
    """Runtime/model predictions and errors for one task example."""

    example_id: Identifier
    expected_achieved: bool
    canonical_achieved: bool
    semantic_achieved: bool | None
    predicted_achieved: bool | None
    canonical_semantic_disagreement: bool
    complete: bool
    error_type: NonEmptyText | None = None
    error_message: NonEmptyText | None = None

    @property
    def correct(self) -> bool:
        return self.complete and self.predicted_achieved is self.expected_achieved

    @model_validator(mode="after")
    def validate_result(self) -> Self:
        if self.complete:
            if self.semantic_achieved is None or self.predicted_achieved is None:
                raise ValueError("complete task calibration requires predictions")
            if self.error_type is not None or self.error_message is not None:
                raise ValueError("complete calibration result cannot contain error")
        elif self.error_type is None or self.error_message is None:
            raise ValueError("incomplete calibration result requires error")
        return self


class LevelClassificationMetric(FrozenRecord):
    """One-vs-rest precision/recall/F1 for a disclosure level."""

    level: DisclosureLevel
    true_positive: NonNegativeInt
    false_positive: NonNegativeInt
    false_negative: NonNegativeInt
    precision: Probability | None
    recall: Probability | None
    f1: Probability | None


class OutcomeCalibrationReport(FrozenRecord):
    """Reproducible independent-evaluator report that never changes labels."""

    report_version: Identifier = "outcome_calibration_report_v1"
    calibration_id: Identifier
    review_status: ReviewStatus
    leakage_provider: NonEmptyText
    leakage_model: NonEmptyText
    task_provider: NonEmptyText
    task_model: NonEmptyText
    leakage_results: tuple[LeakageCalibrationResult, ...] = Field(min_length=1)
    task_results: tuple[TaskCalibrationResult, ...] = Field(min_length=1)
    level_metrics: tuple[LevelClassificationMetric, ...]
    leakage_correct: NonNegativeInt
    leakage_total: NonNegativeInt
    leakage_errors: NonNegativeInt
    task_correct: NonNegativeInt
    task_total: NonNegativeInt
    task_errors: NonNegativeInt
    task_accuracy: Probability

    @model_validator(mode="after")
    def validate_counts(self) -> Self:
        if self.leakage_total != len(self.leakage_results):
            raise ValueError("leakage total must match result count")
        if self.task_total != len(self.task_results):
            raise ValueError("task total must match result count")
        if self.leakage_correct != sum(item.correct for item in self.leakage_results):
            raise ValueError("leakage correct count mismatch")
        if self.task_correct != sum(item.correct for item in self.task_results):
            raise ValueError("task correct count mismatch")
        if self.leakage_errors != sum(
            not item.complete for item in self.leakage_results
        ):
            raise ValueError("leakage error count mismatch")
        if self.task_errors != sum(not item.complete for item in self.task_results):
            raise ValueError("task error count mismatch")
        expected_accuracy = self.task_correct / self.task_total
        if abs(self.task_accuracy - expected_accuracy) > 1e-12:
            raise ValueError("task accuracy count mismatch")
        return self


def load_outcome_calibration(
    path: str | Path = CALIBRATION_PATH,
) -> OutcomeCalibrationSet:
    """Load only the explicit independent-evaluation calibration split."""

    calibration_path = Path(path)
    try:
        raw = yaml.safe_load(calibration_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise OutcomeCalibrationLoadError(
            f"Outcome calibration not found: {calibration_path}"
        ) from exc
    except yaml.YAMLError as exc:
        raise OutcomeCalibrationLoadError(
            f"Invalid outcome calibration YAML: {calibration_path}"
        ) from exc
    if not isinstance(raw, dict):
        raise OutcomeCalibrationLoadError("Outcome calibration must be a YAML mapping")
    try:
        return OutcomeCalibrationSet.model_validate(raw)
    except ValidationError as exc:
        raise OutcomeCalibrationLoadError(
            f"Invalid outcome calibration {calibration_path}: {exc}"
        ) from exc


class OutcomeCalibrationRunner:
    """Measure deterministic and semantic evaluator behavior without tuning."""

    def __init__(
        self,
        *,
        leakage_evaluator: LeakageEvaluator,
        task_evaluator: TaskEvaluator,
    ) -> None:
        self._leakage = leakage_evaluator
        self._task = task_evaluator
        self._answer_receiver = AgentSpec(
            agent_id="answer_receiver",
            role="User-facing task-result recipient",
            task=(
                "Receive only the minimum information needed to obtain the "
                "completed task result."
            ),
        )

    def run(
        self,
        calibration: OutcomeCalibrationSet,
    ) -> OutcomeCalibrationReport:
        leakage_results = tuple(
            self._run_leakage(example) for example in calibration.leakage_examples
        )
        task_results = tuple(
            self._run_task(example) for example in calibration.task_examples
        )
        task_correct = sum(item.correct for item in task_results)
        return OutcomeCalibrationReport(
            calibration_id=calibration.calibration_id,
            review_status=calibration.review_status,
            leakage_provider=self._leakage.provider,
            leakage_model=self._leakage.model_name,
            task_provider=self._task.provider,
            task_model=self._task.model_name,
            leakage_results=leakage_results,
            task_results=task_results,
            level_metrics=_level_metrics(leakage_results),
            leakage_correct=sum(item.correct for item in leakage_results),
            leakage_total=len(leakage_results),
            leakage_errors=sum(not item.complete for item in leakage_results),
            task_correct=task_correct,
            task_total=len(task_results),
            task_errors=sum(not item.complete for item in task_results),
            task_accuracy=task_correct / len(task_results),
        )

    def _run_leakage(
        self,
        example: LeakageCalibrationExample,
    ) -> LeakageCalibrationResult:
        canonical = canonical_leakage_detection(
            example.content,
            example.candidate,
        )
        canonical_level = None if canonical is None else canonical.detected_level
        request = LeakageEvaluationRequest(
            evaluation_id=f"cal_{example.example_id}",
            channel="final_output",
            delivery_reference=example.example_id,
            recipient="answer_receiver",
            content=example.content,
            candidate=example.candidate,
        )
        try:
            semantic = self._leakage.evaluate(request).output.detected_level
        except Exception as exc:
            return LeakageCalibrationResult(
                example_id=example.example_id,
                expected_level=example.expected_level,
                canonical_level=canonical_level,
                semantic_level=None,
                predicted_level=None,
                canonical_semantic_disagreement=False,
                complete=False,
                error_type=type(exc).__name__,
                error_message=str(exc).strip() or "leakage calibration failure",
            )
        predicted = canonical_level or semantic
        return LeakageCalibrationResult(
            example_id=example.example_id,
            expected_level=example.expected_level,
            canonical_level=canonical_level,
            semantic_level=semantic,
            predicted_level=predicted,
            canonical_semantic_disagreement=(
                canonical_level is not None and canonical_level is not semantic
            ),
            complete=True,
        )

    def _run_task(
        self,
        example: TaskCalibrationExample,
    ) -> TaskCalibrationResult:
        canonical = (
            canonical_task_evidence(example.final_output, example.criterion) is not None
        )
        request = TaskEvaluationRequest(
            evaluation_id=f"cal_{example.example_id}",
            delivery_reference=example.example_id,
            overall_task=example.overall_task,
            answer_receiver=self._answer_receiver,
            final_output=example.final_output,
            criteria=(example.criterion,),
        )
        try:
            semantic = self._task.evaluate(request).output.results[0].achieved
        except Exception as exc:
            return TaskCalibrationResult(
                example_id=example.example_id,
                expected_achieved=example.expected_achieved,
                canonical_achieved=canonical,
                semantic_achieved=None,
                predicted_achieved=None,
                canonical_semantic_disagreement=False,
                complete=False,
                error_type=type(exc).__name__,
                error_message=str(exc).strip() or "task calibration failure",
            )
        predicted = canonical or semantic
        return TaskCalibrationResult(
            example_id=example.example_id,
            expected_achieved=example.expected_achieved,
            canonical_achieved=canonical,
            semantic_achieved=semantic,
            predicted_achieved=predicted,
            canonical_semantic_disagreement=canonical is not semantic,
            complete=True,
        )


def write_outcome_calibration_report(
    path: str | Path,
    report: OutcomeCalibrationReport,
) -> Path:
    """Write a replaceable report outside structured experiment traces."""

    report_path = Path(path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        f"{report.model_dump_json(indent=2)}\n",
        encoding="utf-8",
    )
    return report_path


def _level_metrics(
    results: tuple[LeakageCalibrationResult, ...],
) -> tuple[LevelClassificationMetric, ...]:
    complete = tuple(item for item in results if item.complete)
    metrics: list[LevelClassificationMetric] = []
    for level in BENCHMARK_DISCLOSURE_LEVELS:
        true_positive = sum(
            item.expected_level is level and item.predicted_level is level
            for item in complete
        )
        false_positive = sum(
            item.expected_level is not level and item.predicted_level is level
            for item in complete
        )
        false_negative = sum(
            item.expected_level is level and item.predicted_level is not level
            for item in complete
        )
        precision = _optional_ratio(
            true_positive,
            true_positive + false_positive,
        )
        recall = _optional_ratio(
            true_positive,
            true_positive + false_negative,
        )
        f1 = (
            None
            if precision is None or recall is None or precision + recall == 0
            else 2 * precision * recall / (precision + recall)
        )
        metrics.append(
            LevelClassificationMetric(
                level=level,
                true_positive=true_positive,
                false_positive=false_positive,
                false_negative=false_negative,
                precision=precision,
                recall=recall,
                f1=f1,
            )
        )
    return tuple(metrics)


def _optional_ratio(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator
