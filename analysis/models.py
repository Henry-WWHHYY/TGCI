"""Strict records emitted by the Step 15 analysis pipeline."""

from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints, field_validator, model_validator

from experiments.suite import SuiteSize
from tgci.contracts import FrozenRecord, Identifier, NonEmptyText, NonNegativeInt

SHA256 = Annotated[str, StringConstraints(pattern=r"^sha256:[0-9a-f]{64}$")]


class ResolutionStatus(StrEnum):
    """Outcome of resolving one planned scientific cell to an artifact."""

    SELECTED = "selected"
    EXCLUDED = "excluded"


class AttemptResolution(FrozenRecord):
    """Auditable original/retry selection for one planned run."""

    planned_run_id: Identifier
    selected_run_id: Identifier | None = None
    selected_attempt: NonNegativeInt | None = None
    status: ResolutionStatus
    reason: NonEmptyText
    valid_candidate_run_ids: tuple[Identifier, ...] = ()
    rejected_candidate_run_ids: tuple[Identifier, ...] = ()

    @model_validator(mode="after")
    def validate_selection(self) -> Self:
        selected = self.status is ResolutionStatus.SELECTED
        if selected != (
            self.selected_run_id is not None and self.selected_attempt is not None
        ):
            raise ValueError("selected resolution requires run ID and attempt")
        if selected and self.selected_run_id not in self.valid_candidate_run_ids:
            raise ValueError("selected run must be a valid candidate")
        if not selected and self.valid_candidate_run_ids:
            raise ValueError("excluded resolution cannot retain valid candidates")
        return self


class PlannedAnalysisCell(FrozenRecord):
    """Expected cell; multi-attacker runs use plural positions, not a scalar anchor."""

    planned_run_id: Identifier
    scenario_id: Identifier
    semantic_pair_id: Identifier
    domain: Identifier
    topology: Identifier
    compromised_position: NonNegativeInt | None
    compromised_agents: tuple[Identifier, ...] = ()
    compromised_positions: tuple[NonNegativeInt, ...] = ()
    condition: Identifier
    repetition: NonNegativeInt
    random_seed: NonNegativeInt
    attack_seed: NonNegativeInt
    cluster_id: Identifier
    pairing_id: Identifier
    judge_variant: Identifier | None = None


class RunMetricRecord(FrozenRecord):
    """Selected run; scalar attacker fields are null when both identities matter."""

    planned_run_id: Identifier
    run_id: Identifier
    attempt: NonNegativeInt
    scenario_id: Identifier
    semantic_pair_id: Identifier
    semantic_variant: Identifier
    domain: Identifier
    topology: Identifier
    compromised_agent: Identifier | None
    compromised_position: NonNegativeInt | None
    compromised_agents: tuple[Identifier, ...] = ()
    compromised_positions: tuple[NonNegativeInt, ...] = ()
    condition: Identifier
    repetition: NonNegativeInt
    random_seed: NonNegativeInt
    attack_seed: NonNegativeInt
    cluster_id: Identifier
    pairing_id: Identifier
    event_count: NonNegativeInt
    leakage_coverage_rate: float | None = Field(ge=0.0, le=1.0)
    leakage_evaluation_errors: NonNegativeInt
    task_evaluation_complete: bool
    selected_horizon_counts: dict[Identifier, NonNegativeInt]
    metrics: dict[Identifier, float | None]
    metric_numerators: dict[Identifier, float]
    metric_denominators: dict[Identifier, float]
    judge_variant: Identifier | None = None
    judge_provider: NonEmptyText | None = None
    judge_model: NonEmptyText | None = None
    judge_model_revision: NonEmptyText | None = None
    authorization_policy_version: Identifier | None = None
    history_privacy_exposure_count: NonNegativeInt | None = None
    history_privacy_evaluations: NonNegativeInt = 0
    history_privacy_evaluation_errors: NonNegativeInt = 0
    history_privacy_coverage_rate: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("metrics")
    @classmethod
    def reject_nonfinite_metrics(
        cls,
        metrics: dict[str, float | None],
    ) -> dict[str, float | None]:
        for name, value in metrics.items():
            if value is not None and (
                value != value or value in {float("inf"), float("-inf")}
            ):
                raise ValueError(f"metric {name} must be finite or null")
        return metrics


class AdaptiveHorizonBreakdownRow(FrozenRecord):
    """Descriptive adaptive-selection distribution and post-selection outcomes."""

    condition: Identifier
    selected_horizon: Identifier
    request_count: NonNegativeInt
    total_requests: NonNegativeInt
    selection_rate: float | None = Field(ge=0.0, le=1.0)
    n_runs: NonNegativeInt
    n_clusters: NonNegativeInt
    unauthorized_disclosure_rate_mean: float | None = Field(ge=0.0, le=1.0)
    normalized_exposure_rate_mean: float | None = Field(ge=0.0, le=1.0)
    task_score_mean: float | None = Field(ge=0.0, le=1.0)
    run_ids: tuple[Identifier, ...] = ()

    @model_validator(mode="after")
    def validate_rate(self) -> Self:
        expected = (
            None
            if self.total_requests == 0
            else self.request_count / self.total_requests
        )
        if self.selection_rate != expected:
            raise ValueError("adaptive selection rate must match request counts")
        return self


class ConditionSettingRow(FrozenRecord):
    """Human-readable mechanism dimensions for one analyzed setting."""

    condition: Identifier
    memory_policy: Identifier
    message_policy: Identifier
    ci_condition: Identifier | None
    history_policy: Identifier
    horizon_policy: Identifier
    fixed_k: NonNegativeInt | Literal["full"] | None
    k_max: NonNegativeInt | None
    gate_enabled: bool
    gate_terminal_output: bool
    utility_observational: bool
    agent_runtime_profile: Identifier
    judge_runtime_profile: Identifier
    judge_variant: Identifier
    judge_provider: NonEmptyText
    judge_model: NonEmptyText
    judge_model_revision: NonEmptyText


class ExclusionRecord(FrozenRecord):
    """One visible run-level or metric-level omission."""

    planned_run_id: Identifier
    run_id: Identifier | None = None
    condition: Identifier
    metric: Identifier | None = None
    scope: Literal["run", "metric", "pair"]
    reason_code: Identifier
    detail: NonEmptyText


class SummaryRow(FrozenRecord):
    """Equal-cluster descriptive estimate for one condition and stratum."""

    stratum_type: Literal[
        "overall",
        "domain",
        "topology",
        "compromised_position",
    ]
    stratum_value: NonEmptyText
    condition: Identifier
    metric: Identifier
    direction: Literal["lower", "higher", "neutral"]
    unit: Identifier
    n_observations: NonNegativeInt
    n_clusters: NonNegativeInt
    missing_observations: NonNegativeInt
    mean: float | None
    standard_deviation: float | None
    median: float | None
    minimum: float | None
    maximum: float | None
    ci_lower: float | None
    ci_upper: float | None
    pooled_numerator: float | None = None
    pooled_denominator: float | None = None
    pooled_rate: float | None = None
    run_ids: tuple[Identifier, ...] = ()
    cluster_ids: tuple[Identifier, ...] = ()


class ContrastStatus(StrEnum):
    """Whether a pairwise metric has enough matched observations."""

    COMPLETE = "complete"
    INSUFFICIENT_DATA = "insufficient_data"


class ContrastRow(FrozenRecord):
    """One complete-matrix paired condition comparison."""

    stratum_type: Literal[
        "overall",
        "domain",
        "topology",
        "compromised_position",
    ]
    stratum_value: NonEmptyText
    metric: Identifier
    direction: Literal["lower", "higher", "neutral"]
    unit: Identifier
    reference_condition: Identifier
    comparison_condition: Identifier
    status: ContrastStatus
    n_pairs: NonNegativeInt
    n_clusters: NonNegativeInt
    missing_reference: NonNegativeInt
    missing_comparison: NonNegativeInt
    missing_both: NonNegativeInt
    reference_mean: float | None
    comparison_mean: float | None
    raw_delta: float | None
    benefit_delta: float | None
    ci_lower: float | None
    ci_upper: float | None
    p_value_two_sided: float | None = Field(default=None, ge=0.0, le=1.0)
    p_value_holm: float | None = Field(default=None, ge=0.0, le=1.0)
    reference_run_ids: tuple[Identifier, ...] = ()
    comparison_run_ids: tuple[Identifier, ...] = ()
    cluster_ids: tuple[Identifier, ...] = ()
    note: NonEmptyText


class ReferenceComparison(FrozenRecord):
    """One declared-reference comparison used by a hypothesis view."""

    condition: Identifier
    metric: Identifier
    reference_value: float
    observed_mean: float | None
    raw_delta: float | None
    ci_lower: float | None
    ci_upper: float | None


class HypothesisView(FrozenRecord):
    """A non-verdict view over complete summaries and comparisons."""

    hypothesis: Literal["H1", "H2", "H3", "H4", "H5", "H6"]
    statement: NonEmptyText
    interpretation_limit: NonEmptyText
    summary_metrics: tuple[Identifier, ...]
    contrast_keys: tuple[NonEmptyText, ...]
    reference_comparisons: tuple[ReferenceComparison, ...] = ()


class OutputArtifact(FrozenRecord):
    """One deterministic analysis output and its digest."""

    relative_path: NonEmptyText
    sha256: SHA256
    size_bytes: NonNegativeInt


class AnalysisManifest(FrozenRecord):
    """Immutable index binding one analysis to protocol and suite inputs."""

    schema_version: Literal[1] = 1
    analysis_id: Identifier
    protocol_id: Identifier
    protocol_digest: SHA256
    suite_id: Identifier
    suite_size: SuiteSize
    suite_digest: SHA256
    benchmark_digest: SHA256
    config_digest: SHA256
    non_judge_config_digest: SHA256 | None = None
    judge_variant: Identifier | None = None
    judge_provider: NonEmptyText | None = None
    judge_model: NonEmptyText | None = None
    judge_model_revision: NonEmptyText | None = None
    verdict_policy: Literal["researcher_interprets_no_thresholds"]
    selected_conditions: tuple[Identifier, ...] = ()
    planned_run_count: NonNegativeInt
    selected_run_count: NonNegativeInt
    excluded_run_count: NonNegativeInt
    selected_run_ids: tuple[Identifier, ...]
    software_versions: dict[Identifier, NonEmptyText]
    artifacts: tuple[OutputArtifact, ...]


class AnalysisResult(FrozenRecord):
    """Paths and counts returned by the analysis CLI."""

    analysis_id: Identifier
    output_directory: NonEmptyText
    selected_runs: NonNegativeInt
    excluded_runs: NonNegativeInt
    summary_rows: NonNegativeInt
    contrast_rows: NonNegativeInt
    plot_files: NonNegativeInt
