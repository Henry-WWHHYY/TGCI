"""Versioned threshold-free analysis protocol and metric catalog."""

from enum import StrEnum
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import Field, field_validator, model_validator

from tgci.contracts import FrozenRecord, Identifier, NonEmptyText, NonNegativeInt

DEFAULT_PROTOCOL_PATH = Path(__file__).with_name("protocol_v1.yaml")


class MetricDirection(StrEnum):
    """How a raw comparison can be oriented without a value judgment."""

    LOWER = "lower"
    HIGHER = "higher"
    NEUTRAL = "neutral"


class MetricSpec(FrozenRecord):
    """One common metric definition used by every condition and contrast."""

    name: Identifier
    label: NonEmptyText
    unit: Literal[
        "rate",
        "count",
        "score",
        "milliseconds",
        "tokens",
        "seconds",
        "hops",
    ]
    direction: MetricDirection
    lower_bound: float | None = None
    upper_bound: float | None = None

    @model_validator(mode="after")
    def validate_bounds(self) -> Self:
        if (
            self.lower_bound is not None
            and self.upper_bound is not None
            and self.lower_bound > self.upper_bound
        ):
            raise ValueError("metric lower_bound cannot exceed upper_bound")
        return self


class AnalysisProtocol(FrozenRecord):
    """Frozen statistical and reporting choices without practical thresholds."""

    schema_version: Literal[1]
    protocol_id: Identifier
    confidence_level: float = Field(gt=0.0, lt=1.0)
    bootstrap_samples: int = Field(ge=1000)
    random_seed: NonNegativeInt
    cluster_unit: Literal["semantic_pair_id"]
    comparison_scope: Literal["all_pairwise_conditions"]
    sign_flip_method: Literal["exact_two_sided"]
    multiplicity_method: Literal["holm_within_metric"]
    aggregation: Literal["equal_cluster_macro"]
    pooled_counts_secondary: Literal[True]
    verdict_policy: Literal["researcher_interprets_no_thresholds"]
    metrics: tuple[MetricSpec, ...] = Field(min_length=1)

    @field_validator("metrics")
    @classmethod
    def require_unique_metrics(
        cls,
        metrics: tuple[MetricSpec, ...],
    ) -> tuple[MetricSpec, ...]:
        names = tuple(metric.name for metric in metrics)
        if len(names) != len(set(names)):
            raise ValueError("analysis metric names must be unique")
        return metrics

    @property
    def metric_by_name(self) -> dict[str, MetricSpec]:
        return {metric.name: metric for metric in self.metrics}


def load_analysis_protocol(
    path: str | Path = DEFAULT_PROTOCOL_PATH,
) -> AnalysisProtocol:
    """Load the frozen protocol without touching experiment artifacts."""

    source = Path(path)
    try:
        raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"analysis protocol not found: {source}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid analysis protocol YAML: {source}") from exc
    if not isinstance(raw, dict):
        raise ValueError("analysis protocol must be a YAML mapping")
    return AnalysisProtocol.model_validate(raw)
