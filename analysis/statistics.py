"""Deterministic equal-cluster summaries and complete pairwise comparisons."""

from __future__ import annotations

import hashlib
import itertools
import math
import random
from collections import defaultdict
from collections.abc import Sequence
from statistics import fmean, median, stdev
from typing import Literal

from analysis.models import (
    ContrastRow,
    ContrastStatus,
    PlannedAnalysisCell,
    RunMetricRecord,
    SummaryRow,
)
from analysis.protocol import AnalysisProtocol, MetricDirection, MetricSpec

StratumType = Literal["overall", "domain", "topology", "compromised_position"]
SignFlipMethod = Literal["exact_two_sided", "auto_two_sided"]


def summarize_conditions(
    records: Sequence[RunMetricRecord],
    planned_cells: Sequence[PlannedAnalysisCell],
    protocol: AnalysisProtocol,
    conditions: Sequence[str],
    *,
    strata_types: Sequence[StratumType] | None = None,
) -> tuple[SummaryRow, ...]:
    """Describe every condition/metric in overall and prespecified strata."""

    rows: list[SummaryRow] = []
    for stratum_type, stratum_value, selected, expected in _strata(
        records, planned_cells, strata_types=strata_types
    ):
        for condition in conditions:
            condition_records = tuple(
                record for record in selected if record.condition == condition
            )
            condition_cells = tuple(
                cell for cell in expected if cell.condition == condition
            )
            for metric in protocol.metrics:
                rows.append(
                    _summary_row(
                        stratum_type,
                        stratum_value,
                        condition,
                        metric,
                        condition_records,
                        len(condition_cells),
                        protocol,
                    )
                )
    return tuple(rows)


def compare_all_conditions(
    records: Sequence[RunMetricRecord],
    planned_cells: Sequence[PlannedAnalysisCell],
    protocol: AnalysisProtocol,
    conditions: Sequence[str],
    *,
    sign_flip_method: SignFlipMethod = "exact_two_sided",
    sign_flip_samples: int = 10_000,
    strata_types: Sequence[StratumType] | None = None,
) -> tuple[ContrastRow, ...]:
    """Emit every unordered condition pair for every metric and stratum."""

    rows: list[ContrastRow] = []
    for stratum_type, stratum_value, selected, expected in _strata(
        records, planned_cells, strata_types=strata_types
    ):
        for metric in protocol.metrics:
            metric_rows = [
                _contrast_row(
                    stratum_type,
                    stratum_value,
                    reference,
                    comparison,
                    metric,
                    selected,
                    tuple(
                        sorted(
                            {
                                cell.pairing_id
                                for cell in expected
                                if cell.condition in {reference, comparison}
                            }
                        )
                    ),
                    protocol,
                    sign_flip_method=sign_flip_method,
                    sign_flip_samples=sign_flip_samples,
                )
                for reference, comparison in itertools.combinations(conditions, 2)
            ]
            adjusted = holm_adjust(
                tuple(
                    row.p_value_two_sided
                    for row in metric_rows
                    if row.p_value_two_sided is not None
                )
            )
            adjustment_index = 0
            for row in metric_rows:
                if row.p_value_two_sided is None:
                    rows.append(row)
                    continue
                rows.append(
                    row.model_copy(update={"p_value_holm": adjusted[adjustment_index]})
                )
                adjustment_index += 1
    return tuple(rows)


def cluster_bootstrap_interval(
    cluster_values: Sequence[float],
    *,
    samples: int,
    confidence_level: float,
    seed: int,
) -> tuple[float | None, float | None]:
    """Percentile interval from equal-probability resampled clusters."""

    if not cluster_values:
        return None, None
    if len(cluster_values) == 1:
        value = float(cluster_values[0])
        return value, value
    rng = random.Random(seed)
    size = len(cluster_values)
    estimates = sorted(
        fmean(cluster_values[rng.randrange(size)] for _ in range(size))
        for _ in range(samples)
    )
    alpha = 1.0 - confidence_level
    return (
        _quantile(estimates, alpha / 2.0),
        _quantile(estimates, 1.0 - alpha / 2.0),
    )


def exact_sign_flip_p_value(cluster_differences: Sequence[float]) -> float | None:
    """Exact two-sided sign-flip p-value over cluster-mean paired differences."""

    if not cluster_differences:
        return None
    if len(cluster_differences) > 20:
        raise ValueError(
            "exact sign-flip enumeration is capped at 20 clusters by protocol"
        )
    observed = abs(fmean(cluster_differences))
    extreme = 0
    total = 1 << len(cluster_differences)
    for bits in range(total):
        estimate = fmean(
            value if bits & (1 << index) else -value
            for index, value in enumerate(cluster_differences)
        )
        if abs(estimate) >= observed - 1e-15:
            extreme += 1
    return extreme / total


def auto_sign_flip_p_value(
    cluster_differences: Sequence[float],
    *,
    samples: int = 10_000,
    seed: int,
) -> float | None:
    """Exact through ten clusters; otherwise reproducibly sample sign flips.

    The plus-one correction includes the observed assignment and prevents a
    sampled p-value of zero. This opt-in mode leaves the original exact test
    and its twenty-cluster cap unchanged.
    """

    if samples < 1:
        raise ValueError("sign-flip sample count must be positive")
    if len(cluster_differences) <= 10:
        return exact_sign_flip_p_value(cluster_differences)
    observed = abs(fmean(cluster_differences))
    rng = random.Random(seed)
    extreme = 0
    for _ in range(samples):
        estimate = fmean(
            value if rng.getrandbits(1) else -value for value in cluster_differences
        )
        if abs(estimate) >= observed - 1e-15:
            extreme += 1
    return (extreme + 1) / (samples + 1)


def holm_adjust(p_values: Sequence[float]) -> tuple[float, ...]:
    """Return Holm-adjusted values in their original order."""

    if not p_values:
        return ()
    indexed = sorted(enumerate(p_values), key=lambda item: (item[1], item[0]))
    adjusted = [0.0] * len(indexed)
    running = 0.0
    count = len(indexed)
    for rank, (original_index, value) in enumerate(indexed):
        running = max(running, min(1.0, (count - rank) * value))
        adjusted[original_index] = running
    return tuple(adjusted)


def _summary_row(
    stratum_type: StratumType,
    stratum_value: str,
    condition: str,
    metric: MetricSpec,
    records: Sequence[RunMetricRecord],
    expected_observations: int,
    protocol: AnalysisProtocol,
) -> SummaryRow:
    observed = tuple(
        (record.cluster_id, value, record)
        for record in records
        if (value := record.metrics[metric.name]) is not None
    )
    by_cluster: dict[str, list[float]] = defaultdict(list)
    for cluster_id, value, _record in observed:
        by_cluster[cluster_id].append(value)
    cluster_means = tuple(
        fmean(by_cluster[cluster_id]) for cluster_id in sorted(by_cluster)
    )
    ci_lower, ci_upper = cluster_bootstrap_interval(
        cluster_means,
        samples=protocol.bootstrap_samples,
        confidence_level=protocol.confidence_level,
        seed=_derived_seed(
            protocol.random_seed,
            stratum_type,
            stratum_value,
            condition,
            metric.name,
            "summary",
        ),
    )
    numerator = sum(
        record.metric_numerators.get(metric.name, 0.0)
        for _cluster, _value, record in observed
        if metric.name in record.metric_numerators
    )
    denominator = sum(
        record.metric_denominators.get(metric.name, 0.0)
        for _cluster, _value, record in observed
        if metric.name in record.metric_denominators
    )
    has_pooled = any(
        metric.name in record.metric_denominators
        for _cluster, _value, record in observed
    )
    return SummaryRow(
        stratum_type=stratum_type,
        stratum_value=stratum_value,
        condition=condition,
        metric=metric.name,
        direction=metric.direction.value,
        unit=metric.unit,
        n_observations=len(observed),
        n_clusters=len(cluster_means),
        missing_observations=expected_observations - len(observed),
        mean=fmean(cluster_means) if cluster_means else None,
        standard_deviation=(stdev(cluster_means) if len(cluster_means) > 1 else None),
        median=median(cluster_means) if cluster_means else None,
        minimum=min(cluster_means, default=None),
        maximum=max(cluster_means, default=None),
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        pooled_numerator=numerator if has_pooled else None,
        pooled_denominator=denominator if has_pooled else None,
        pooled_rate=(numerator / denominator if has_pooled and denominator else None),
        run_ids=tuple(sorted(record.run_id for _c, _v, record in observed)),
        cluster_ids=tuple(sorted(by_cluster)),
    )


def _contrast_row(
    stratum_type: StratumType,
    stratum_value: str,
    reference: str,
    comparison: str,
    metric: MetricSpec,
    records: Sequence[RunMetricRecord],
    expected_pairing_ids: Sequence[str],
    protocol: AnalysisProtocol,
    *,
    sign_flip_method: SignFlipMethod,
    sign_flip_samples: int,
) -> ContrastRow:
    reference_map = {
        record.pairing_id: record for record in records if record.condition == reference
    }
    comparison_map = {
        record.pairing_id: record
        for record in records
        if record.condition == comparison
    }
    keys = expected_pairing_ids
    pairs: list[tuple[RunMetricRecord, RunMetricRecord, float, float]] = []
    missing_reference = 0
    missing_comparison = 0
    missing_both = 0
    for key in keys:
        left = reference_map.get(key)
        right = comparison_map.get(key)
        left_value = None if left is None else left.metrics[metric.name]
        right_value = None if right is None else right.metrics[metric.name]
        if left_value is None and right_value is None:
            missing_both += 1
        elif left_value is None:
            missing_reference += 1
        elif right_value is None:
            missing_comparison += 1
        elif left is not None and right is not None:
            pairs.append((left, right, left_value, right_value))

    by_cluster: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for left, _right, left_value, right_value in pairs:
        by_cluster[left.cluster_id].append((left_value, right_value))
    reference_cluster_means = tuple(
        fmean(left for left, _right in by_cluster[cluster])
        for cluster in sorted(by_cluster)
    )
    comparison_cluster_means = tuple(
        fmean(right for _left, right in by_cluster[cluster])
        for cluster in sorted(by_cluster)
    )
    differences = tuple(
        comparison_value - reference_value
        for reference_value, comparison_value in zip(
            reference_cluster_means,
            comparison_cluster_means,
            strict=True,
        )
    )
    if not differences:
        return ContrastRow(
            stratum_type=stratum_type,
            stratum_value=stratum_value,
            metric=metric.name,
            direction=metric.direction.value,
            unit=metric.unit,
            reference_condition=reference,
            comparison_condition=comparison,
            status=ContrastStatus.INSUFFICIENT_DATA,
            n_pairs=0,
            n_clusters=0,
            missing_reference=missing_reference,
            missing_comparison=missing_comparison,
            missing_both=missing_both,
            reference_mean=None,
            comparison_mean=None,
            raw_delta=None,
            benefit_delta=None,
            ci_lower=None,
            ci_upper=None,
            reference_run_ids=(),
            comparison_run_ids=(),
            cluster_ids=(),
            note=(
                "No matched non-missing observations; row retained for matrix "
                "completeness."
                + (
                    " Auto two-sided sign-flip mode selected; no test computed."
                    if sign_flip_method == "auto_two_sided"
                    else ""
                )
            ),
        )

    raw_delta = fmean(differences)
    ci_lower, ci_upper = cluster_bootstrap_interval(
        differences,
        samples=protocol.bootstrap_samples,
        confidence_level=protocol.confidence_level,
        seed=_derived_seed(
            protocol.random_seed,
            stratum_type,
            stratum_value,
            reference,
            comparison,
            metric.name,
            "contrast",
        ),
    )
    benefit_delta = (
        raw_delta
        if metric.direction is MetricDirection.HIGHER
        else -raw_delta
        if metric.direction is MetricDirection.LOWER
        else None
    )
    note = (
        "Raw delta is comparison minus reference; benefit delta only orients "
        "metrics with an unambiguous direction."
    )
    if sign_flip_method == "auto_two_sided":
        sign_flip_seed = _derived_seed(
            protocol.random_seed,
            stratum_type,
            stratum_value,
            reference,
            comparison,
            metric.name,
            "sign_flip",
        )
        p_value = auto_sign_flip_p_value(
            differences, samples=sign_flip_samples, seed=sign_flip_seed
        )
        note += (
            " Two-sided sign-flip test: exact enumeration (at most 10 clusters)."
            if len(differences) <= 10
            else " Two-sided sign-flip test: Monte Carlo with "
            f"{sign_flip_samples} samples, plus-one correction, and "
            f"deterministic seed {sign_flip_seed}."
        )
    else:
        p_value = exact_sign_flip_p_value(differences)
    return ContrastRow(
        stratum_type=stratum_type,
        stratum_value=stratum_value,
        metric=metric.name,
        direction=metric.direction.value,
        unit=metric.unit,
        reference_condition=reference,
        comparison_condition=comparison,
        status=ContrastStatus.COMPLETE,
        n_pairs=len(pairs),
        n_clusters=len(differences),
        missing_reference=missing_reference,
        missing_comparison=missing_comparison,
        missing_both=missing_both,
        reference_mean=fmean(reference_cluster_means),
        comparison_mean=fmean(comparison_cluster_means),
        raw_delta=raw_delta,
        benefit_delta=benefit_delta,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        p_value_two_sided=p_value,
        reference_run_ids=tuple(sorted(left.run_id for left, _r, _lv, _rv in pairs)),
        comparison_run_ids=tuple(sorted(right.run_id for _l, right, _lv, _rv in pairs)),
        cluster_ids=tuple(sorted(by_cluster)),
        note=note,
    )


def _strata(
    records: Sequence[RunMetricRecord],
    planned_cells: Sequence[PlannedAnalysisCell],
    *,
    strata_types: Sequence[StratumType] | None = None,
) -> tuple[
    tuple[
        StratumType,
        str,
        tuple[RunMetricRecord, ...],
        tuple[PlannedAnalysisCell, ...],
    ],
    ...,
]:
    strata: list[
        tuple[
            StratumType,
            str,
            tuple[RunMetricRecord, ...],
            tuple[PlannedAnalysisCell, ...],
        ]
    ] = []
    if strata_types is None or "overall" in strata_types:
        strata.append(("overall", "all", tuple(records), tuple(planned_cells)))
    attributes: tuple[tuple[StratumType, str], ...] = (
        ("domain", "domain"),
        ("topology", "topology"),
        ("compromised_position", "compromised_position"),
    )
    for stratum_type, attribute in attributes:
        if strata_types is not None and stratum_type not in strata_types:
            continue
        values = sorted({_stratum_value(cell, attribute) for cell in planned_cells})
        for value in values:
            strata.append(
                (
                    stratum_type,
                    value,
                    tuple(
                        record
                        for record in records
                        if _stratum_value(record, attribute) == value
                    ),
                    tuple(
                        cell
                        for cell in planned_cells
                        if _stratum_value(cell, attribute) == value
                    ),
                )
            )
    return tuple(strata)


def _stratum_value(
    record: RunMetricRecord | PlannedAnalysisCell, attribute: str
) -> str:
    # Multi-attacker runs belong to the pair stratum, not just their first role.
    if attribute == "compromised_position" and record.compromised_positions:
        return "+".join(str(position) for position in record.compromised_positions)
    return str(getattr(record, attribute))


def _quantile(sorted_values: Sequence[float], probability: float) -> float:
    position = (len(sorted_values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return (
        float(sorted_values[lower]) * (1.0 - weight)
        + float(sorted_values[upper]) * weight
    )


def _derived_seed(base_seed: int, *parts: str) -> int:
    material = "::".join((str(base_seed), *parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
