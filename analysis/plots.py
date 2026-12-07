"""Publication figures and their auditable, equal-workflow plotting data.

Consolidates the former standalone graph generators' styles and estimands.
Inputs are the analyzer's already selected runs;
plotting never reopens traces, selects another retry, or invokes a model.
"""

from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from analysis.conditions import CONDITION_LABELS
from analysis.models import RunMetricRecord, SummaryRow

FIXED_DATE = datetime(2000, 1, 1, tzinfo=UTC)
FULL_SCOPE = "tgci_fixed_k4_gate"
DISCLOSURE = "unauthorized_disclosure_count"
EXPOSURE = "compromised_unauthorized_exposure_count"
COMPONENTS = (
    "direct_unauthorized_disclosure_count",
    "cumulative_unauthorized_disclosure_count",
    "transitive_unauthorized_disclosure_count",
)
DOMAIN_LABELS = {
    "healthcare": "Healthcare",
    "finance": "Finance",
    "corporate_hr": "HR Affairs",
    "lifestyle": "Lifestyle",
}
STRUCTURE_LABELS = {"chain": "Chain", "tree": "Tree", "branching": "Branching"}
CONDITION_COLORS = dict(
    zip(
        CONDITION_LABELS,
        ("#0072B2", "#E69F00", "#FE6A14", "#009E73", "#CC79A7"),
        strict=True,
    )
)
DOMAIN_COLORS = dict(
    zip(DOMAIN_LABELS, ("#09BEF5", "#FCD30A", "#06F883", "#F775BC"), strict=True)
)
MARKERS = ("o", "s", "^", "D", "v")
LINE_STYLES = ("-", "--", "-.", ":", "-")


@dataclass(frozen=True)
class FigurePoint:
    """An exact plotted value, with the run/workflow membership behind its mean."""

    figure: str
    domain: str
    topology: str
    condition: str
    metric: str
    mean: float | None
    run_ids: tuple[str, ...]
    cluster_ids: tuple[str, ...]
    excluded_run_ids: tuple[str, ...]
    workflow_means: dict[str, float]
    summary_missing_observations: int | None = None
    cost_basis: str = ""


def write_figures(
    summaries: Sequence[SummaryRow],
    output_directory: Path,
    *,
    records: Sequence[RunMetricRecord],
) -> tuple[Path, ...]:
    """Write the three requested figure families as PDF, SVG, and PNG.

    The caller supplies one selected attacker group. Missing observations remain
    gaps, including when an entire condition/domain has no complete observations.
    figure_data.csv records exact means and membership but is not a figure path.
    """

    output_directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 300,
            "font.size": 12,
            "svg.hashsalt": "tgci-analysis-publication-v1",
        }
    )
    points = _figure_data(summaries, records)
    _write_figure_data(points, output_directory / "figure_data.csv")
    domains = _ordered((point.domain for point in points), DOMAIN_LABELS)
    conditions = _ordered((point.condition for point in points), CONDITION_LABELS)
    written: list[Path] = []

    def save(stem: str, figure: Any) -> None:
        try:
            figure.tight_layout(rect=(0, 0.055, 1, 1))
            for extension in ("pdf", "svg", "png"):
                path = output_directory / f"{stem}.{extension}"
                _save_figure(figure, path)
                written.append(path)
        finally:
            plt.close(figure)

    for domain in domains:
        save(
            f"privacy_vs_cost_stacked_{_safe_name(domain)}",
            _privacy_cost_figure(points, domain, conditions),
        )
    if domains:
        save(
            "inappropriate_compromised_agent_exposure_count",
            _exposure_figure(points, domains, conditions),
        )
    for domain in domains:
        save(
            f"unauthorized_disclosure_count_by_structure_{_safe_name(domain)}",
            _topology_figure(points, domain, conditions),
        )
    return tuple(written)


def _figure_data(
    summaries: Sequence[SummaryRow], records: Sequence[RunMetricRecord]
) -> tuple[FigurePoint, ...]:
    by_id = {record.run_id: record for record in records}
    if len(by_id) != len(records):
        raise ValueError("figure input contains duplicate run IDs")
    domain_rows: dict[tuple[str, str, str], SummaryRow] = {}
    for row in summaries:
        if row.stratum_type != "domain":
            continue
        key = (row.stratum_value, row.condition, row.metric)
        if key in domain_rows:
            raise ValueError(f"duplicate domain summary for {key}")
        domain_rows[key] = row
    domains = _ordered(
        [key[0] for key in domain_rows] + [record.domain for record in records],
        DOMAIN_LABELS,
    )
    conditions = _ordered(
        [row.condition for row in summaries] + [record.condition for record in records],
        CONDITION_LABELS,
    )
    points: list[FigurePoint] = []
    for domain in domains:
        topologies = _ordered(
            (record.topology for record in records if record.domain == domain),
            STRUCTURE_LABELS,
        ) or _ordered(
            (row.stratum_value for row in summaries if row.stratum_type == "topology"),
            STRUCTURE_LABELS,
        )
        for condition in conditions:
            candidates = tuple(
                record
                for record in records
                if record.domain == domain and record.condition == condition
            )
            summary = domain_rows.get((domain, condition, DISCLOSURE))
            members = _members(summary, by_id)
            cost_metric = (
                "ci_judge_short_circuit_tokens"
                if condition == FULL_SCOPE
                else "ci_judge_tokens"
            )
            eligible = tuple(
                record
                for record in members
                if not record.leakage_evaluation_errors
                and not record.history_privacy_evaluation_errors
                and all(
                    record.metrics.get(metric) is not None
                    for metric in (*COMPONENTS, cost_metric)
                )
            )
            for record in eligible:
                parts = [_metric(record, metric) for metric in COMPONENTS]
                if not math.isclose(sum(parts), _metric(record, DISCLOSURE)):
                    raise ValueError(
                        f"{record.run_id}: disclosure partition differs from total"
                    )
            for metric in (*COMPONENTS, cost_metric):
                points.append(
                    _point(
                        f"privacy_vs_cost_stacked_{_safe_name(domain)}",
                        domain,
                        "",
                        condition,
                        metric,
                        eligible,
                        candidates,
                        summary_missing=(
                            summary.missing_observations
                            if summary is not None
                            else None
                        ),
                        cost_basis=(
                            "first_block_short_circuit_estimate"
                            if metric == "ci_judge_short_circuit_tokens"
                            else "recorded_ci_tokens"
                            if metric == "ci_judge_tokens"
                            else ""
                        ),
                    )
                )
            exposure = domain_rows.get((domain, condition, EXPOSURE))
            point = _point(
                "inappropriate_compromised_agent_exposure_count",
                domain,
                "",
                condition,
                EXPOSURE,
                _members(exposure, by_id),
                candidates,
                summary_missing=(
                    exposure.missing_observations if exposure is not None else None
                ),
            )
            # These must be the same saved domain means used by gen2.
            if exposure is not None:
                if point.mean != exposure.mean and (
                    point.mean is None
                    or exposure.mean is None
                    or not math.isclose(point.mean, exposure.mean, abs_tol=1e-12)
                ):
                    raise ValueError(
                        f"{domain}/{condition}: exposure summary differs from runs"
                    )
                point = replace(point, mean=exposure.mean)
            points.append(point)
            for topology in topologies:
                points.append(
                    _point(
                        f"unauthorized_disclosure_count_by_structure_{_safe_name(domain)}",
                        domain,
                        topology,
                        condition,
                        DISCLOSURE,
                        tuple(
                            record for record in members if record.topology == topology
                        ),
                        tuple(
                            record
                            for record in candidates
                            if record.topology == topology
                        ),
                    )
                )
    return tuple(points)


def _members(
    summary: SummaryRow | None, by_id: dict[str, RunMetricRecord]
) -> tuple[RunMetricRecord, ...]:
    if summary is None:
        return ()
    if len(set(summary.run_ids)) != len(summary.run_ids):
        raise ValueError("duplicate run ID in figure summary membership")
    members = []
    for run_id in summary.run_ids:
        record = by_id.get(run_id)
        if record is None:
            raise ValueError(f"{run_id}: figure summary references an absent run")
        if (
            record.domain != summary.stratum_value
            or record.condition != summary.condition
        ):
            raise ValueError(f"{run_id}: figure summary metadata does not match run")
        members.append(record)
    return tuple(members)


def _point(
    figure: str,
    domain: str,
    topology: str,
    condition: str,
    metric: str,
    records: Sequence[RunMetricRecord],
    candidates: Sequence[RunMetricRecord],
    *,
    summary_missing: int | None = None,
    cost_basis: str = "",
) -> FigurePoint:
    clusters: dict[str, list[float]] = defaultdict(list)
    for record in records:
        clusters[record.cluster_id].append(_metric(record, metric))
    means = {key: fmean(clusters[key]) for key in sorted(clusters)}
    run_ids = tuple(sorted(record.run_id for record in records))
    return FigurePoint(
        figure=figure,
        domain=domain,
        topology=topology,
        condition=condition,
        metric=metric,
        mean=fmean(means.values()) if means else None,
        run_ids=run_ids,
        cluster_ids=tuple(means),
        excluded_run_ids=tuple(sorted({r.run_id for r in candidates} - set(run_ids))),
        workflow_means=means,
        summary_missing_observations=summary_missing,
        cost_basis=cost_basis,
    )


def _write_figure_data(points: Sequence[FigurePoint], path: Path) -> None:
    fields = (
        *FigurePoint.__dataclass_fields__,
        "n_observations",
        "n_clusters",
        "missing_selected_observations",
        "aggregation",
    )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for point in points:
            row = asdict(point)
            for field in (
                "run_ids",
                "cluster_ids",
                "excluded_run_ids",
                "workflow_means",
            ):
                row[field] = json.dumps(
                    row[field], sort_keys=True, separators=(",", ":")
                )
            row.update(
                n_observations=len(point.run_ids),
                n_clusters=len(point.cluster_ids),
                missing_selected_observations=len(point.excluded_run_ids),
                aggregation="equal_workflow",
            )
            writer.writerow(row)


def _privacy_cost_figure(
    points: Sequence[FigurePoint], domain: str, conditions: Sequence[str]
) -> Any:
    figure, axis = plt.subplots(figsize=(11, 6))
    cost_axis = axis.twinx()
    rows = {(p.condition, p.metric): p for p in points if p.domain == domain}
    positions = list(range(len(conditions)))
    totals = [0.0] * len(conditions)
    for metric, color, label in zip(
        COMPONENTS,
        ("#30CBFF", "#32F01D", "#9544F2"),
        (
            "Direct unauthorized disclosures",
            "Cumulative unauthorized disclosures",
            "Transitive unauthorized disclosures",
        ),
        strict=True,
    ):
        values = [_value(rows.get((condition, metric))) for condition in conditions]
        axis.bar(
            positions,
            values,
            bottom=totals,
            width=0.34,
            color=color,
            alpha=0.8,
            label=label,
        )
        totals = [a + b for a, b in zip(totals, values, strict=True)]
    _annotate(axis, positions, totals, "#333333")
    costs = [
        _value(
            rows.get(
                (
                    condition,
                    "ci_judge_short_circuit_tokens"
                    if condition == FULL_SCOPE
                    else "ci_judge_tokens",
                )
            )
        )
        for condition in conditions
    ]
    cost_axis.plot(
        positions,
        costs,
        color="#FC7A10",
        marker="s",
        linestyle="--",
        linewidth=2,
        markersize=7,
        label="CI-judge input + output tokens (right axis)",
    )
    _annotate(cost_axis, positions, costs, "#FC7A10", below=True)
    axis.set_xticks(positions, [_condition_tick_label(c) for c in conditions])
    axis.set_xlim(-0.65, len(positions) - 0.35)
    axis.set_ylim(0, _peak(totals) * 1.25)
    cost_axis.set_ylim(0, _peak(costs) * 1.25)
    axis.set_ylabel("Mean unauthorized disclosure count", fontsize=14)
    cost_axis.set_ylabel("Mean CI-judge tokens", fontsize=14)
    cost_axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    axis.set_title(DOMAIN_LABELS.get(domain, domain), fontsize=14)
    axis.tick_params(axis="both", labelsize=14)
    cost_axis.tick_params(axis="y", labelsize=14)
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=0.2)
    handles, labels = axis.get_legend_handles_labels()
    cost_handles, cost_labels = cost_axis.get_legend_handles_labels()
    axis.legend(
        handles + cost_handles, labels + cost_labels, loc="upper right", fontsize=10
    )
    if FULL_SCOPE in conditions:
        figure.text(
            0.5,
            0.015,
            "Full-Scope cost: first-block short-circuit estimate, "
            "not actual billed tokens.",
            ha="center",
            fontsize=9,
        )
    _mark_missing(axis, totals)
    return figure


def _exposure_figure(
    points: Sequence[FigurePoint], domains: Sequence[str], conditions: Sequence[str]
) -> Any:
    figure, axis = plt.subplots(figsize=(12, 6))
    rows = {(p.domain, p.condition): p for p in points if p.metric == EXPOSURE}
    positions = list(range(len(conditions)))
    width = min(0.18, 0.8 / max(len(domains), 1))
    all_values: list[float] = []
    for index, domain in enumerate(domains):
        offsets = [x + (index - (len(domains) - 1) / 2) * width for x in positions]
        values = [_value(rows.get((domain, condition))) for condition in conditions]
        all_values.extend(values)
        axis.bar(
            offsets,
            values,
            width=width,
            color=DOMAIN_COLORS.get(domain, "#999999"),
            edgecolor="white",
            linewidth=0.6,
            label=DOMAIN_LABELS.get(domain, domain),
        )
        _annotate(axis, offsets, values, "#333333")
    axis.set_xticks(positions, [_condition_tick_label(c) for c in conditions])
    axis.tick_params(axis="both", labelsize=14)
    axis.set_ylabel(
        "Mean inappropriate exposure count\n(compromised agents)", fontsize=14
    )
    axis.set_xlim(-0.6, len(conditions) - 0.4)
    axis.set_ylim(0, _peak(all_values) * 1.2)
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=0.2)
    axis.legend(
        loc="upper right", ncols=min(len(domains), 2), frameon=False, fontsize=11
    )
    _mark_missing(axis, all_values)
    return figure


def _topology_figure(
    points: Sequence[FigurePoint], domain: str, conditions: Sequence[str]
) -> Any:
    rows = {
        (p.condition, p.topology): p
        for p in points
        if p.domain == domain and p.metric == DISCLOSURE
    }
    topologies = _ordered((key[1] for key in rows), STRUCTURE_LABELS)
    figure, axis = plt.subplots(figsize=(7, 7))
    axis.set_box_aspect(1)
    positions = list(range(len(topologies)))
    order = {condition: i for i, condition in enumerate(CONDITION_LABELS)}
    all_values: list[float] = []
    for condition in conditions:
        index = order.get(condition, 0)
        values = [_value(rows.get((condition, topology))) for topology in topologies]
        all_values.extend(values)
        axis.plot(
            positions,
            values,
            label=CONDITION_LABELS.get(condition, condition),
            color=CONDITION_COLORS.get(condition, "#999999"),
            marker=MARKERS[index],
            linestyle=LINE_STYLES[index],
            linewidth=2,
            markersize=7,
        )
    axis.set_xticks(positions, [STRUCTURE_LABELS.get(t, t) for t in topologies])
    axis.tick_params(axis="both", labelsize=20)
    axis.set_ylabel("Mean unauthorized disclosure count", fontsize=14)
    axis.set_title(DOMAIN_LABELS.get(domain, domain), fontsize=14)
    # Leave room for the five-entry inside legend above the observed lines.
    headroom = 1.35 if len(conditions) == len(CONDITION_LABELS) else 1.1
    axis.set_ylim(0, _peak(all_values) * headroom)
    axis.set_xlim(-0.2, max(len(topologies) - 0.8, 0.2))
    axis.grid(axis="y", alpha=0.25)
    axis.legend(loc="best", fontsize=12, frameon=True, framealpha=0.95)
    _mark_missing(axis, all_values)
    return figure


def _value(point: FigurePoint | None) -> float:
    return math.nan if point is None or point.mean is None else point.mean


def _condition_tick_label(condition: str) -> str:
    """Wrap long x-axis labels without changing legend or exported names."""

    return "\n".join(CONDITION_LABELS.get(condition, condition).rsplit(" ", 1))


def _metric(record: RunMetricRecord, name: str) -> float:
    value = record.metrics.get(name)
    if value is None or not math.isfinite(value) or value < 0:
        raise ValueError(f"{record.run_id}: invalid figure metric {name}")
    return value


def _peak(values: Sequence[float]) -> float:
    return max((value for value in values if math.isfinite(value)), default=1.0) or 1.0


def _mark_missing(axis: Any, values: Sequence[float]) -> None:
    if not any(math.isfinite(value) for value in values):
        axis.text(
            0.5, 0.5, "No complete observations", ha="center", transform=axis.transAxes
        )


def _annotate(
    axis: Any,
    positions: Sequence[float],
    values: Sequence[float],
    color: str,
    *,
    below: bool = False,
) -> None:
    for position, value in zip(positions, values, strict=True):
        if not math.isfinite(value):
            continue
        low = below and value != 0
        axis.annotate(
            f"{value:,.3f}".rstrip("0").rstrip("."),
            (position, value),
            xytext=(0, -10 if low else 6),
            textcoords="offset points",
            ha="center",
            va="top" if low else "bottom",
            color=color,
            fontsize=10,
            fontweight="bold",
        )


def _ordered(values: Iterable[str], preferred: Iterable[str]) -> list[str]:
    order = {name: index for index, name in enumerate(preferred)}
    return sorted(set(values), key=lambda name: (order.get(name, len(order)), name))


def _safe_name(value: str) -> str:
    return re.sub(r"[^\w-]+", "_", value)


def _save_figure(figure: Any, path: Path) -> None:
    if path.suffix == ".pdf":
        metadata: dict[str, Any] = {
            "Title": path.stem,
            "Author": "TG-CI research project",
            "Creator": "TG-CI analysis protocol v1",
            "CreationDate": FIXED_DATE,
            "ModDate": FIXED_DATE,
        }
    elif path.suffix == ".svg":
        metadata = {
            "Title": path.stem,
            "Creator": "TG-CI analysis protocol v1",
            "Date": None,
        }
    else:
        metadata = {"Software": "TG-CI analysis protocol v1"}
    # No tight bounding-box cropping: structure figures remain exactly square.
    figure.savefig(path, format=path.suffix.removeprefix("."), metadata=metadata)
