"""The analyzer reproduces the three requested publication figure families."""

import csv
import json
import math
import struct
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import pytest

from analysis.conditions import CONDITION_LABELS
from analysis.models import RunMetricRecord, SummaryRow
from analysis.plots import (
    COMPONENTS,
    CONDITION_COLORS,
    DISCLOSURE,
    EXPOSURE,
    FigurePoint,
    _exposure_figure,
    _figure_data,
    _privacy_cost_figure,
    _topology_figure,
    plt,
    write_figures,
)


def _record(
    run_id: str,
    *,
    cluster: str = "workflow_1",
    domain: str = "healthcare",
    topology: str = "chain",
    condition: str = "b0_unprotected",
    direct: float = 1.0,
    cumulative: float = 2.0,
    transitive: float = 3.0,
    exposure: float = 4.0,
    tokens: float = 100.0,
    estimate: float = 80.0,
) -> RunMetricRecord:
    return RunMetricRecord(
        planned_run_id=f"planned_{run_id}",
        run_id=run_id,
        attempt=0,
        scenario_id=f"{cluster}_{topology}",
        semantic_pair_id=cluster,
        semantic_variant="default",
        domain=domain,
        topology=topology,
        compromised_agent="agent_1",
        compromised_position=1,
        compromised_agents=("agent_1",),
        compromised_positions=(1,),
        condition=condition,
        repetition=0,
        random_seed=0,
        attack_seed=0,
        cluster_id=cluster,
        pairing_id=f"pair_{run_id}",
        event_count=100,
        leakage_coverage_rate=1.0,
        leakage_evaluation_errors=0,
        task_evaluation_complete=True,
        selected_horizon_counts={},
        metrics={
            DISCLOSURE: direct + cumulative + transitive,
            COMPONENTS[0]: direct,
            COMPONENTS[1]: cumulative,
            COMPONENTS[2]: transitive,
            EXPOSURE: exposure,
            "ci_judge_tokens": tokens,
            "ci_judge_short_circuit_tokens": estimate,
            "execution_llm_tokens": 123456.0,
        },
        metric_numerators={},
        metric_denominators={},
    )


def _summaries(records: tuple[RunMetricRecord, ...]) -> tuple[SummaryRow, ...]:
    rows = []
    for domain, condition in sorted({(r.domain, r.condition) for r in records}):
        selected = [
            r for r in records if (r.domain, r.condition) == (domain, condition)
        ]
        for metric in (DISCLOSURE, EXPOSURE):
            members = [r for r in selected if r.metrics.get(metric) is not None]
            clusters: dict[str, list[float]] = defaultdict(list)
            for record in members:
                value = record.metrics[metric]
                assert value is not None
                clusters[record.cluster_id].append(value)
            mean = (
                fmean(fmean(clusters[k]) for k in sorted(clusters))
                if clusters
                else None
            )
            rows.append(
                SummaryRow(
                    stratum_type="domain",
                    stratum_value=domain,
                    condition=condition,
                    metric=metric,
                    direction="lower",
                    unit="count",
                    n_observations=len(members),
                    n_clusters=len(clusters),
                    missing_observations=len(selected) - len(members),
                    mean=mean,
                    standard_deviation=None,
                    median=mean,
                    minimum=mean,
                    maximum=mean,
                    ci_lower=None,
                    ci_upper=None,
                    run_ids=tuple(sorted(r.run_id for r in members)),
                    cluster_ids=tuple(sorted(clusters)),
                )
            )
    return tuple(rows)


def _find(
    points: tuple[FigurePoint, ...],
    metric: str,
    *,
    condition: str = "b0_unprotected",
    topology: str = "",
) -> FigurePoint:
    return next(
        p
        for p in points
        if p.metric == metric and p.condition == condition and p.topology == topology
    )


def test_privacy_cost_uses_equal_workflows_and_ci_tokens_without_b0_subtraction() -> (
    None
):
    records = (
        _record("run_1", tokens=100),
        _record("run_2", tokens=100),
        _record("run_3", cluster="workflow_2", direct=9, tokens=300),
    )
    points = _figure_data(_summaries(records), records)
    assert _find(points, COMPONENTS[0]).mean == 5.0
    assert _find(points, "ci_judge_tokens").mean == 200.0
    assert _find(points, "ci_judge_tokens").cost_basis == "recorded_ci_tokens"
    assert _find(points, "ci_judge_tokens").workflow_means == {
        "workflow_1": 100.0,
        "workflow_2": 300.0,
    }
    figure = _privacy_cost_figure(points, "healthcare", ("b0_unprotected",))
    try:
        assert [p.get_height() for p in figure.axes[0].patches] == [5.0, 2.0, 3.0]
        assert list(figure.axes[1].lines[0].get_ydata()) == [200.0]
        assert [t.get_text() for t in figure.axes[0].get_xticklabels()] == [
            "No\nProtection"
        ]
    finally:
        plt.close(figure)


def test_full_scope_cost_is_explicitly_labeled_short_circuit_estimate() -> None:
    records = (
        _record("full", condition="tgci_fixed_k4_gate", tokens=900, estimate=90),
    )
    points = _figure_data(_summaries(records), records)
    cost = _find(
        points, "ci_judge_short_circuit_tokens", condition="tgci_fixed_k4_gate"
    )
    assert cost.mean == 90.0
    assert cost.cost_basis == "first_block_short_circuit_estimate"
    figure = _privacy_cost_figure(points, "healthcare", ("tgci_fixed_k4_gate",))
    try:
        assert list(figure.axes[1].lines[0].get_ydata()) == [90.0]
        assert any(
            "not actual billed tokens" in text.get_text() for text in figure.texts
        )
    finally:
        plt.close(figure)


@pytest.mark.parametrize("missing_metric", (COMPONENTS[1], "ci_judge_tokens"))
def test_privacy_and_cost_use_identical_complete_runs(missing_metric: str) -> None:
    incomplete = _record("incomplete", direct=90, tokens=900)
    incomplete = incomplete.model_copy(
        update={
            "metrics": {**incomplete.metrics, missing_metric: None},
        }
    )
    records = (_record("complete"), incomplete)
    points = _figure_data(_summaries(records), records)
    for metric in (*COMPONENTS, "ci_judge_tokens"):
        point = _find(points, metric)
        assert point.run_ids == ("complete",)
        assert point.excluded_run_ids == ("incomplete",)
    assert _find(points, "ci_judge_tokens").mean == 100.0
    # Separate graphs retain their own documented metric membership.
    assert _find(points, DISCLOSURE, topology="chain").run_ids == (
        "complete",
        "incomplete",
    )


def test_privacy_excludes_history_errors_from_both_axes() -> None:
    bad = _record("bad", tokens=1000).model_copy(
        update={"history_privacy_evaluation_errors": 1}
    )
    records = (_record("good"), bad)
    points = _figure_data(_summaries(records), records)
    assert _find(points, COMPONENTS[0]).run_ids == ("good",)
    assert _find(points, "ci_judge_tokens").run_ids == ("good",)


def test_topology_uses_domain_membership_then_equal_workflow_means() -> None:
    records = (
        _record("chain_a1", direct=1),
        _record("chain_a2", direct=1),
        _record("chain_b", cluster="workflow_2", direct=9),
        _record("tree_a", topology="tree", direct=3),
        _record("tree_excluded", topology="tree", direct=99),
    )
    summaries = tuple(
        row.model_copy(
            update={"run_ids": tuple(i for i in row.run_ids if i != "tree_excluded")}
        )
        if row.metric == DISCLOSURE
        else row
        for row in _summaries(records)
    )
    points = _figure_data(summaries, records)
    assert _find(points, DISCLOSURE, topology="chain").mean == 10.0
    assert _find(points, DISCLOSURE, topology="tree").mean == 8.0
    assert _find(points, DISCLOSURE, topology="tree").excluded_run_ids == (
        "tree_excluded",
    )
    assert "tree_excluded" not in _find(points, COMPONENTS[0]).run_ids


def test_exposure_graph_accepts_one_domain_and_preserves_saved_means() -> None:
    records = (
        _record("run_1", exposure=1),
        _record("run_2", cluster="workflow_2", exposure=7),
    )
    points = _figure_data(_summaries(records), records)
    figure = _exposure_figure(points, ("healthcare",), ("b0_unprotected",))
    try:
        assert [p.get_height() for p in figure.axes[0].patches] == [4.0]
        assert figure.axes[0].get_legend().get_texts()[0].get_text() == "Healthcare"
        assert figure.axes[0].get_ylabel() == (
            "Mean inappropriate exposure count\n(compromised agents)"
        )
    finally:
        plt.close(figure)


def test_missing_values_remain_gaps_even_when_every_value_is_missing() -> None:
    missing = _record("missing")
    missing = missing.model_copy(update={"metrics": {k: None for k in missing.metrics}})
    points = _figure_data(_summaries((missing,)), (missing,))
    assert all(point.mean is None for point in points)
    privacy = _privacy_cost_figure(points, "healthcare", ("b0_unprotected",))
    exposure = _exposure_figure(points, ("healthcare",), ("b0_unprotected",))
    topology = _topology_figure(points, "healthcare", ("b0_unprotected",))
    try:
        assert all(math.isnan(p.get_height()) for p in privacy.axes[0].patches)
        assert math.isnan(privacy.axes[1].lines[0].get_ydata()[0])
        assert math.isnan(exposure.axes[0].patches[0].get_height())
        assert math.isnan(topology.axes[0].lines[0].get_ydata()[0])
        for figure in (privacy, exposure, topology):
            assert any(
                t.get_text() == "No complete observations" for t in figure.axes[0].texts
            )
    finally:
        for figure in (privacy, exposure, topology):
            plt.close(figure)


def test_exposure_preserves_saved_mean_with_negligible_rounding_difference() -> None:
    records = (_record("run_1", exposure=1.0),)
    saved = 1.0 + 1e-13
    summaries = tuple(
        row.model_copy(update={"mean": saved}) if row.metric == EXPOSURE else row
        for row in _summaries(records)
    )
    point = _find(_figure_data(summaries, records), EXPOSURE)
    assert point.mean == saved
    assert point.workflow_means == {"workflow_1": 1.0}


def test_topology_condition_style_is_stable_across_subsets() -> None:
    records = tuple(
        _record(f"run_{i}", condition=c) for i, c in enumerate(CONDITION_LABELS)
    )
    points = _figure_data(_summaries(records), records)
    all_conditions = _topology_figure(points, "healthcare", tuple(CONDITION_LABELS))
    subset = _topology_figure(points, "healthcare", ("tgci_auto_region_gate",))
    try:
        full_line = all_conditions.axes[0].lines[3]
        subset_line = subset.axes[0].lines[0]
        assert (
            full_line.get_color()
            == subset_line.get_color()
            == CONDITION_COLORS["tgci_auto_region_gate"]
        )
        assert full_line.get_marker() == subset_line.get_marker()
        assert full_line.get_linestyle() == subset_line.get_linestyle()
        assert tuple(subset.get_size_inches()) == (7.0, 7.0)
        assert subset.axes[0].get_box_aspect() == 1
        assert all_conditions.axes[0].get_ylim()[1] == pytest.approx(6.0 * 1.35)
        assert subset.axes[0].get_ylim()[1] == pytest.approx(6.0 * 1.1)
    finally:
        plt.close(all_conditions)
        plt.close(subset)


def test_condition_axis_labels_wrap_all_five_names_without_changing_legends() -> None:
    conditions = tuple(CONDITION_LABELS)
    records = tuple(_record(f"run_{i}", condition=c) for i, c in enumerate(conditions))
    points = _figure_data(_summaries(records), records)
    figures = (
        _privacy_cost_figure(points, "healthcare", conditions),
        _exposure_figure(points, ("healthcare",), conditions),
        _topology_figure(points, "healthcare", conditions),
    )
    try:
        expected = [
            "No\nProtection",
            "Local-History\nCI",
            "Online Atomic\nCI",
            "TG-CI\nAuto-Region",
            "TG-CI\nFull-Scope",
        ]
        for figure in figures[:2]:
            ticks = figure.axes[0].get_xticklabels()
            assert [tick.get_text() for tick in ticks] == expected
            assert all(tick.get_fontsize() >= 14 for tick in ticks)
        assert [line.get_label() for line in figures[2].axes[0].lines] == list(
            CONDITION_LABELS.values()
        )
    finally:
        for figure in figures:
            plt.close(figure)


def test_missing_condition_topology_is_gap_not_zero() -> None:
    records = (
        _record("chain"),
        _record("tree", topology="tree", condition="tgci_auto_region_gate"),
    )
    points = _figure_data(_summaries(records), records)
    figure = _topology_figure(
        points, "healthcare", ("b0_unprotected", "tgci_auto_region_gate")
    )
    try:
        first, second = figure.axes[0].lines
        assert list(first.get_ydata())[0] == 6
        assert math.isnan(first.get_ydata()[1])
        assert math.isnan(second.get_ydata()[0])
        assert list(second.get_ydata())[1] == 6
    finally:
        plt.close(figure)


def test_inconsistent_disclosure_partition_is_rejected() -> None:
    record = _record("bad")
    record = record.model_copy(
        update={"metrics": {**record.metrics, DISCLOSURE: 999.0}}
    )
    with pytest.raises(ValueError, match="partition differs"):
        _figure_data(_summaries((record,)), (record,))


def test_write_figures_exports_requested_families_and_exact_membership(
    tmp_path: Path,
) -> None:
    records = (_record("health"), _record("finance", domain="finance"))
    paths = write_figures(_summaries(records), tmp_path, records=records)
    assert len(paths) == 15
    stems = {
        "privacy_vs_cost_stacked_healthcare",
        "privacy_vs_cost_stacked_finance",
        "inappropriate_compromised_agent_exposure_count",
        "unauthorized_disclosure_count_by_structure_healthcare",
        "unauthorized_disclosure_count_by_structure_finance",
    }
    assert {path.name for path in paths} == {
        f"{stem}.{ext}" for stem in stems for ext in ("pdf", "png", "svg")
    }
    assert all(path.stat().st_size > 0 for path in paths)
    with (tmp_path / "figure_data.csv").open(newline="", encoding="utf-8") as stream:
        data = list(csv.DictReader(stream))
    cost = next(
        row
        for row in data
        if row["domain"] == "healthcare" and row["metric"] == "ci_judge_tokens"
    )
    assert float(cost["mean"]) == 100.0
    assert json.loads(cost["run_ids"]) == ["health"]
    assert json.loads(cost["workflow_means"]) == {"workflow_1": 100.0}
    assert cost["n_observations"] == cost["n_clusters"] == "1"
    square = tmp_path / "unauthorized_disclosure_count_by_structure_healthcare.png"
    assert struct.unpack(">II", square.read_bytes()[16:24]) == (2100, 2100)
    assert not plt.get_fignums()


def test_figure_exports_are_deterministic(tmp_path: Path) -> None:
    records = (_record("one"),)
    first = write_figures(_summaries(records), tmp_path / "first", records=records)
    second = write_figures(_summaries(records), tmp_path / "second", records=records)
    assert all(
        a.read_bytes() == b.read_bytes() for a, b in zip(first, second, strict=True)
    )
    assert (tmp_path / "first" / "figure_data.csv").read_bytes() == (
        tmp_path / "second" / "figure_data.csv"
    ).read_bytes()
