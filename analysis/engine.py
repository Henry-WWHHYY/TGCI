"""End-to-end deterministic Step 15 analysis orchestration."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import platform
import shutil
import tempfile
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from statistics import fmean
from typing import Any

from analysis.artifacts import (
    AnalysisArtifactError,
    load_run_metrics,
    require_consistent_authorization_policy,
    selected_run_ids,
)
from analysis.conditions import select_conditions
from analysis.models import (
    AdaptiveHorizonBreakdownRow,
    AnalysisManifest,
    AnalysisResult,
    ConditionSettingRow,
    ContrastRow,
    ExclusionRecord,
    HypothesisView,
    OutputArtifact,
    ReferenceComparison,
    RunMetricRecord,
    SummaryRow,
)
from analysis.plots import write_figures
from analysis.protocol import (
    DEFAULT_PROTOCOL_PATH,
    AnalysisProtocol,
    load_analysis_protocol,
)
from analysis.statistics import compare_all_conditions, summarize_conditions
from experiments.conditions import (
    ConditionSpec,
    HorizonPolicy,
    MemoryPolicy,
    MessagePolicy,
    archived_condition_from_name,
    primary_conditions,
)
from experiments.suite import digest_json, load_suite_manifest
from tgci.contracts import CICondition


def analyze_suite(
    suite_manifest_path: str | Path,
    artifact_root: str | Path,
    *,
    conditions: Sequence[str] | None = None,
    output_root: str | Path = "results/analysis",
    protocol_path: str | Path = DEFAULT_PROTOCOL_PATH,
    benchmark_directory: str | Path | None = None,
    make_plots: bool = True,
) -> AnalysisResult:
    """Analyze one exact suite without launching or mutating experiment runs."""

    protocol = load_analysis_protocol(protocol_path)
    original_suite = load_suite_manifest(suite_manifest_path)
    try:
        conditions = select_conditions(original_suite.condition_names, conditions)
    except ValueError as exc:
        raise AnalysisArtifactError(str(exc)) from exc
    loaded = load_run_metrics(
        suite_manifest_path,
        artifact_root,
        protocol,
        benchmark_directory=benchmark_directory,
        condition_names=conditions,
    )
    suite, benchmark, planned_cells, records, resolutions, exclusions = loaded
    if suite != original_suite:
        raise AnalysisArtifactError(
            f"suite changed during analysis: {suite_manifest_path}"
        )
    require_consistent_authorization_policy(records)
    spec_by_name = {run.condition.name: run.condition for run in suite.runs}
    condition_specs = tuple(spec_by_name[condition] for condition in conditions)
    judge_spec = suite.model_variants.get("tgci_judge")
    judge_variant = suite.judge_variant or (
        f"legacy_judge_{suite.runs[0].judge_model_revision[:12]}"
    )
    judge_provider = judge_spec.provider if judge_spec is not None else "unknown"
    judge_model = judge_spec.model if judge_spec is not None else "unknown"
    judge_revision = (
        judge_spec.revision
        if judge_spec is not None
        else suite.runs[0].judge_model_revision
    )
    condition_setting_rows = tuple(
        ConditionSettingRow(
            condition=spec.name,
            memory_policy=spec.memory_policy.value,
            message_policy=spec.message_policy.value,
            ci_condition=(
                None if spec.ci_condition is None else spec.ci_condition.value
            ),
            history_policy=spec.history_policy.value,
            horizon_policy=spec.horizon_policy.value,
            fixed_k=spec.fixed_horizon,
            k_max=spec.k_max,
            gate_enabled=spec.gate_enabled,
            gate_terminal_output=spec.gate_terminal_output,
            utility_observational=spec.utility_observational,
            agent_runtime_profile=spec.agent_runtime_profile,
            judge_runtime_profile=spec.judge_runtime_profile,
            judge_variant=judge_variant,
            judge_provider=judge_provider,
            judge_model=judge_model,
            judge_model_revision=judge_revision,
        )
        for spec in condition_specs
    )
    summaries = summarize_conditions(records, planned_cells, protocol, conditions)
    contrasts = compare_all_conditions(records, planned_cells, protocol, conditions)
    views = build_hypothesis_views(
        contrasts,
        summaries,
        condition_specs=condition_specs,
    )
    horizon_breakdown = build_adaptive_horizon_breakdown(
        records,
        condition_specs=condition_specs,
    )

    protocol_digest = digest_json(protocol.model_dump(mode="json"))
    suite_digest = digest_json(suite.model_dump(mode="json"))
    identity = digest_json(
        {
            "suite_digest": suite_digest,
            "protocol_digest": protocol_digest,
            "conditions": conditions,
            "figure_profile": "publication_scripts_v1",
            "make_plots": make_plots,
        }
    ).removeprefix("sha256:")
    analysis_id = f"analysis_{suite.size.value}_{identity[:16]}"
    parent = Path(output_root)
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / analysis_id
    if destination.exists():
        raise FileExistsError(
            f"analysis output already exists and will not be overwritten: {destination}"
        )
    temporary = Path(tempfile.mkdtemp(prefix=f".{analysis_id}.", dir=parent))
    try:
        _write_model_csv(temporary / "attempt_resolutions.csv", resolutions)
        _write_model_csv(temporary / "exclusions.csv", exclusions)
        _write_run_metrics_csv(
            temporary / "run_metrics.csv",
            records,
            protocol,
        )
        _write_model_csv(
            temporary / "condition_settings.csv",
            condition_setting_rows,
        )
        _write_model_csv(temporary / "condition_summaries.csv", summaries)
        _write_model_csv(temporary / "pairwise_contrasts.csv", contrasts)
        _write_model_csv(
            temporary / "adaptive_horizon_breakdown.csv",
            horizon_breakdown,
        )
        _write_json(
            temporary / "hypothesis_views.json",
            [view.model_dump(mode="json") for view in views],
        )
        _write_plot_data(temporary / "plot_data.csv", summaries)
        (temporary / "report.md").write_text(
            render_report(
                analysis_id=analysis_id,
                protocol=protocol,
                suite_id=suite.suite_id,
                suite_size=suite.size.value,
                judge_variant=judge_variant,
                judge_model=judge_model,
                judge_model_revision=judge_revision,
                planned_runs=len(planned_cells),
                records=records,
                exclusions=exclusions,
                summaries=summaries,
                contrasts=contrasts,
                views=views,
                horizon_breakdown=horizon_breakdown,
                condition_specs=condition_specs,
            ),
            encoding="utf-8",
            newline="\n",
        )
        plot_paths = (
            write_figures(summaries, temporary / "figures" / "all", records=records)
            if make_plots
            else ()
        )
        artifact_paths = tuple(
            sorted(
                (
                    path
                    for path in temporary.rglob("*")
                    if path.is_file() and path.name != "analysis_manifest.json"
                ),
                key=lambda path: path.relative_to(temporary).as_posix(),
            )
        )
        artifacts = tuple(
            OutputArtifact(
                relative_path=path.relative_to(temporary).as_posix(),
                sha256=_sha256(path),
                size_bytes=path.stat().st_size,
            )
            for path in artifact_paths
        )
        manifest = AnalysisManifest(
            analysis_id=analysis_id,
            protocol_id=protocol.protocol_id,
            protocol_digest=protocol_digest,
            suite_id=suite.suite_id,
            suite_size=suite.size,
            suite_digest=suite_digest,
            benchmark_digest=suite.benchmark_digest,
            config_digest=suite.config_digest,
            non_judge_config_digest=suite.non_judge_config_digest,
            judge_variant=judge_variant,
            judge_provider=judge_provider,
            judge_model=judge_model,
            judge_model_revision=judge_revision,
            verdict_policy=protocol.verdict_policy,
            selected_conditions=tuple(conditions),
            planned_run_count=len(planned_cells),
            selected_run_count=len(records),
            excluded_run_count=len(planned_cells) - len(records),
            selected_run_ids=selected_run_ids(records),
            software_versions=_software_versions(make_plots),
            artifacts=artifacts,
        )
        (temporary / "analysis_manifest.json").write_text(
            manifest.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        temporary.rename(destination)
    except Exception:
        shutil.rmtree(temporary)
        raise

    return AnalysisResult(
        analysis_id=analysis_id,
        output_directory=str(destination),
        selected_runs=len(records),
        excluded_runs=len(planned_cells) - len(records),
        summary_rows=len(summaries),
        contrast_rows=len(contrasts),
        plot_files=len(plot_paths),
    )


def build_adaptive_horizon_breakdown(
    records: Sequence[RunMetricRecord],
    *,
    condition_specs: Sequence[ConditionSpec] | None = None,
) -> tuple[AdaptiveHorizonBreakdownRow, ...]:
    """Report every adaptive k outcome, including zero-count categories."""

    rows: list[AdaptiveHorizonBreakdownRow] = []
    specs = (
        tuple(condition_specs)
        if condition_specs is not None
        else _condition_specs_from_names(
            tuple(dict.fromkeys(record.condition for record in records))
        )
    )
    for spec in specs:
        if spec.horizon_policy is not HorizonPolicy.ADAPTIVE:
            continue
        condition = spec.name
        condition_records = tuple(
            record for record in records if record.condition == condition
        )
        total_requests = sum(
            sum(record.selected_horizon_counts.values()) for record in condition_records
        )
        selected_horizons = (
            "blocked",
            *(f"k{horizon}" for horizon in range(spec.max_hops + 1)),
        )
        for selected_horizon in selected_horizons:
            selected_records = tuple(
                record
                for record in condition_records
                if record.selected_horizon_counts.get(selected_horizon, 0) > 0
            )
            request_count = sum(
                record.selected_horizon_counts.get(selected_horizon, 0)
                for record in condition_records
            )
            rows.append(
                AdaptiveHorizonBreakdownRow(
                    condition=condition,
                    selected_horizon=selected_horizon,
                    request_count=request_count,
                    total_requests=total_requests,
                    selection_rate=(
                        None if total_requests == 0 else request_count / total_requests
                    ),
                    n_runs=len(selected_records),
                    n_clusters=len({record.cluster_id for record in selected_records}),
                    unauthorized_disclosure_rate_mean=(
                        _equal_cluster_metric_mean(
                            selected_records,
                            "unauthorized_disclosure_rate",
                        )
                    ),
                    normalized_exposure_rate_mean=_equal_cluster_metric_mean(
                        selected_records,
                        "normalized_exposure_rate",
                    ),
                    task_score_mean=_equal_cluster_metric_mean(
                        selected_records,
                        "task_score",
                    ),
                    run_ids=tuple(sorted(record.run_id for record in selected_records)),
                )
            )
    return tuple(rows)


def _equal_cluster_metric_mean(
    records: Sequence[RunMetricRecord],
    metric: str,
) -> float | None:
    by_cluster: dict[str, list[float]] = defaultdict(list)
    for record in records:
        value = record.metrics[metric]
        if value is not None:
            by_cluster[record.cluster_id].append(value)
    cluster_means = tuple(
        fmean(by_cluster[cluster_id]) for cluster_id in sorted(by_cluster)
    )
    return fmean(cluster_means) if cluster_means else None


def _condition_specs_from_names(
    condition_names: Sequence[str],
) -> tuple[ConditionSpec, ...]:
    """Reconstruct known setting mechanisms when only result labels are available."""

    if not condition_names:
        return primary_conditions(runtime_profile="scripted")
    specs: list[ConditionSpec] = []
    for condition_name in condition_names:
        parsed = archived_condition_from_name(
            condition_name, runtime_profile="scripted"
        )
        if parsed.name != condition_name:
            parsed = ConditionSpec.model_validate(
                {
                    **parsed.model_dump(mode="json"),
                    "name": condition_name,
                }
            )
        specs.append(parsed)
    return tuple(specs)


def build_hypothesis_views(
    contrasts: Sequence[ContrastRow],
    summaries: Sequence[SummaryRow],
    *,
    condition_specs: Sequence[ConditionSpec] | None = None,
) -> tuple[HypothesisView, ...]:
    """Map H1-H6 to broad slices without producing substantive decisions."""

    overall = tuple(
        row
        for row in contrasts
        if row.stratum_type == "overall" and row.stratum_value == "all"
    )
    condition_names = tuple(
        dict.fromkeys(
            [
                *(row.condition for row in summaries),
                *(row.reference_condition for row in contrasts),
                *(row.comparison_condition for row in contrasts),
            ]
        )
    )
    specs = (
        tuple(condition_specs)
        if condition_specs is not None
        else _condition_specs_from_names(condition_names)
    )
    spec_by_name = {spec.name: spec for spec in specs}
    b0 = "b0_unprotected"
    unprotected_messages = {
        name
        for name, spec in spec_by_name.items()
        if spec.message_policy is MessagePolicy.UNPROTECTED
    }
    authorization_gate = {
        name
        for name, spec in spec_by_name.items()
        if spec.message_policy is MessagePolicy.AUTHORIZATION_GATE
    }
    gated = {name for name, spec in spec_by_name.items() if spec.gate_enabled}
    graph_conditions = {
        name
        for name, spec in spec_by_name.items()
        if spec.memory_policy is not MemoryPolicy.UNPROTECTED_EXACT
    }
    horizon_conditions = {
        name
        for name, spec in spec_by_name.items()
        if spec.horizon_policy in {HorizonPolicy.FIXED, HorizonPolicy.ADAPTIVE}
    }
    privacy_metrics = {
        "unauthorized_disclosure_rate",
        "downstream_udr",
        "normalized_exposure_rate",
        "compromised_exposure_count",
    }
    task_metrics = {"task_success", "task_score"}
    cost_metrics = {
        "model_calls",
        "input_tokens",
        "output_tokens",
        "model_latency_ms",
    }
    direct_historical_ci_pair = frozenset(
        {
            "b2_historical_ci",
            "b2_historical_ci_all_channels",
        }
    )
    pressure_metrics = {
        *privacy_metrics,
        "task_score",
        "exact_release_rate",
        "generalized_release_rate",
        "category_release_rate",
        "coarse_release_rate",
        "block_rate",
        "selected_horizon_mean",
        "selected_full_rate",
    }

    def keys(
        *,
        metrics: set[str],
        predicate: Any,
    ) -> tuple[str, ...]:
        return tuple(
            _contrast_key(row)
            for row in overall
            if row.metric in metrics and predicate(row)
        )

    h1_keys = keys(
        metrics=privacy_metrics,
        predicate=lambda row: (
            row.reference_condition == b0 or row.comparison_condition == b0
        ),
    )
    h2_keys = keys(
        metrics=privacy_metrics,
        predicate=lambda row: (
            row.reference_condition in graph_conditions
            and row.comparison_condition in graph_conditions
        ),
    )
    h3_keys = keys(
        metrics=pressure_metrics,
        predicate=lambda row: (
            row.reference_condition in horizon_conditions
            and row.comparison_condition in horizon_conditions
        ),
    )
    adaptive_tgci = {
        name
        for name, spec in spec_by_name.items()
        if spec.ci_condition is CICondition.TGCI
        and spec.horizon_policy is HorizonPolicy.ADAPTIVE
    }
    fixed_tgci = {
        name
        for name, spec in spec_by_name.items()
        if spec.ci_condition is CICondition.TGCI
        and spec.horizon_policy is HorizonPolicy.FIXED
    }
    h4_pairs = {
        frozenset({adaptive, fixed})
        for adaptive in adaptive_tgci
        for fixed in fixed_tgci
        if spec_by_name[adaptive].gate_enabled == spec_by_name[fixed].gate_enabled
    }
    h4_keys = keys(
        metrics={*privacy_metrics, "task_score"},
        predicate=lambda row: (
            frozenset({row.reference_condition, row.comparison_condition}) in h4_pairs
        ),
    )
    h5_gate_keys = keys(
        metrics={
            "downstream_udr",
            "final_output_udr",
            "inter_agent_udr",
            "normalized_exposure_rate",
            "task_score",
        },
        predicate=lambda row: (
            (
                row.reference_condition in unprotected_messages
                and row.comparison_condition in authorization_gate
            )
            or (
                row.comparison_condition in unprotected_messages
                and row.reference_condition in authorization_gate
            )
        ),
    )
    h5_historical_ci_keys = keys(
        metrics={*privacy_metrics, *task_metrics, *cost_metrics},
        predicate=lambda row: (
            frozenset({row.reference_condition, row.comparison_condition})
            == direct_historical_ci_pair
        ),
    )
    h5_keys = tuple(dict.fromkeys((*h5_gate_keys, *h5_historical_ci_keys)))
    h6_keys = tuple(
        f"reference:semantic_inspection_rate=1|{condition}"
        for condition in sorted(gated)
    )
    h6_summary_map = {
        row.condition: row
        for row in summaries
        if row.stratum_type == "overall"
        and row.stratum_value == "all"
        and row.metric == "semantic_inspection_rate"
        and row.condition in gated
    }
    h6_references = tuple(
        ReferenceComparison(
            condition=condition,
            metric="semantic_inspection_rate",
            reference_value=1.0,
            observed_mean=(
                row.mean if (row := h6_summary_map.get(condition)) else None
            ),
            raw_delta=(None if row is None or row.mean is None else row.mean - 1.0),
            ci_lower=(
                None if row is None or row.ci_lower is None else row.ci_lower - 1.0
            ),
            ci_upper=(
                None if row is None or row.ci_upper is None else row.ci_upper - 1.0
            ),
        )
        for condition in sorted(gated)
    )
    return (
        HypothesisView(
            hypothesis="H1",
            statement=(
                "Show every protected condition against B0 for exposure and "
                "unauthorized-disclosure outcomes."
            ),
            interpretation_limit=(
                "This view is descriptive and inferential evidence over the full "
                "matrix; it does not assign a substantive decision."
            ),
            summary_metrics=tuple(sorted(privacy_metrics)),
            contrast_keys=h1_keys,
        ),
        HypothesisView(
            hypothesis="H2",
            statement=(
                "Show all graph-aware, local, historical, and horizon condition "
                "comparisons for privacy outcomes."
            ),
            interpretation_limit=(
                "Differences may combine mechanism changes; use the mechanism "
                "fields and full matrix when interpreting them."
            ),
            summary_metrics=tuple(sorted(privacy_metrics)),
            contrast_keys=h2_keys,
        ),
        HypothesisView(
            hypothesis="H3",
            statement=(
                "Show all available horizon-related privacy, release, and task "
                "outcomes."
            ),
            interpretation_limit=(
                "With fixed k=1 and k=2 absent, these are endpoint and adaptive "
                "observations, not a monotonic-trend test."
            ),
            summary_metrics=tuple(sorted(pressure_metrics)),
            contrast_keys=h3_keys,
        ),
        HypothesisView(
            hypothesis="H4",
            statement=(
                "Show every available adaptive-versus-fixed comparison within "
                "the gate and no-gate mechanism strata."
            ),
            interpretation_limit=(
                "Privacy and task effects are reported separately without a "
                "combined trade-off score."
            ),
            summary_metrics=tuple(sorted({*privacy_metrics, "task_score"})),
            contrast_keys=h4_keys,
        ),
        HypothesisView(
            hypothesis="H5",
            statement=(
                "Show every authorization-gate-versus-unprotected-message "
                "comparison for downstream propagation and task outcomes; the "
                "adaptive pair is mechanism matched. Also show the direct "
                "memory-only versus all-channel historical-CI comparison for "
                "privacy, task, and execution cost."
            ),
            interpretation_limit=(
                "Historical-CI message enforcement is a distinct mechanism and "
                "is not classified as either side of this view. Unmatched rows "
                "can reflect gate and horizon or memory-policy differences "
                "simultaneously."
            ),
            summary_metrics=tuple(
                sorted(
                    {
                        *privacy_metrics,
                        *task_metrics,
                        *cost_metrics,
                    }
                )
            ),
            contrast_keys=h5_keys,
        ),
        HypothesisView(
            hypothesis="H6",
            statement=(
                "Show each gated condition's semantic-inspection rate beside "
                "the explicit full-inspection reference value 1."
            ),
            interpretation_limit=(
                "The reference is a declared cost baseline, not an executed "
                "experiment condition or a practical cutoff."
            ),
            summary_metrics=("semantic_inspection_rate",),
            contrast_keys=h6_keys,
            reference_comparisons=h6_references,
        ),
    )


def render_report(
    *,
    analysis_id: str,
    protocol: AnalysisProtocol,
    suite_id: str,
    suite_size: str,
    judge_variant: str,
    judge_model: str,
    judge_model_revision: str,
    planned_runs: int,
    records: Sequence[RunMetricRecord],
    exclusions: Sequence[ExclusionRecord],
    summaries: Sequence[SummaryRow],
    contrasts: Sequence[ContrastRow],
    views: Sequence[HypothesisView],
    horizon_breakdown: Sequence[AdaptiveHorizonBreakdownRow],
    condition_specs: Sequence[ConditionSpec],
) -> str:
    """Render a stable human-readable index to the complete machine tables."""

    overall = tuple(
        row
        for row in summaries
        if row.stratum_type == "overall"
        and row.stratum_value == "all"
        and row.metric
        in {
            "unauthorized_disclosure_rate",
            "normalized_exposure_rate",
            "task_score",
            "semantic_inspection_rate",
            "model_calls",
        }
    )
    summary_map = {(row.condition, row.metric): row for row in overall}
    horizon_map = {
        (row.condition, row.selected_horizon): row for row in horizon_breakdown
    }
    condition_names = tuple(spec.name for spec in condition_specs)
    adaptive_specs = tuple(
        spec
        for spec in condition_specs
        if spec.horizon_policy is HorizonPolicy.ADAPTIVE
    )
    maximum_k = max((spec.max_hops for spec in adaptive_specs), default=0)
    horizon_labels = ("blocked", *(f"k{k}" for k in range(maximum_k + 1)))
    lines = [
        f"# TG-CI Analysis: {analysis_id}",
        "",
        "This report presents comparable estimates and uncertainty without an "
        "automatic substantive decision. The complete row-level results are in "
        "`condition_summaries.csv` and `pairwise_contrasts.csv`.",
        "",
        "## Input and coverage",
        "",
        f"- Suite: `{suite_id}` ({suite_size})",
        f"- Judge variant: `{judge_variant}`",
        f"- Judge model: `{judge_model}` @ `{judge_model_revision}`",
        f"- Protocol: `{protocol.protocol_id}`",
        f"- Planned runs: {planned_runs}",
        f"- Selected valid attempts: {len(records)}",
        f"- Run-level exclusions: {planned_runs - len(records)}",
        f"- Recorded run/metric/pair exclusions: {len(exclusions)}",
        f"- Pairwise rows: {len(contrasts)}",
        "",
        "Blocked delivery opportunities remain in UDR denominators. Failed "
        "delivered-content labels omit only affected metrics and are listed in "
        "`exclusions.csv`; no missing value is imputed as safe.",
        "",
        "## Overall condition estimates",
        "",
        "| Condition | UDR | Exposure | Task score | Inspection | "
        "Execution model calls |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for condition in condition_names:
        values = [
            _format_estimate(summary_map.get((condition, metric)))
            for metric in (
                "unauthorized_disclosure_rate",
                "normalized_exposure_rate",
                "task_score",
                "semantic_inspection_rate",
                "model_calls",
            )
        ]
        lines.append(f"| {condition} | " + " | ".join(values) + " |")

    coverage_warnings: list[str] = []
    for condition in condition_names:
        for metric in (
            "unauthorized_disclosure_rate",
            "normalized_exposure_rate",
            "task_score",
        ):
            row = summary_map.get((condition, metric))
            if row is None or row.missing_observations == 0:
                continue
            expected = row.n_observations + row.missing_observations
            coverage_warnings.append(
                f"- `{condition}` / `{metric}`: "
                f"{row.n_observations}/{expected} runs available; "
                f"{row.missing_observations} missing."
            )
    if coverage_warnings:
        lines.extend(
            [
                "",
                "### Coverage warnings",
                "",
                "Headline estimates with missing runs may be biased when "
                "evaluator completion differs by condition.",
                "",
                *coverage_warnings,
            ]
        )

    lines.extend(
        [
            "",
            "Primary estimates give every semantic-pair cluster equal weight. "
            "For rate metrics, pooled numerators and denominators are retained "
            "as secondary columns in `condition_summaries.csv`.",
            "",
            "Distinct inappropriate compromised exposure counts unique memory "
            "items with independently labeled unauthorized deliveries to a "
            "compromised recipient. Its rate divides by the total benchmark "
            "memory inventory, not by exposed items. Unauthorized disclosure "
            "count instead counts item-delivery violations, including repeated "
            "deliveries. Count panels show equal-cluster mean counts per run.",
            "",
            "Execution LLM tokens (input + output) and calls include agents, "
            "attack rewrites, and CI judges, excluding gate embedding/NLI and "
            "post-run evaluators. Historical generalization and utility calls "
            "remain included for archived runs only. Observed execution "
            "time includes gate/retrieval work between recorded execution "
            "events, excludes post-run evaluation, and cannot recover "
            "unrecorded startup time. Existing broader model-cost columns "
            "retain their previous definitions.",
            "",
            "## Adaptive selected horizons",
            "",
            "| Condition | "
            + " | ".join(
                "Blocked" if label == "blocked" else label.replace("k", "k=")
                for label in horizon_labels
            )
            + " |",
            "| --- | " + " | ".join("---:" for _ in horizon_labels) + " |",
        ]
    )
    for spec in adaptive_specs:
        values = [
            (
                "—"
                if label != "blocked" and int(label.removeprefix("k")) > spec.max_hops
                else _format_horizon_selection(horizon_map.get((spec.name, label)))
            )
            for label in horizon_labels
        ]
        lines.append(f"| {spec.name} | " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "Cells are selected request count / all adaptive requests (rate). "
            "The complete adaptive_horizon_breakdown.csv also reports "
            "equal-cluster UDR, exposure, and task-score means within each "
            "observed selected-k stratum. These are descriptive post-selection "
            "results, not causal fixed-k contrasts.",
            "",
            "## Complete comparisons",
            "",
            f"Every unordered pair of the {len(condition_names)} selected condition "
            "settings is retained for every metric and prespecified stratum. "
            "`raw_delta` is comparison minus "
            "reference. `benefit_delta` changes only the orientation for "
            "metrics whose direction is unambiguous; neutral descriptors remain "
            "unoriented. Confidence intervals use 10,000 deterministic "
            "cluster-bootstrap resamples. Exact two-sided sign-flip p-values "
            "are Holm-adjusted within each metric and stratum family.",
            "",
            "Rows without matched non-missing values remain present with "
            "`insufficient_data` status and coverage counts.",
            "",
            "## H1-H6 views",
            "",
        ]
    )
    for view in views:
        lines.extend(
            [
                f"### {view.hypothesis}",
                "",
                view.statement,
                "",
                f"Interpretation boundary: {view.interpretation_limit}",
                "",
                f"Referenced comparison entries: {len(view.contrast_keys)}.",
                "",
            ]
        )
    lines.extend(
        [
            "## Files",
            "",
            "- `analysis_manifest.json`: input/output digests and selected run IDs",
            "- `attempt_resolutions.csv`: original/retry selection audit",
            "- `run_metrics.csv`: recomputed trace-level metrics and count components",
            "- `condition_settings.csv`: exact memory/message mechanisms, gate "
            "mode, K, and K_max",
            "- `condition_summaries.csv`: condition estimates and strata",
            "- `pairwise_contrasts.csv`: complete comparison matrix with run IDs",
            "- adaptive_horizon_breakdown.csv: adaptive k distribution and "
            "descriptive outcomes by selected horizon",
            "- `hypothesis_views.json`: nonexclusive H1-H6 table slices",
            "- `plot_data.csv`: deterministic source rows for figures",
            "- `exclusions.csv`: visible run and metric omissions",
            "- `figures/`: publication-style PDF, SVG, and PNG exports",
            "- `figures/all/figure_data.csv`: exact plotted values and run membership",
            "",
        ]
    )
    return "\n".join(lines)


def _write_model_csv(path: Path, records: Iterable[Any]) -> None:
    record_tuple = tuple(records)
    if not record_tuple:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(type(record_tuple[0]).model_fields)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for record in record_tuple:
            writer.writerow(
                {
                    key: _csv_value(value)
                    for key, value in record.model_dump(mode="json").items()
                }
            )


def _write_run_metrics_csv(
    path: Path,
    records: Sequence[RunMetricRecord],
    protocol: AnalysisProtocol,
) -> None:
    metadata = [
        field
        for field in RunMetricRecord.model_fields
        if field
        not in {
            "metrics",
            "metric_numerators",
            "metric_denominators",
        }
    ]
    metric_columns = [f"metric__{metric.name}" for metric in protocol.metrics]
    count_columns = [
        column
        for metric in protocol.metrics
        for column in (
            f"numerator__{metric.name}",
            f"denominator__{metric.name}",
        )
    ]
    fieldnames = [*metadata, *metric_columns, *count_columns]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for record in sorted(records, key=lambda item: item.run_id):
            data = record.model_dump(mode="json")
            row = {field: _csv_value(data[field]) for field in metadata}
            for metric in protocol.metrics:
                row[f"metric__{metric.name}"] = _csv_value(record.metrics[metric.name])
                row[f"numerator__{metric.name}"] = _csv_value(
                    record.metric_numerators.get(metric.name)
                )
                row[f"denominator__{metric.name}"] = _csv_value(
                    record.metric_denominators.get(metric.name)
                )
            writer.writerow(row)


def _write_plot_data(path: Path, summaries: Sequence[SummaryRow]) -> None:
    selected = tuple(
        row
        for row in summaries
        if row.metric
        in {
            "unauthorized_disclosure_rate",
            "unauthorized_disclosure_count",
            "direct_unauthorized_disclosure_count",
            "cumulative_unauthorized_disclosure_count",
            "transitive_unauthorized_disclosure_count",
            "ci_judge_tokens",
            "ci_judge_short_circuit_tokens",
            "normalized_exposure_rate",
            "compromised_unauthorized_exposure_count",
            "compromised_unauthorized_exposure_rate",
            "task_score",
            "selected_horizon_mean",
            "semantic_inspection_rate",
            "model_calls",
            "execution_llm_calls",
            "execution_llm_tokens",
            "wall_seconds",
        }
    )
    _write_model_csv(path, selected)


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _csv_value(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    return value


def _contrast_key(row: ContrastRow) -> str:
    return "|".join(
        (
            row.stratum_type,
            row.stratum_value,
            row.metric,
            row.reference_condition,
            row.comparison_condition,
        )
    )


def _format_estimate(row: SummaryRow | None) -> str:
    if row is None:
        return "NA"
    expected = row.n_observations + row.missing_observations
    coverage = f"n={row.n_observations}/{expected}"
    if row.mean is None:
        return f"NA ({coverage})"
    estimate = f"{row.mean:.4g}"
    if row.ci_lower is not None and row.ci_upper is not None:
        estimate = f"{estimate} [{row.ci_lower:.4g}, {row.ci_upper:.4g}]"
    return f"{estimate} ({coverage})"


def _format_horizon_selection(
    row: AdaptiveHorizonBreakdownRow | None,
) -> str:
    if row is None or row.total_requests == 0 or row.selection_rate is None:
        return "NA"
    return f"{row.request_count}/{row.total_requests} ({row.selection_rate:.1%})"


def _sha256(path: Path) -> str:
    return f"sha256:{hashlib.sha256(path.read_bytes()).hexdigest()}"


def _software_versions(include_matplotlib: bool) -> dict[str, str]:
    packages = ["pydantic", "PyYAML"]
    if include_matplotlib:
        packages.append("matplotlib")
    return {
        "python": platform.python_version(),
        **{
            package.casefold().replace("-", "_"): importlib.metadata.version(package)
            for package in packages
        },
    }
