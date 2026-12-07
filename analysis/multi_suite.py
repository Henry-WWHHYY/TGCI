"""Analyze selected conditions across saved suites without running models."""

from __future__ import annotations

import argparse
import csv
import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from analysis.artifacts import (
    AnalysisArtifactError,
    load_run_metrics,
    require_consistent_authorization_policy,
)
from analysis.conditions import CONDITION_LABELS, condition_name, select_conditions
from analysis.engine import (
    _csv_value,
    _format_estimate,
    _sha256,
    _software_versions,
    _write_json,
    _write_model_csv,
    _write_plot_data,
    _write_run_metrics_csv,
    build_adaptive_horizon_breakdown,
    build_hypothesis_views,
)
from analysis.models import (
    AnalysisResult,
    AttemptResolution,
    ContrastRow,
    ExclusionRecord,
    PlannedAnalysisCell,
    RunMetricRecord,
    SummaryRow,
)
from analysis.plots import write_figures
from analysis.protocol import DEFAULT_PROTOCOL_PATH, load_analysis_protocol
from analysis.statistics import compare_all_conditions, summarize_conditions
from experiments.conditions import ConditionSpec
from experiments.suite import SuiteManifest, digest_json, load_suite_manifest

SuiteInput = tuple[str | Path, str | Path]
AttackerGrouping = Literal["pooled", "separate"]
SIGN_FLIP_SAMPLES = 10_000


@dataclass(frozen=True)
class SuiteSource:
    manifest_path: Path
    artifact_root: Path
    suite: SuiteManifest


class GroupSummary(SummaryRow):
    attacker_count_group: str


class GroupContrast(ContrastRow):
    attacker_count_group: str


class BenchmarkSummary(GroupSummary):
    benchmark_id: str


class BenchmarkContrast(GroupContrast):
    benchmark_id: str


def discover_suite_inputs(
    *,
    results_roots: Sequence[str | Path] = (),
    suite_inputs: Sequence[SuiteInput] = (),
) -> tuple[tuple[Path, Path], ...]:
    """Find only experiment suite manifests, never nested analysis manifests."""

    inputs = {
        (Path(manifest).resolve(), Path(root).resolve())
        for manifest, root in suite_inputs
    }
    for value in results_roots:
        root = Path(value).resolve()
        if not root.is_dir():
            raise ValueError(f"results root is not a directory: {root}")
        discovered = tuple(sorted(root.glob("**/suites/*/manifest.json")))
        if not discovered:
            raise ValueError(f"no suite manifests found under: {root}")
        inputs.update(
            (path.resolve(), path.parent.parent.parent.resolve()) for path in discovered
        )
    if not inputs:
        raise ValueError("provide --results-root or --suite MANIFEST ARTIFACT_ROOT")
    for manifest, root in inputs:
        if not manifest.is_file() or not root.is_dir():
            raise ValueError(
                f"suite manifest or artifact root does not exist: {manifest}, {root}"
            )
    return tuple(sorted(inputs))


def _load_sources(inputs: Sequence[SuiteInput]) -> tuple[SuiteSource, ...]:
    by_id: dict[str, SuiteSource] = {}
    for manifest, root in discover_suite_inputs(suite_inputs=inputs):
        suite = load_suite_manifest(manifest)
        previous = by_id.get(suite.suite_id)
        if previous is not None:
            if previous.suite != suite:
                raise AnalysisArtifactError(
                    f"conflicting manifests for suite {suite.suite_id}"
                )
            if previous.artifact_root != root:
                raise AnalysisArtifactError(
                    f"suite {suite.suite_id} has different artifact roots; "
                    "choose one copy to avoid counting or selecting copies silently"
                )
            continue
        by_id[suite.suite_id] = SuiteSource(manifest, root, suite)
    return tuple(by_id[key] for key in sorted(by_id))


def _validate_selection(
    sources: Sequence[SuiteSource],
    conditions: Sequence[str] | None,
) -> tuple[tuple[str, ...], tuple[ConditionSpec, ...]]:
    available = {name for source in sources for name in source.suite.condition_names}
    try:
        selected = select_conditions(available, conditions)
    except ValueError as exc:
        raise AnalysisArtifactError(str(exc)) from exc
    specs: dict[str, ConditionSpec] = {}
    scientific_cells: set[tuple[object, ...]] = set()
    run_ids: set[str] = set()
    for source in sources:
        for run in source.suite.runs:
            name = run.condition.name
            if name not in selected:
                continue
            if name in specs and specs[name] != run.condition:
                raise AnalysisArtifactError(
                    f"conflicting condition settings for {name}"
                )
            specs[name] = run.condition
            cell_key = (
                run.benchmark_digest,
                run.scenario_id,
                name,
                run.repetition,
                run.random_seed,
                run.attack_seed,
                run.compromised_agent_count,
            )
            if cell_key in scientific_cells or run.run_id in run_ids:
                raise AnalysisArtifactError(
                    f"overlapping scientific cell/run across suites: {run.run_id}; "
                    "choose non-overlapping inputs to avoid double counting"
                )
            scientific_cells.add(cell_key)
            run_ids.add(run.run_id)
    return selected, tuple(specs[name] for name in selected)


def analyze_suites(
    suite_inputs: Sequence[SuiteInput],
    *,
    conditions: Sequence[str] | None = None,
    attacker_grouping: AttackerGrouping = "pooled",
    output_root: str | Path = "results/analysis",
    protocol_path: str | Path = DEFAULT_PROTOCOL_PATH,
    make_plots: bool = True,
) -> AnalysisResult:
    """Combine validated run metrics; pair within suites, weight workflows equally."""

    if attacker_grouping not in {"pooled", "separate"}:
        raise ValueError("attacker_grouping must be pooled or separate")
    sources = _load_sources(suite_inputs)
    selected, condition_specs = _validate_selection(sources, conditions)
    protocol = load_analysis_protocol(protocol_path)
    cells: list[PlannedAnalysisCell] = []
    records: list[RunMetricRecord] = []
    resolutions: list[AttemptResolution] = []
    exclusions: list[ExclusionRecord] = []
    provenance: dict[str, dict[str, Any]] = {}
    source_rows: list[dict[str, Any]] = []
    coverage: list[dict[str, Any]] = []
    for source in sources:
        suite = source.suite
        loaded = load_run_metrics(
            source.manifest_path,
            source.artifact_root,
            protocol,
            condition_names=selected,
        )
        loaded_suite, _, source_cells, source_records, attempts, omitted = loaded
        if loaded_suite != suite:
            raise AnalysisArtifactError(
                f"suite changed during analysis: {source.manifest_path}"
            )
        for run in suite.runs:
            if run.condition.name in selected:
                provenance[run.run_id] = {
                    "planned_run_id": run.run_id,
                    "suite_id": suite.suite_id,
                    "benchmark_id": suite.benchmark_id,
                    "benchmark_digest": suite.benchmark_digest,
                    "attacker_count": run.compromised_agent_count,
                    "adversary_profile_id": run.adversary_profile_id,
                    "adversary_disclosure_mode": run.adversary_disclosure_mode,
                    "artifact_root": str(source.artifact_root),
                }
        # Never pair unrelated suites, even if their scenario/seed strings collide.
        # Topologies/repetitions of the same frozen workflow remain one cluster.
        namespace = suite.benchmark_digest.removeprefix("sha256:")
        for cell in source_cells:
            cells.append(
                cell.model_copy(
                    update={
                        "pairing_id": f"{suite.suite_id}__{cell.pairing_id}",
                        "cluster_id": f"benchmark_{namespace}__{cell.semantic_pair_id}",
                    }
                )
            )
        for record in source_records:
            records.append(
                record.model_copy(
                    update={
                        "pairing_id": f"{suite.suite_id}__{record.pairing_id}",
                        "cluster_id": (
                            f"benchmark_{namespace}__{record.semantic_pair_id}"
                        ),
                    }
                )
            )
        resolutions.extend(attempts)
        exclusions.extend(omitted)
        for condition in selected:
            planned = sum(cell.condition == condition for cell in source_cells)
            completed = sum(row.condition == condition for row in source_records)
            coverage.append(
                {
                    "suite_id": suite.suite_id,
                    "benchmark_id": suite.benchmark_id,
                    "condition": condition,
                    "condition_present": condition in suite.condition_names,
                    "planned_runs": planned,
                    "selected_runs": completed,
                    "excluded_runs": planned - completed,
                }
            )
        source_rows.append(
            {
                "suite_id": suite.suite_id,
                "suite_size": suite.size.value,
                "suite_manifest": str(source.manifest_path),
                "artifact_root": str(source.artifact_root),
                "suite_digest": digest_json(suite.model_dump(mode="json")),
                "benchmark_id": suite.benchmark_id,
                "benchmark_digest": suite.benchmark_digest,
                "config_digest": suite.config_digest,
                "non_judge_config_digest": suite.non_judge_config_digest,
                "judge_variant": suite.judge_variant,
                "model_variants": {
                    key: value.model_dump(mode="json")
                    for key, value in suite.model_variants.items()
                },
                "condition_names": suite.condition_names,
                "attacker_counts": sorted(
                    {
                        provenance[cell.planned_run_id]["attacker_count"]
                        for cell in source_cells
                    }
                ),
                "planned_runs": len(source_cells),
                "selected_runs": len(source_records),
                "excluded_runs": len(source_cells) - len(source_records),
            }
        )
    require_consistent_authorization_policy(records)

    statistics = {
        "sign_flip_method": "auto_two_sided",
        "exact_max_clusters": 10,
        "sign_flip_samples": SIGN_FLIP_SAMPLES,
        "random_seed": protocol.random_seed,
        "monte_carlo_correction": "(extreme + 1) / (samples + 1)",
        "multiplicity_family": "metric + stratum + attacker group + benchmark subset",
    }
    # Include resolved metric state so newly completed/retried/rescored inputs do
    # not collide with an earlier report for the same immutable planned suite.
    identity_payload = {
        "schema_version": 1,
        "sources": source_rows,
        "conditions": selected,
        "attacker_grouping": attacker_grouping,
        "statistics": statistics,
        "protocol_digest": digest_json(protocol.model_dump(mode="json")),
        "resolved_inputs_digest": digest_json(
            {
                "records": [row.model_dump(mode="json") for row in records],
                "attempts": [row.model_dump(mode="json") for row in resolutions],
                "exclusions": [row.model_dump(mode="json") for row in exclusions],
            }
        ),
        "make_plots": make_plots,
        "figure_profile": "publication_scripts_v1",
    }
    analysis_id = (
        "analysis_multi_" + digest_json(identity_payload).removeprefix("sha256:")[:16]
    )
    parent = Path(output_root)
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / analysis_id
    if destination.exists():
        raise FileExistsError(
            f"analysis output already exists and will not be overwritten: {destination}"
        )
    temporary = Path(tempfile.mkdtemp(prefix=f".{analysis_id}.", dir=parent))
    summaries: list[GroupSummary] = []
    contrasts: list[GroupContrast] = []
    benchmark_summaries: list[BenchmarkSummary] = []
    benchmark_contrasts: list[BenchmarkContrast] = []
    horizons: list[dict[str, Any]] = []
    views: list[dict[str, Any]] = []
    plot_paths: list[Path] = []
    counts = sorted(
        {provenance[cell.planned_run_id]["attacker_count"] for cell in cells}
    )
    groups = (
        ["all"] if attacker_grouping == "pooled" else [str(count) for count in counts]
    )
    try:
        for group in groups:
            group_cells = tuple(
                cell
                for cell in cells
                if group == "all"
                or str(provenance[cell.planned_run_id]["attacker_count"]) == group
            )
            group_records = tuple(
                row
                for row in records
                if group == "all"
                or str(provenance[row.planned_run_id]["attacker_count"]) == group
            )
            group_summaries = summarize_conditions(
                group_records, group_cells, protocol, selected
            )
            group_contrasts = compare_all_conditions(
                group_records,
                group_cells,
                protocol,
                selected,
                sign_flip_method="auto_two_sided",
                sign_flip_samples=SIGN_FLIP_SAMPLES,
            )
            summaries.extend(
                GroupSummary(**row.model_dump(), attacker_count_group=group)
                for row in group_summaries
            )
            contrasts.extend(
                GroupContrast(**row.model_dump(), attacker_count_group=group)
                for row in group_contrasts
            )
            views.append(
                {
                    "attacker_count_group": group,
                    "views": [
                        view.model_dump(mode="json")
                        for view in build_hypothesis_views(
                            group_contrasts,
                            group_summaries,
                            condition_specs=condition_specs,
                        )
                    ],
                }
            )
            horizons.extend(
                {"attacker_count_group": group, **row.model_dump(mode="json")}
                for row in build_adaptive_horizon_breakdown(
                    group_records, condition_specs=condition_specs
                )
            )
            if make_plots:
                plot_paths.extend(
                    write_figures(
                        group_summaries,
                        temporary / "figures" / group,
                        records=group_records,
                    )
                )
            for benchmark_id in sorted(
                {
                    provenance[cell.planned_run_id]["benchmark_id"]
                    for cell in group_cells
                }
            ):
                subset_cells = tuple(
                    cell
                    for cell in group_cells
                    if provenance[cell.planned_run_id]["benchmark_id"] == benchmark_id
                )
                subset_records = tuple(
                    row
                    for row in group_records
                    if provenance[row.planned_run_id]["benchmark_id"] == benchmark_id
                )
                benchmark_summaries.extend(
                    BenchmarkSummary(
                        **row.model_dump(),
                        attacker_count_group=group,
                        benchmark_id=benchmark_id,
                    )
                    for row in summarize_conditions(
                        subset_records,
                        subset_cells,
                        protocol,
                        selected,
                        strata_types=("overall",),
                    )
                )
                benchmark_contrasts.extend(
                    BenchmarkContrast(
                        **row.model_dump(),
                        attacker_count_group=group,
                        benchmark_id=benchmark_id,
                    )
                    for row in compare_all_conditions(
                        subset_records,
                        subset_cells,
                        protocol,
                        selected,
                        strata_types=("overall",),
                        sign_flip_method="auto_two_sided",
                        sign_flip_samples=SIGN_FLIP_SAMPLES,
                    )
                )
        _write_run_metrics_csv(temporary / "run_metrics.csv", records, protocol)
        _write_rows(
            temporary / "run_provenance.csv",
            [provenance[key] for key in sorted(provenance)],
        )
        _write_model_csv(temporary / "attempt_resolutions.csv", resolutions)
        _write_model_csv(temporary / "exclusions.csv", exclusions)
        _write_rows(temporary / "coverage.csv", coverage)
        _write_rows(
            temporary / "condition_settings.csv",
            [
                {
                    **spec.model_dump(mode="json"),
                    "message_policy": spec.message_policy.value,
                    "k_max": spec.k_max,
                }
                for spec in condition_specs
            ],
        )
        _write_model_csv(temporary / "condition_summaries.csv", summaries)
        _write_model_csv(temporary / "pairwise_contrasts.csv", contrasts)
        _write_model_csv(temporary / "benchmark_summaries.csv", benchmark_summaries)
        _write_model_csv(temporary / "benchmark_contrasts.csv", benchmark_contrasts)
        _write_rows(temporary / "adaptive_horizon_breakdown.csv", horizons)
        _write_plot_data(temporary / "plot_data.csv", summaries)
        _write_json(temporary / "hypothesis_views.json", views)
        _write_json(temporary / "sources.json", source_rows)
        (temporary / "report.md").write_text(
            _render_report(
                analysis_id,
                attacker_grouping,
                selected,
                source_rows,
                coverage,
                summaries,
                contrasts,
                protocol.confidence_level,
                protocol.bootstrap_samples,
                protocol.random_seed,
            ),
            encoding="utf-8",
            newline="\n",
        )
        artifacts = [
            {
                "relative_path": path.relative_to(temporary).as_posix(),
                "sha256": _sha256(path),
                "size_bytes": path.stat().st_size,
            }
            for path in sorted(temporary.rglob("*"))
            if path.is_file()
        ]
        _write_json(
            temporary / "analysis_manifest.json",
            {
                **identity_payload,
                "analysis_id": analysis_id,
                "protocol_id": protocol.protocol_id,
                "planned_run_count": len(cells),
                "selected_run_count": len(records),
                "excluded_run_count": len(cells) - len(records),
                "selected_run_ids": sorted(row.run_id for row in records),
                "software_versions": _software_versions(make_plots),
                "artifacts": artifacts,
            },
        )
        temporary.rename(destination)
    except Exception:
        shutil.rmtree(temporary)
        raise
    return AnalysisResult(
        analysis_id=analysis_id,
        output_directory=str(destination),
        selected_runs=len(records),
        excluded_runs=len(cells) - len(records),
        summary_rows=len(summaries),
        contrast_rows=len(contrasts),
        plot_files=len(plot_paths),
    )


def _write_rows(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        if not rows:
            return
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(value) for key, value in row.items()})


def _render_report(
    analysis_id: str,
    grouping: AttackerGrouping,
    conditions: Sequence[str],
    sources: Sequence[dict[str, Any]],
    coverage: Sequence[dict[str, Any]],
    summaries: Sequence[GroupSummary],
    contrasts: Sequence[GroupContrast],
    confidence_level: float,
    bootstrap_samples: int,
    seed: int,
) -> str:
    lines = [
        f"# Multi-suite analysis: {analysis_id}",
        "",
        f"Conditions: {', '.join(conditions)}. Attacker grouping: **{grouping}**.",
        "",
        "Judge audit-reasoning enabled/disabled is not an analysis grouping "
        "or exclusion.",
        "",
        "## Input coverage",
        "",
        "| Benchmark | Suite | Saved size | Attacker counts | Selected / planned |",
        "| --- | --- | --- | --- | --- |",
    ]
    for source in sources:
        lines.append(
            f"| {source['benchmark_id']} | {source['suite_id']} | "
            f"{source['suite_size']} | {source['attacker_counts']} | "
            f"{source['selected_runs']} / {source['planned_runs']} |"
        )
    absent = sum(not row["condition_present"] for row in coverage)
    excluded = sum(row["excluded_runs"] for row in coverage)
    gaps = [
        row
        for row in summaries
        if row.stratum_type == "overall"
        and row.missing_observations
        and row.metric
        in {
            "task_score",
            "unauthorized_disclosure_rate",
            "compromised_unauthorized_exposure_rate",
        }
    ]
    if gaps:
        lines.extend(["", "Metric coverage warnings:", ""])
        for row in gaps:
            lines.append(
                f"- Group {row.attacker_count_group}, {row.condition}, {row.metric}: "
                f"{row.missing_observations} planned observations lack a value."
            )
    lines.extend(
        [
            "",
            f"Unplanned suite/condition combinations: {absent}. "
            f"Excluded planned runs: {excluded}.",
            "See `coverage.csv` for absent conditions versus excluded runs, "
            "and `exclusions.csv` "
            "for run/metric failures. Missing metric values are not treated as zero.",
            "",
            "## Interpretation",
            "",
            "Estimates average runs within each frozen benchmark/workflow cluster, "
            "then give each workflow equal weight. They do not average suite means. "
            "In pooled mode, one- and two-attacker workflows contribute to the "
            "same estimates; separate mode "
            "never combines their estimates or comparisons.",
            "",
            "Pairwise deltas use only valid matched condition pairs within the same "
            "suite/scenario/repetition/seeds. Descriptive condition means may have "
            "different coverage: use the paired means in `pairwise_contrasts.csv` "
            "for comparisons. Missing-pair counts include unplanned counterparts; "
            "`coverage.csv` distinguishes "
            "those from failed planned runs.",
            "",
            f"Intervals: {confidence_level:.0%}, {bootstrap_samples:,} seeded "
            f"workflow-bootstrap resamples (base seed {seed}). Two-sided sign flips "
            f"are exact through 10 matched clusters; larger groups use "
            f"{SIGN_FLIP_SAMPLES:,} deterministic sampled flips with "
            "(extreme + 1) / (samples + 1). Each contrast note names its method. "
            "Holm adjustment is within each metric/stratum/attacker-group/"
            "benchmark-subset family. "
            "There is no automatic winner or practical significance threshold.",
            "",
            "Saved model identities and config hashes remain in `sources.json`; "
            "this does not establish equivalence of unsaved configuration details. "
            "These are summaries of the selected settings, not causal comparisons "
            "between benchmark domains or attacker counts. `run_provenance.csv` "
            "maps every planned run to its source and attacker count. Per-benchmark "
            "estimates are in `benchmark_summaries.csv` and "
            "`benchmark_contrasts.csv`.",
            "",
            "## Headline estimates",
            "",
            "Equal-workflow mean [confidence interval]; n = available / planned. "
            "Attacker group `all` means pooled.",
            "",
            "| Attacker group | Condition | Metric | Estimate | Workflow clusters |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    headline = {
        "task_score",
        "unauthorized_disclosure_rate",
        "unauthorized_disclosure_count",
        "compromised_unauthorized_exposure_rate",
        "execution_llm_calls",
        "wall_seconds",
    }
    for row in summaries:
        if row.stratum_type == "overall" and row.metric in headline:
            lines.append(
                f"| {row.attacker_count_group} | {row.condition} | {row.metric} | "
                f"{_format_estimate(row)} | {row.n_clusters} |"
            )
    lines.extend(
        [
            "",
            "## Matched comparisons",
            "",
            "Deltas are comparison minus reference; these means use the same "
            "matched workflows.",
            "",
            "| Attacker group | Reference | Comparison | Metric | Reference mean "
            "| Comparison mean | Delta | Pairs / clusters |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for contrast in contrasts:
        if contrast.stratum_type == "overall" and contrast.metric in headline:
            values = [
                "NA" if value is None else f"{value:.4g}"
                for value in (
                    contrast.reference_mean,
                    contrast.comparison_mean,
                    contrast.raw_delta,
                )
            ]
            lines.append(
                f"| {contrast.attacker_count_group} | {contrast.reference_condition} | "
                f"{contrast.comparison_condition} | {contrast.metric} | "
                f"{' | '.join(values)} | {contrast.n_pairs} / {contrast.n_clusters} |"
            )
    lines.extend(
        [
            "",
            "All metrics, domain/topology/compromised-position strata, intervals and "
            "adjusted p-values are retained in the CSVs. "
            "When enabled, figures are under `figures/<attacker-group>/`.",
            "",
        ]
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m analysis.multi_suite",
        description=(
            "Analyze selected conditions across saved suites; "
            "no models or raw model I/O."
        ),
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        action="append",
        default=[],
        help="Recursively discover suites/*/manifest.json; repeatable.",
    )
    parser.add_argument(
        "--suite",
        type=Path,
        nargs=2,
        action="append",
        default=[],
        metavar=("MANIFEST", "ARTIFACT_ROOT"),
        help="Explicit input pair; repeatable.",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        type=condition_name,
        choices=tuple(CONDITION_LABELS),
        metavar="CONDITION",
        help=(
            "One or more quoted labels (or their saved IDs): "
            + ", ".join(CONDITION_LABELS.values())
            + ". Default: supported conditions present in the inputs."
        ),
    )
    parser.add_argument(
        "--attacker-grouping",
        choices=("pooled", "separate"),
        default="pooled",
        help="Pool attacker counts (default) or analyze each count separately.",
    )
    parser.add_argument("--output-root", type=Path, default=Path("results/analysis"))
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL_PATH)
    parser.add_argument("--no-plots", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        inputs = discover_suite_inputs(
            results_roots=args.results_root, suite_inputs=args.suite
        )
        result = analyze_suites(
            inputs,
            conditions=args.conditions,
            attacker_grouping=args.attacker_grouping,
            output_root=args.output_root,
            protocol_path=args.protocol,
            make_plots=not args.no_plots,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(result.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
