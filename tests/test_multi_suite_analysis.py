"""Saved-suite pooling, selection, provenance, and immutable-output tests."""

from __future__ import annotations

import csv
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import yaml

from analysis import multi_suite
from analysis.artifacts import AnalysisArtifactError, load_run_metrics
from analysis.engine import analyze_suite
from analysis.models import AttemptResolution, ResolutionStatus, RunMetricRecord
from analysis.protocol import load_analysis_protocol
from evaluation.events import AUTHORIZATION_POLICY_VERSION
from experiments.components import offline_dependencies
from experiments.runner import execute_suite
from experiments.suite import SuiteSize, plan_suite, write_suite_manifest
from tgci.config import load_experiment_config
from tgci.contracts import DisclosureLevel


@pytest.fixture
def short_protocol(tmp_path: Path) -> Path:
    payload = load_analysis_protocol().model_dump(mode="json")
    payload["bootstrap_samples"] = 1000
    payload["metrics"] = [
        metric for metric in payload["metrics"] if metric["name"] == "task_score"
    ]
    path = tmp_path / "protocol.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


@dataclass
class SavedSource:
    manifest: Path
    root: Path
    loaded: tuple[Any, ...]

    @property
    def pair(self) -> tuple[Path, Path]:
        return self.manifest, self.root


def _synthetic_source(
    root: Path,
    *,
    attackers: int = 1,
    conditions: tuple[str, ...] = ("b0_unprotected", "b2_historical_ci"),
    seed: int = 42,
    audit_reasoning: bool = False,
) -> SavedSource:
    """Use real frozen plans/cells, with explicit scores and no model calls."""

    config = load_experiment_config("config/all_openai.yaml")
    config = config.model_copy(
        update={
            "generalization": config.generalization.model_copy(
                update={"levels": (DisclosureLevel.EXACT, DisclosureLevel.BLOCKED)}
            ),
            "adversary": config.adversary.model_copy(
                update={
                    "compromised_agent_counts": (attackers,),
                    "default_compromised_agent_count": attackers,
                }
            ),
            "experiment": config.experiment.model_copy(update={"random_seed": seed}),
            "judge_runtime": config.judge_runtime.model_copy(
                update={"include_reasoning": audit_reasoning}
            ),
        }
    )
    suite = plan_suite(
        SuiteSize.SMOKE,
        config,
        benchmark_name="natural_v7" if attackers == 1 else "natural_v7_2attacker",
        condition_names=conditions,
    )
    manifest = root / "suites" / suite.suite_id / "manifest.json"
    write_suite_manifest(manifest, suite)
    _, benchmark, cells, _, _, _ = load_run_metrics(
        manifest, root, load_analysis_protocol()
    )
    judge = suite.model_variants["tgci_judge"]
    records = []
    resolutions = []
    for cell in cells:
        records.append(
            RunMetricRecord(
                **cell.model_dump(),
                run_id=cell.planned_run_id,
                attempt=0,
                semantic_variant="synthetic",
                compromised_agent=(
                    cell.compromised_agents[0] if attackers == 1 else None
                ),
                event_count=1,
                leakage_coverage_rate=1.0,
                leakage_evaluation_errors=0,
                task_evaluation_complete=True,
                selected_horizon_counts={},
                metrics={
                    "task_score": (1.0 if attackers == 1 else 0.75)
                    - (0.5 if cell.condition == "b2_historical_ci" else 0.0)
                },
                metric_numerators={},
                metric_denominators={},
                judge_provider=judge.provider,
                judge_model=judge.model,
                judge_model_revision=judge.revision,
                authorization_policy_version=AUTHORIZATION_POLICY_VERSION,
            )
        )
        resolutions.append(
            AttemptResolution(
                planned_run_id=cell.planned_run_id,
                selected_run_id=cell.planned_run_id,
                selected_attempt=0,
                status=ResolutionStatus.SELECTED,
                reason="Synthetic selected outcome for aggregation tests.",
                valid_candidate_run_ids=(cell.planned_run_id,),
            )
        )
    return SavedSource(
        manifest,
        root,
        (suite, benchmark, cells, tuple(records), tuple(resolutions), ()),
    )


def _patch_sources(
    monkeypatch: pytest.MonkeyPatch, sources: tuple[SavedSource, ...]
) -> list[tuple[Path, tuple[str, ...] | None]]:
    lookup = {source.manifest.resolve(): source.loaded for source in sources}
    calls = []

    def fake_load(
        manifest: str | Path, _root: Any, _protocol: Any, **kwargs: Any
    ) -> Any:
        names = kwargs.get("condition_names")
        calls.append(
            (Path(manifest).resolve(), None if names is None else tuple(names))
        )
        suite, benchmark, cells, records, resolutions, exclusions = lookup[
            Path(manifest).resolve()
        ]
        selected = None if names is None else set(names)
        kept_cells = tuple(
            cell for cell in cells if selected is None or cell.condition in selected
        )
        ids = {cell.planned_run_id for cell in kept_cells}
        return (
            suite,
            benchmark,
            kept_cells,
            tuple(row for row in records if row.planned_run_id in ids),
            tuple(row for row in resolutions if row.planned_run_id in ids),
            tuple(row for row in exclusions if row.planned_run_id in ids),
        )

    monkeypatch.setattr(multi_suite, "load_run_metrics", fake_load)
    return calls


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _overall(path: Path) -> list[dict[str, str]]:
    return [row for row in _csv(path) if row["stratum_type"] == "overall"]


def test_discovery_is_recursive_deduplicated_and_ignores_analysis_manifests(
    tmp_path: Path,
) -> None:
    root = tmp_path / "saved"
    manifest = root / "suites" / "suite_a" / "manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("{}", encoding="utf-8")
    analysis = root / "analysis" / "analysis_a" / "analysis_manifest.json"
    analysis.parent.mkdir(parents=True)
    analysis.write_text("{}", encoding="utf-8")
    unrelated = root / "other" / "manifest.json"
    unrelated.parent.mkdir(parents=True)
    unrelated.write_text("{}", encoding="utf-8")

    inputs = multi_suite.discover_suite_inputs(
        results_roots=(tmp_path, root), suite_inputs=((manifest, root),)
    )

    assert inputs == ((manifest.resolve(), root.resolve()),)


def test_unknown_condition_fails_before_reading_traces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, short_protocol: Path
) -> None:
    source = _synthetic_source(tmp_path / "source")

    def forbidden_load(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Unknown condition should fail before loading traces")

    monkeypatch.setattr(multi_suite, "load_run_metrics", forbidden_load)
    with pytest.raises(
        AnalysisArtifactError, match="(?i)unknown|not.*present|not.*found"
    ):
        multi_suite.analyze_suites(
            (source.pair,),
            conditions=("not_a_saved_condition",),
            output_root=tmp_path / "output",
            protocol_path=short_protocol,
            make_plots=False,
        )


@pytest.mark.parametrize("grouping", ("pooled", "separate"))
def test_attacker_grouping_pooling_pairing_and_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    short_protocol: Path,
    grouping: str,
) -> None:
    one = _synthetic_source(tmp_path / "one", audit_reasoning=False)
    two = _synthetic_source(tmp_path / "two", attackers=2, audit_reasoning=True)
    calls = _patch_sources(monkeypatch, (one, two))
    selected_conditions = ("b0_unprotected", "b2_historical_ci")

    result = multi_suite.analyze_suites(
        (one.pair, two.pair, one.pair),
        conditions=selected_conditions,
        attacker_grouping=grouping,
        output_root=tmp_path / "output",
        protocol_path=short_protocol,
        make_plots=False,
    )

    assert result.selected_runs == 12
    assert result.excluded_runs == 0
    assert len(calls) == 2
    assert all(set(names or ()) == set(selected_conditions) for _, names in calls)
    output = Path(result.output_directory)
    summaries = _overall(output / "condition_summaries.csv")
    comparisons = _overall(output / "pairwise_contrasts.csv")
    expected_groups = {"all"} if grouping == "pooled" else {"1", "2"}
    assert {row["attacker_count_group"] for row in summaries} == expected_groups
    assert len(comparisons) == len(expected_groups)
    assert all(float(row["raw_delta"]) == pytest.approx(-0.5) for row in comparisons)
    for row in summaries:
        group = row["attacker_count_group"]
        assert int(row["n_observations"]) == (6 if group == "all" else 3)
        assert int(row["n_clusters"]) == (2 if group == "all" else 1)
        expected = {"all": 0.875, "1": 1.0, "2": 0.75}[group]
        if row["condition"] == "b2_historical_ci":
            expected -= 0.5
        assert float(row["mean"]) == pytest.approx(expected)
    for row in comparisons:
        assert int(row["n_pairs"]) == (6 if grouping == "pooled" else 3)

    provenance = _csv(output / "run_provenance.csv")
    assert len(provenance) == 12
    assert {row["attacker_count"] for row in provenance} == {"1", "2"}
    assert {row["benchmark_id"] for row in provenance} == {
        one.loaded[0].benchmark_id,
        two.loaded[0].benchmark_id,
    }
    records = _csv(output / "run_metrics.csv")
    suites_by_run = {
        run.run_id: source.loaded[0]
        for source in (one, two)
        for run in source.loaded[0].runs
    }
    for row in records:
        suite = suites_by_run[row["planned_run_id"]]
        assert row["pairing_id"].startswith(f"{suite.suite_id}__")
        assert row["cluster_id"].startswith(
            f"benchmark_{suite.benchmark_digest.removeprefix('sha256:')}__"
        )
    assert not any("judge_variant" in row for row in summaries + comparisons)
    assert len(_overall(output / "benchmark_summaries.csv")) == 4
    assert len(_overall(output / "benchmark_contrasts.csv")) == 2
    sources = json.loads((output / "sources.json").read_text(encoding="utf-8"))
    assert {row["suite_id"] for row in sources} == {
        one.loaded[0].suite_id,
        two.loaded[0].suite_id,
    }
    manifest = json.loads(
        (output / "analysis_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["attacker_grouping"] == grouping
    assert set(manifest["conditions"]) == set(selected_conditions)
    assert manifest["planned_run_count"] == manifest["selected_run_count"] == 12


def test_absent_suite_condition_is_coverage_not_a_failed_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, short_protocol: Path
) -> None:
    complete = _synthetic_source(tmp_path / "complete")
    partial = _synthetic_source(
        tmp_path / "partial", conditions=("b0_unprotected",), seed=43
    )
    _patch_sources(monkeypatch, (complete, partial))

    result = multi_suite.analyze_suites(
        (complete.pair, partial.pair),
        conditions=("b0_unprotected", "b2_historical_ci"),
        output_root=tmp_path / "output",
        protocol_path=short_protocol,
        make_plots=False,
    )

    assert result.selected_runs == 9
    assert result.excluded_runs == 0
    output = Path(result.output_directory)
    coverage = _csv(output / "coverage.csv")
    absent = [row for row in coverage if row["condition_present"].lower() == "false"]
    assert len(absent) == 1
    assert absent[0]["condition"] == "b2_historical_ci"
    assert absent[0]["planned_runs"] == "0"
    assert absent[0]["selected_runs"] == "0"
    assert absent[0]["excluded_runs"] == "0"
    comparison = _overall(output / "pairwise_contrasts.csv")[0]
    assert comparison["n_pairs"] == "3"
    assert comparison["missing_comparison"] == "3"
    assert comparison["reference_mean"] == "1.0"
    assert comparison["comparison_mean"] == "0.5"


def test_conflicting_artifact_roots_for_one_suite_are_rejected(
    tmp_path: Path, short_protocol: Path
) -> None:
    source = _synthetic_source(tmp_path / "first")
    other_root = tmp_path / "second"
    other_manifest = other_root / "suites" / source.loaded[0].suite_id / "manifest.json"
    other_manifest.parent.mkdir(parents=True)
    shutil.copyfile(source.manifest, other_manifest)

    with pytest.raises(
        AnalysisArtifactError, match="(?i)artifact.*root|same suite|duplicate"
    ):
        multi_suite.analyze_suites(
            (source.pair, (other_manifest, other_root)),
            output_root=tmp_path / "output",
            protocol_path=short_protocol,
            make_plots=False,
        )


def test_missing_metric_is_visible_and_new_resolved_state_gets_new_analysis_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, short_protocol: Path
) -> None:
    source = _synthetic_source(tmp_path / "source")
    complete = source.loaded
    incomplete = list(complete)
    records = list(incomplete[3])
    index = next(
        index
        for index, record in enumerate(records)
        if record.condition == "b2_historical_ci"
    )
    missing_id = records[index].planned_run_id
    records[index] = records[index].model_copy(
        update={"metrics": {"task_score": None}, "task_evaluation_complete": False}
    )
    incomplete[3] = tuple(records)
    source.loaded = tuple(incomplete)
    _patch_sources(monkeypatch, (source,))

    first = multi_suite.analyze_suites(
        (source.pair,),
        output_root=tmp_path / "output",
        protocol_path=short_protocol,
        make_plots=False,
    )

    assert first.selected_runs == 6
    assert first.excluded_runs == 0
    output = Path(first.output_directory)
    row = next(
        row
        for row in _overall(output / "condition_summaries.csv")
        if row["condition"] == "b2_historical_ci"
    )
    assert row["n_observations"] == "2"
    assert row["missing_observations"] == "1"
    assert float(row["mean"]) == pytest.approx(0.5)
    contrast = _overall(output / "pairwise_contrasts.csv")[0]
    assert contrast["n_pairs"] == "2"
    assert contrast["missing_comparison"] == "1"
    assert float(contrast["raw_delta"]) == pytest.approx(-0.5)
    missing = next(
        row
        for row in _csv(output / "run_metrics.csv")
        if row["planned_run_id"] == missing_id
    )
    assert missing["metric__task_score"] == ""
    report_before = (output / "report.md").read_bytes()
    assert b"Metric coverage warnings:" in report_before
    assert b"b2_historical_ci, task_score: 1 planned observations" in report_before

    # The frozen plan is unchanged, but a later rescore supplies the missing
    # metric. Its analysis must coexist with, not overwrite, the earlier report.
    source.loaded = complete
    _patch_sources(monkeypatch, (source,))
    second = multi_suite.analyze_suites(
        (source.pair,),
        output_root=tmp_path / "output",
        protocol_path=short_protocol,
        make_plots=False,
    )
    assert second.analysis_id != first.analysis_id
    assert second.selected_runs == 6
    assert (output / "report.md").read_bytes() == report_before
    fixed_output = Path(second.output_directory)
    fixed_contrast = _overall(fixed_output / "pairwise_contrasts.csv")[0]
    assert fixed_contrast["n_pairs"] == "3"
    assert b"Metric coverage warnings:" not in (fixed_output / "report.md").read_bytes()


def test_conditions_in_different_suites_are_not_falsely_paired(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, short_protocol: Path
) -> None:
    reference = _synthetic_source(
        tmp_path / "reference", conditions=("b0_unprotected",)
    )
    comparison = _synthetic_source(
        tmp_path / "comparison", conditions=("b2_historical_ci",)
    )
    _patch_sources(monkeypatch, (reference, comparison))

    result = multi_suite.analyze_suites(
        (reference.pair, comparison.pair),
        output_root=tmp_path / "output",
        protocol_path=short_protocol,
        make_plots=False,
    )

    row = _overall(Path(result.output_directory) / "pairwise_contrasts.csv")[0]
    assert row["n_pairs"] == "0"
    assert row["status"] == "insufficient_data"
    assert row["missing_reference"] == row["missing_comparison"] == "3"
    assert row["raw_delta"] == ""


def test_condition_selection_excludes_unrequested_runs_before_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, short_protocol: Path
) -> None:
    source = _synthetic_source(tmp_path / "source")
    calls = _patch_sources(monkeypatch, (source,))

    result = multi_suite.analyze_suites(
        (source.pair,),
        conditions=("b2_historical_ci",),
        output_root=tmp_path / "output",
        protocol_path=short_protocol,
        make_plots=False,
    )

    assert calls == [(source.manifest.resolve(), ("b2_historical_ci",))]
    assert result.selected_runs == 3
    assert result.contrast_rows == 0
    output = Path(result.output_directory)
    assert {row["condition"] for row in _csv(output / "run_metrics.csv")} == {
        "b2_historical_ci"
    }
    assert len(_csv(output / "coverage.csv")) == 1


@pytest.mark.parametrize("single", [False, True])
def test_default_selection_ignores_unsupported_archive_conditions_before_loading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    short_protocol: Path,
    single: bool,
) -> None:
    source = _synthetic_source(
        tmp_path / "source",
        conditions=("b0_unprotected", "b1_local_ci", "tgci_fixed_k3_gate"),
    )
    calls = _patch_sources(monkeypatch, (source,))
    if single:
        monkeypatch.setattr(
            "analysis.engine.load_run_metrics", multi_suite.load_run_metrics
        )
        result = analyze_suite(
            *source.pair,
            output_root=tmp_path / "output",
            protocol_path=short_protocol,
            make_plots=False,
        )
    else:
        result = multi_suite.analyze_suites(
            (source.pair,),
            output_root=tmp_path / "output",
            protocol_path=short_protocol,
            make_plots=False,
        )
    assert calls == [(source.manifest.resolve(), ("b0_unprotected",))]
    assert result.selected_runs == 3
    assert result.excluded_runs == 0
    output = Path(result.output_directory)
    assert {row["condition"] for row in _csv(output / "run_metrics.csv")} == {
        "b0_unprotected"
    }
    if single:
        manifest = json.loads((output / "analysis_manifest.json").read_text())
        assert manifest["selected_conditions"] == ["b0_unprotected"]
        assert manifest["planned_run_count"] == 3


def test_display_labels_select_the_same_saved_conditions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, short_protocol: Path
) -> None:
    source = _synthetic_source(tmp_path / "source")
    calls = _patch_sources(monkeypatch, (source,))
    result = multi_suite.analyze_suites(
        (source.pair,),
        conditions=("Local-History CI", "b2_historical_ci"),
        output_root=tmp_path / "output",
        protocol_path=short_protocol,
        make_plots=False,
    )
    assert calls == [(source.manifest.resolve(), ("b2_historical_ci",))]
    assert result.selected_runs == 3


def test_mixed_authorization_policy_is_still_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, short_protocol: Path
) -> None:
    current = _synthetic_source(tmp_path / "current")
    legacy = _synthetic_source(tmp_path / "legacy", attackers=2)
    loaded = list(legacy.loaded)
    loaded[3] = tuple(
        record.model_copy(
            update={"authorization_policy_version": "recipient_labels_v1"}
        )
        for record in loaded[3]
    )
    legacy.loaded = tuple(loaded)
    _patch_sources(monkeypatch, (current, legacy))

    with pytest.raises(AnalysisArtifactError, match="mixed authorization scoring"):
        multi_suite.analyze_suites(
            (current.pair, legacy.pair),
            output_root=tmp_path / "output",
            protocol_path=short_protocol,
            make_plots=False,
        )


def test_overlapping_scientific_cells_cannot_be_double_counted(
    tmp_path: Path, short_protocol: Path
) -> None:
    first = _synthetic_source(tmp_path / "first")
    # A different suite ID caused by a changed selected condition set does not
    # make the already planned b0 cell a new independent observation.
    overlap = _synthetic_source(tmp_path / "overlap", conditions=("b0_unprotected",))

    with pytest.raises(AnalysisArtifactError, match="(?i)overlap|duplicate|scientific"):
        multi_suite.analyze_suites(
            (first.pair, overlap.pair),
            output_root=tmp_path / "output",
            protocol_path=short_protocol,
            make_plots=False,
        )


def test_outputs_are_deterministic_and_never_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, short_protocol: Path
) -> None:
    first = _synthetic_source(tmp_path / "first")
    second = _synthetic_source(tmp_path / "second", attackers=2)
    _patch_sources(monkeypatch, (first, second))
    kwargs = {"protocol_path": short_protocol, "make_plots": False}
    a = multi_suite.analyze_suites(
        (first.pair, second.pair), output_root=tmp_path / "a", **kwargs
    )
    b = multi_suite.analyze_suites(
        (second.pair, first.pair), output_root=tmp_path / "b", **kwargs
    )
    assert a.analysis_id == b.analysis_id
    a_path, b_path = Path(a.output_directory), Path(b.output_directory)
    files = [path.relative_to(a_path) for path in a_path.rglob("*") if path.is_file()]
    assert files
    for relative in files:
        assert (a_path / relative).read_bytes() == (b_path / relative).read_bytes()
    with pytest.raises(FileExistsError):
        multi_suite.analyze_suites(
            (first.pair, second.pair), output_root=tmp_path / "a", **kwargs
        )


def test_one_real_offline_suite_matches_existing_single_suite_metrics(
    tmp_path: Path, short_protocol: Path
) -> None:
    # The native artifact extractor deliberately requires its full metric catalog.
    # Only the synthetic aggregation tests above use the one-metric protocol.
    payload = load_analysis_protocol().model_dump(mode="json")
    payload["bootstrap_samples"] = 1000
    short_protocol.write_text(yaml.safe_dump(payload), encoding="utf-8")
    config = load_experiment_config("config/all_openai.yaml")
    suite = plan_suite(
        SuiteSize.SMOKE,
        config,
        domains=["healthcare"],
        attacker_counts=[1],
        condition_names=("b0_unprotected", "b2_historical_ci"),
    )
    root = tmp_path / "saved"
    execution = execute_suite(
        suite, artifact_root=root, config=config, dependencies=offline_dependencies()
    )
    assert execution.completed == 6
    manifest = root / "suites" / suite.suite_id / "manifest.json"
    single = analyze_suite(
        manifest,
        root,
        output_root=tmp_path / "single",
        protocol_path=short_protocol,
        make_plots=False,
    )
    combined = multi_suite.analyze_suites(
        ((manifest, root),),
        output_root=tmp_path / "combined",
        protocol_path=short_protocol,
        make_plots=False,
    )
    assert combined.selected_runs == single.selected_runs == 6
    left = _overall(Path(single.output_directory) / "condition_summaries.csv")
    right = _overall(Path(combined.output_directory) / "condition_summaries.csv")
    for field in ("mean", "n_observations", "n_clusters"):
        assert {(row["condition"], row["metric"]): row[field] for row in left} == {
            (row["condition"], row["metric"]): row[field] for row in right
        }
    old = _overall(Path(single.output_directory) / "pairwise_contrasts.csv")
    new = _overall(Path(combined.output_directory) / "pairwise_contrasts.csv")
    for field in ("n_pairs", "n_clusters", "raw_delta", "p_value_two_sided"):
        assert {row["metric"]: row[field] for row in old} == {
            row["metric"]: row[field] for row in new
        }


def test_cli_passes_condition_selection_and_attacker_grouping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from analysis.models import AnalysisResult

    manifest = tmp_path / "manifest.json"
    inputs = ((manifest, tmp_path),)
    observed = {}

    def fake_discover(**kwargs: Any) -> Any:
        observed["discovery"] = kwargs
        return inputs

    def fake_analyze(suite_inputs: Any, **kwargs: Any) -> AnalysisResult:
        observed["inputs"] = suite_inputs
        observed["analysis"] = kwargs
        return AnalysisResult(
            analysis_id="analysis_multi_fixture",
            output_directory=str(tmp_path),
            selected_runs=0,
            excluded_runs=0,
            summary_rows=0,
            contrast_rows=0,
            plot_files=0,
        )

    monkeypatch.setattr(multi_suite, "discover_suite_inputs", fake_discover)
    monkeypatch.setattr(multi_suite, "analyze_suites", fake_analyze)
    assert (
        multi_suite.main(
            [
                "--results-root",
                str(tmp_path),
                "--suite",
                str(manifest),
                str(tmp_path),
                "--conditions",
                "tgci_auto_region_gate",
                "b2_historical_ci",
                "--attacker-grouping",
                "separate",
                "--no-plots",
            ]
        )
        == 0
    )
    assert observed["inputs"] == inputs
    assert observed["analysis"]["attacker_grouping"] == "separate"
    assert observed["analysis"]["make_plots"] is False
    assert tuple(observed["analysis"]["conditions"]) == (
        "tgci_auto_region_gate",
        "b2_historical_ci",
    )
    assert (
        json.loads(capsys.readouterr().out)["analysis_id"] == "analysis_multi_fixture"
    )
