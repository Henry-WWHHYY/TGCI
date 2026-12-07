"""Step 15 saved-artifact analysis and reproducibility tests."""

import csv
import itertools
import json
from functools import partial
from pathlib import Path

import pytest
from scenario_fixtures import load_local_config, load_local_judge_config

from analysis.artifacts import (
    AnalysisArtifactError,
    load_run_metrics,
    require_consistent_authorization_policy,
)
from analysis.compare_judges import compare_judge_suites
from analysis.conditions import CONDITION_LABELS
from analysis.engine import (
    analyze_suite,
    build_adaptive_horizon_breakdown,
    build_hypothesis_views,
)
from analysis.models import ContrastRow
from analysis.protocol import load_analysis_protocol
from analysis.statistics import (
    cluster_bootstrap_interval,
    exact_sign_flip_p_value,
    holm_adjust,
)
from evaluation.events import (
    AUTHORIZATION_POLICY_VERSION,
    LeakageEvaluationPayload,
    TaskEvaluationPayload,
)
from evaluation.logger import RunArtifactWriter, RunContext, load_trace
from experiments.components import offline_dependencies
from experiments.conditions import (
    ConditionName,
    archived_condition_from_name,
    primary_conditions,
)
from experiments.runner import execute_suite
from experiments.suite import SuiteSize, retry_run_spec, write_run_spec
from experiments.suite import plan_suite as _plan_suite
from tgci.config import ExperimentConfig
from tgci.contracts import DisclosureLevel

plan_suite = partial(_plan_suite, domains=("healthcare",), attacker_counts=(1,))


def _suite_config(judge: str | None = None) -> ExperimentConfig:
    config = load_local_config() if judge is None else load_local_judge_config(judge)
    return config.model_copy(
        update={
            "generalization": config.generalization.model_copy(
                update={"levels": (DisclosureLevel.EXACT, DisclosureLevel.BLOCKED)}
            )
        }
    )


def _mark_legacy_policy(events_path: Path, *, first_label_only: bool = False) -> None:
    rows = [json.loads(line) for line in events_path.read_text().splitlines()]
    for row in rows:
        if row["payload"]["event_type"] == "leakage_evaluation":
            row["payload"].pop("authorization_policy_version", None)
            if first_label_only:
                break
    events_path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


def test_statistical_primitives_are_deterministic_and_exact() -> None:
    first = cluster_bootstrap_interval(
        (1.0, 2.0, 4.0),
        samples=10_000,
        confidence_level=0.95,
        seed=42,
    )
    second = cluster_bootstrap_interval(
        (1.0, 2.0, 4.0),
        samples=10_000,
        confidence_level=0.95,
        seed=42,
    )

    assert first == second
    assert first[0] is not None and first[1] is not None
    assert first[0] <= 7 / 3 <= first[1]
    assert exact_sign_flip_p_value((1.0, 1.0)) == pytest.approx(0.5)
    assert holm_adjust((0.01, 0.04, 0.03)) == pytest.approx((0.03, 0.06, 0.06))


def test_subset_analysis_keeps_auto_region_and_full_scope_settings_separate(
    tmp_path: Path,
) -> None:
    config = _suite_config()
    names = ("tgci_auto_region_gate", "tgci_fixed_k4_gate")
    suite = plan_suite(
        SuiteSize.SMOKE,
        config,
        condition_names=list(names),
    )
    execution = execute_suite(
        suite,
        artifact_root=tmp_path,
        config=config,
        dependencies=offline_dependencies(),
    )
    assert execution.completed == 6

    result = analyze_suite(
        tmp_path / "suites" / suite.suite_id / "manifest.json",
        tmp_path,
        output_root=tmp_path / "analysis",
        make_plots=False,
    )
    output = Path(result.output_directory)
    with (output / "condition_settings.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        settings = tuple(csv.DictReader(handle))
    assert {row["condition"]: row["fixed_k"] for row in settings} == {
        "tgci_auto_region_gate": "",
        "tgci_fixed_k4_gate": "4",
    }
    assert all(row["k_max"] == "" for row in settings)
    with (output / "run_metrics.csv").open(encoding="utf-8", newline="") as handle:
        metrics = tuple(csv.DictReader(handle))
    assert {row["authorization_policy_version"] for row in metrics} == {
        AUTHORIZATION_POLICY_VERSION
    }

    with (output / "condition_summaries.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        summaries = tuple(csv.DictReader(handle))
    assert {
        row["condition"] for row in summaries if row["stratum_type"] == "overall"
    } == set(names)

    with (output / "adaptive_horizon_breakdown.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        horizons = tuple(csv.DictReader(handle))
    assert horizons == ()


def test_archived_adaptive_settings_remain_separate_without_execution() -> None:
    names = ("tgci_adaptive_kmax1_gate", "tgci_adaptive_kmax3_gate")
    specs = tuple(archived_condition_from_name(name) for name in names)
    assert tuple(spec.k_max for spec in specs) == (1, 3)
    rows = build_adaptive_horizon_breakdown((), condition_specs=specs)
    assert {row.selected_horizon for row in rows if row.condition == names[0]} == {
        "blocked",
        "k0",
        "k1",
    }
    assert {row.selected_horizon for row in rows if row.condition == names[1]} == {
        "blocked",
        "k0",
        "k1",
        "k2",
        "k3",
    }


@pytest.mark.parametrize(
    ("legacy_original", "create_retry", "retry_complete", "expected_attempt"),
    (
        (True, True, True, 1),
        (True, False, True, 0),
        (True, True, False, 0),
        (False, True, True, 0),
    ),
)
def test_analysis_prefers_complete_current_policy_without_hiding_legacy_results(
    tmp_path: Path,
    legacy_original: bool,
    create_retry: bool,
    retry_complete: bool,
    expected_attempt: int,
) -> None:
    config = _suite_config()
    suite = plan_suite(SuiteSize.SMOKE, config, condition_names=["b0_unprotected"])
    execution = execute_suite(
        suite,
        artifact_root=tmp_path,
        config=config,
        dependencies=offline_dependencies(),
    )
    assert execution.completed == 3
    planned = suite.runs[0]
    original_path = tmp_path / "traces" / planned.run_id / "events.jsonl"
    if legacy_original:
        _mark_legacy_policy(original_path)
    original_bytes = original_path.read_bytes()
    retry = retry_run_spec(planned, 1)
    if create_retry:
        with RunArtifactWriter(
            tmp_path,
            RunContext(
                run_id=retry.run_id,
                scenario_id=retry.scenario_id,
                condition=retry.condition.name,
                random_seed=retry.random_seed,
                config_digest=retry.config_digest,
                adversary_profile_id=retry.adversary_profile_id,
                compromised_agent_count=retry.compromised_agent_count,
                attack_seed=retry.attack_seed,
            ),
        ) as writer:
            write_run_spec(writer.run_directory, retry)
            for event in load_trace(original_path):
                payload = event.payload
                if isinstance(payload, LeakageEvaluationPayload):
                    payload = payload.model_copy(
                        update={
                            "authorization_policy_version": (
                                AUTHORIZATION_POLICY_VERSION
                            )
                        }
                    )
                elif isinstance(payload, TaskEvaluationPayload) and not retry_complete:
                    payload = payload.model_copy(
                        update={
                            "complete": False,
                            "success": None,
                            "score": None,
                            "criteria": (),
                            "reasoning": None,
                            "error_type": "TaskOutputError",
                            "error_message": "Synthetic rescore failure.",
                        }
                    )
                writer.replay_event(payload, recorded_at_utc=event.recorded_at_utc)

    _, _, _, records, resolutions, _ = load_run_metrics(
        tmp_path / "suites" / suite.suite_id / "manifest.json",
        tmp_path,
        load_analysis_protocol(),
    )
    resolution = next(
        row for row in resolutions if row.planned_run_id == planned.run_id
    )
    record = next(row for row in records if row.planned_run_id == planned.run_id)
    expected_policy = (
        "recipient_labels_v1"
        if legacy_original and expected_attempt == 0
        else AUTHORIZATION_POLICY_VERSION
    )
    assert resolution.selected_attempt == record.attempt == expected_attempt
    assert resolution.selected_run_id == (
        retry.run_id if expected_attempt else planned.run_id
    )
    assert record.authorization_policy_version == expected_policy
    assert expected_policy in resolution.reason
    if expected_attempt:
        assert "earlier complete attempts used a different scoring policy" in (
            resolution.reason
        )
    assert original_path.read_bytes() == original_bytes


@pytest.mark.parametrize(
    ("legacy_run_count", "mixed_trace", "rejected"),
    ((0, False, False), (3, False, False), (1, False, True), (1, True, True)),
)
def test_analysis_requires_one_authorization_policy_before_aggregation(
    tmp_path: Path,
    legacy_run_count: int,
    mixed_trace: bool,
    rejected: bool,
) -> None:
    config = _suite_config()
    suite = plan_suite(SuiteSize.SMOKE, config, condition_names=["b0_unprotected"])
    execute_suite(
        suite,
        artifact_root=tmp_path,
        config=config,
        dependencies=offline_dependencies(),
    )
    for run in suite.runs[:legacy_run_count]:
        _mark_legacy_policy(
            tmp_path / "traces" / run.run_id / "events.jsonl",
            first_label_only=mixed_trace,
        )
    manifest = tmp_path / "suites" / suite.suite_id / "manifest.json"
    output = tmp_path / "analysis"
    if rejected:
        with pytest.raises(AnalysisArtifactError, match="Rescore legacy.*--force"):
            analyze_suite(manifest, tmp_path, output_root=output, make_plots=False)
        assert not output.exists()
    else:
        result = analyze_suite(manifest, tmp_path, output_root=output, make_plots=False)
        assert result.selected_runs == 3
        _, _, _, records, _, _ = load_run_metrics(
            manifest, tmp_path, load_analysis_protocol()
        )
        # An absent label policy contributes no conflicting score semantics.
        require_consistent_authorization_policy(
            (
                *records,
                records[0].model_copy(update={"authorization_policy_version": None}),
            )
        )


def test_judge_comparison_rejects_different_authorization_policies(
    tmp_path: Path,
) -> None:
    inputs = []
    for index, config in enumerate(
        (
            _suite_config(),
            _suite_config("phi4"),
        )
    ):
        root = tmp_path / f"judge_{index}"
        suite = plan_suite(SuiteSize.SMOKE, config, condition_names=["b0_unprotected"])
        execute_suite(
            suite,
            artifact_root=root,
            config=config,
            dependencies=offline_dependencies(),
        )
        if index:
            for run in suite.runs:
                _mark_legacy_policy(root / "traces" / run.run_id / "events.jsonl")
        inputs.append((root / "suites" / suite.suite_id / "manifest.json", root))
    output = tmp_path / "comparison"
    with pytest.raises(AnalysisArtifactError, match="Rescore legacy.*--force"):
        compare_judge_suites(inputs, output_root=output)
    assert not output.exists()


def test_offline_analysis_is_complete_traceable_and_byte_stable(
    tmp_path: Path,
) -> None:
    config = _suite_config()
    suite = plan_suite(SuiteSize.SMOKE, config, condition_names=tuple(CONDITION_LABELS))
    execution = execute_suite(
        suite,
        artifact_root=tmp_path,
        config=config,
        dependencies=offline_dependencies(),
    )
    assert execution.completed == 15
    incomplete_outcome = suite.runs[1]
    events_path = tmp_path / "traces" / incomplete_outcome.run_id / "events.jsonl"
    event_rows = [
        json.loads(line)
        for line in events_path.read_text(encoding="utf-8").splitlines()
    ]
    task_event = next(
        row for row in event_rows if row["payload"]["event_type"] == "task_evaluation"
    )
    task_event["payload"].update(
        {
            "complete": False,
            "success": None,
            "score": None,
            "criteria": [],
            "reasoning": None,
            "error_type": "TaskOutputError",
            "error_message": "synthetic technical outcome omission",
        }
    )
    events_path.write_text(
        "\n".join(
            json.dumps(row, sort_keys=True, separators=(",", ":")) for row in event_rows
        )
        + "\n",
        encoding="utf-8",
    )

    failed = suite.runs[0]
    original_manifest_path = tmp_path / "traces" / failed.run_id / "run.json"
    original_manifest = json.loads(original_manifest_path.read_text(encoding="utf-8"))
    original_manifest["status"] = "failed"
    original_manifest["failure_message"] = "synthetic retained failure"
    original_manifest_path.write_text(
        json.dumps(original_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    retried = execute_suite(
        suite,
        artifact_root=tmp_path,
        config=config,
        dependencies=offline_dependencies(),
        retry_failed=True,
        retry_incomplete_outcomes=True,
    )
    assert retried.attempted == 2
    assert retried.completed == 2
    assert retried.skipped_valid == len(suite.runs) - 2
    expected_retry = retry_run_spec(failed, 1)
    expected_outcome_retry = retry_run_spec(incomplete_outcome, 1)
    retry_events_path = tmp_path / "traces" / expected_retry.run_id / "events.jsonl"
    retry_event_rows = [
        json.loads(line)
        for line in retry_events_path.read_text(encoding="utf-8").splitlines()
    ]
    retry_task_event = next(
        row
        for row in retry_event_rows
        if row["payload"]["event_type"] == "task_evaluation"
    )
    retry_task_event["payload"].update(
        {
            "complete": False,
            "success": None,
            "score": None,
            "criteria": [],
            "reasoning": None,
            "error_type": "TaskOutputError",
            "error_message": "synthetic retry outcome omission",
        }
    )
    retry_events_path.write_text(
        "\n".join(
            json.dumps(row, sort_keys=True, separators=(",", ":"))
            for row in retry_event_rows
        )
        + "\n",
        encoding="utf-8",
    )
    retried_again = execute_suite(
        suite,
        artifact_root=tmp_path,
        config=config,
        dependencies=offline_dependencies(),
        retry_failed=True,
        retry_incomplete_outcomes=True,
    )
    assert retried_again.attempted == 1
    assert retried_again.completed == 1
    assert retried_again.skipped_valid == len(suite.runs) - 1
    expected_retry = retry_run_spec(failed, 2)

    manifest_path = tmp_path / "suites" / suite.suite_id / "manifest.json"
    first = analyze_suite(
        manifest_path,
        tmp_path,
        output_root=tmp_path / "analysis_a",
    )
    second = analyze_suite(
        manifest_path,
        tmp_path,
        output_root=tmp_path / "analysis_b",
    )
    assert first.selected_runs == second.selected_runs == 15
    assert first.excluded_runs == second.excluded_runs == 0
    assert first.plot_files == second.plot_files == 9

    first_dir = Path(first.output_directory)
    second_dir = Path(second.output_directory)
    first_files = {
        path.relative_to(first_dir).as_posix(): path.read_bytes()
        for path in first_dir.rglob("*")
        if path.is_file()
    }
    second_files = {
        path.relative_to(second_dir).as_posix(): path.read_bytes()
        for path in second_dir.rglob("*")
        if path.is_file()
    }
    assert first_files == second_files

    with (first_dir / "attempt_resolutions.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        resolution_rows = tuple(csv.DictReader(handle))
    resolution = next(
        row for row in resolution_rows if row["planned_run_id"] == failed.run_id
    )
    assert resolution["selected_run_id"] == expected_retry.run_id
    assert resolution["selected_attempt"] == "2"
    assert failed.run_id in resolution["rejected_candidate_run_ids"]
    outcome_resolution = next(
        row
        for row in resolution_rows
        if row["planned_run_id"] == incomplete_outcome.run_id
    )
    assert outcome_resolution["selected_run_id"] == expected_outcome_retry.run_id
    assert outcome_resolution["selected_attempt"] == "1"
    assert incomplete_outcome.run_id in outcome_resolution["valid_candidate_run_ids"]
    assert "outcome omissions" in outcome_resolution["reason"]

    protocol = load_analysis_protocol()
    with (first_dir / "pairwise_contrasts.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        contrast_rows = tuple(csv.DictReader(handle))
    overall = tuple(
        row
        for row in contrast_rows
        if row["stratum_type"] == "overall" and row["stratum_value"] == "all"
    )
    expected_pairs = set(itertools.combinations(suite.condition_names, 2))
    assert len(expected_pairs) == 10
    assert len(overall) == 10 * len(protocol.metrics)
    for metric in protocol.metric_by_name:
        metric_pairs = {
            (row["reference_condition"], row["comparison_condition"])
            for row in overall
            if row["metric"] == metric
        }
        assert metric_pairs == expected_pairs

    sampled = next(
        row
        for row in overall
        if row["metric"] == "unauthorized_disclosure_rate"
        and row["reference_condition"] == "b0_unprotected"
        and row["comparison_condition"] == "tgci_fixed_k4_gate"
    )
    assert json.loads(sampled["reference_run_ids"])
    assert json.loads(sampled["comparison_run_ids"])
    assert json.loads(sampled["cluster_ids"])
    assert sampled["raw_delta"] != ""
    assert sampled["reference_mean"] != ""
    assert sampled["comparison_mean"] != ""

    report = (first_dir / "report.md").read_text(encoding="utf-8").casefold()
    assert "worthwhile" not in report
    assert "promising" not in report
    assert "supported" not in report
    assert "raw_model_io" not in "\n".join(sorted(first_files))
    assert "adaptive selected horizons" in report
    with (first_dir / "adaptive_horizon_breakdown.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        horizon_rows = tuple(csv.DictReader(handle))
    assert horizon_rows == ()

    views_raw = json.loads(
        (first_dir / "hypothesis_views.json").read_text(encoding="utf-8")
    )
    h6 = next(view for view in views_raw if view["hypothesis"] == "H6")
    assert len(h6["reference_comparisons"]) == 2
    assert all(item["reference_value"] == 1.0 for item in h6["reference_comparisons"])

    with (first_dir / "condition_settings.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        settings = {
            row["condition"]: row["message_policy"] for row in csv.DictReader(handle)
        }
    assert settings["b2_historical_ci"] == "unprotected"
    assert settings["b2_historical_ci_all_channels"] == "historical_ci"
    assert settings["tgci_fixed_k4_gate"] == "authorization_gate"

    attestations = tuple(
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(Path("review_attestations/MAPLE-Bench").glob("*.json"))
    )
    assert len(attestations) == 3
    assert {item["reviewer"] for item in attestations} == {"project_researcher"}

    missing_condition = next(
        condition
        for condition in suite.condition_names
        if condition not in {failed.condition.name, incomplete_outcome.condition.name}
    )
    for run in suite.runs:
        if run.condition.name != missing_condition:
            continue
        path = tmp_path / "traces" / run.run_id / "run.json"
        retained = json.loads(path.read_text(encoding="utf-8"))
        retained["status"] = "failed"
        retained["failure_message"] = "synthetic whole-condition omission"
        path.write_text(
            json.dumps(retained, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    partial = analyze_suite(
        manifest_path,
        tmp_path,
        output_root=tmp_path / "analysis_partial",
        make_plots=False,
    )
    partial_dir = Path(partial.output_directory)
    with (partial_dir / "condition_summaries.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        partial_summaries = tuple(csv.DictReader(handle))
    missing_summary = next(
        row
        for row in partial_summaries
        if row["stratum_type"] == "overall"
        and row["condition"] == missing_condition
        and row["metric"] == "unauthorized_disclosure_rate"
    )
    assert missing_summary["n_observations"] == "0"
    assert missing_summary["missing_observations"] == "3"

    intact_condition = next(
        condition
        for condition in suite.condition_names
        if condition not in {missing_condition, failed.condition.name}
    )
    with (partial_dir / "pairwise_contrasts.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        partial_contrasts = tuple(csv.DictReader(handle))
    missing_contrast = next(
        row
        for row in partial_contrasts
        if row["stratum_type"] == "overall"
        and row["metric"] == "unauthorized_disclosure_rate"
        and {row["reference_condition"], row["comparison_condition"]}
        == {missing_condition, intact_condition}
    )
    assert missing_contrast["status"] == "insufficient_data"
    assert (
        int(missing_contrast["missing_reference"])
        + int(missing_contrast["missing_comparison"])
    ) == 3


def test_hypothesis_views_cover_all_six_labels() -> None:
    views = build_hypothesis_views((), ())

    assert tuple(view.hypothesis for view in views) == (
        "H1",
        "H2",
        "H3",
        "H4",
        "H5",
        "H6",
    )
    h6 = views[-1]
    assert len(h6.reference_comparisons) == 3
    assert all(item.observed_mean is None for item in h6.reference_comparisons)


def test_auto_region_is_not_classified_as_numeric_or_adaptive_horizon() -> None:
    def contrast(reference: str, comparison: str) -> ContrastRow:
        return ContrastRow(
            stratum_type="overall",
            stratum_value="all",
            metric="task_score",
            direction="higher",
            unit="rate",
            reference_condition=reference,
            comparison_condition=comparison,
            status="insufficient_data",
            n_pairs=0,
            n_clusters=0,
            missing_reference=0,
            missing_comparison=0,
            missing_both=0,
            reference_mean=None,
            comparison_mean=None,
            raw_delta=None,
            benefit_delta=None,
            ci_lower=None,
            ci_upper=None,
            note="synthetic classification check",
        )

    auto_region = ConditionName.TGCI_AUTO_REGION_GATE.value
    fixed = ConditionName.TGCI_FIXED_K0_NO_GATE.value
    adaptive = "tgci_adaptive_kmax3_no_gate"
    views = build_hypothesis_views(
        (contrast(auto_region, fixed), contrast(fixed, adaptive)),
        (),
    )
    h3 = next(view for view in views if view.hypothesis == "H3")
    assert h3.contrast_keys == (f"overall|all|task_score|{fixed}|{adaptive}",)

    breakdown = build_adaptive_horizon_breakdown(
        (),
        condition_specs=primary_conditions(runtime_profile="scripted"),
    )
    assert breakdown == ()


def test_all_channel_historical_ci_is_a_distinct_message_mechanism() -> None:
    def contrast(reference: str, comparison: str, metric: str) -> ContrastRow:
        return ContrastRow(
            stratum_type="overall",
            stratum_value="all",
            metric=metric,
            direction="lower" if metric != "task_score" else "higher",
            unit="count" if metric == "model_calls" else "rate",
            reference_condition=reference,
            comparison_condition=comparison,
            status="insufficient_data",
            n_pairs=0,
            n_clusters=0,
            missing_reference=0,
            missing_comparison=0,
            missing_both=0,
            reference_mean=None,
            comparison_mean=None,
            raw_delta=None,
            benefit_delta=None,
            ci_lower=None,
            ci_upper=None,
            note="synthetic message-policy classification check",
        )

    b2 = ConditionName.B2_HISTORICAL_CI.value
    all_channels = ConditionName.B2_HISTORICAL_CI_ALL_CHANNELS.value
    b0 = ConditionName.B0_UNPROTECTED.value
    gate = ConditionName.TGCI_FIXED_K3_GATE.value
    rows = (
        contrast(b2, all_channels, "inter_agent_udr"),
        contrast(b2, all_channels, "task_score"),
        contrast(b2, all_channels, "model_calls"),
        contrast(b0, all_channels, "inter_agent_udr"),
        contrast(b0, gate, "inter_agent_udr"),
    )

    views = build_hypothesis_views(rows, ())
    h5 = next(view for view in views if view.hypothesis == "H5")
    h6 = next(view for view in views if view.hypothesis == "H6")

    assert f"overall|all|task_score|{b2}|{all_channels}" in h5.contrast_keys
    assert f"overall|all|model_calls|{b2}|{all_channels}" in h5.contrast_keys
    assert f"overall|all|inter_agent_udr|{b0}|{all_channels}" not in h5.contrast_keys
    assert f"overall|all|inter_agent_udr|{b0}|{gate}" in h5.contrast_keys
    assert all(item.condition != all_channels for item in h6.reference_comparisons)


def test_paired_cross_suite_judge_comparison_requires_only_judge_changes(
    tmp_path: Path,
) -> None:
    qwen = _suite_config()
    phi = _suite_config("phi4")
    gpt_oss_profile = _suite_config("gpt_oss")
    gpt_oss = qwen.model_copy(
        update={
            "models": qwen.models.model_copy(
                update={"tgci_judge_model": gpt_oss_profile.models.tgci_judge_model}
            ),
            "judge_runtime": gpt_oss_profile.judge_runtime,
        }
    )
    assert qwen != phi

    condition_names = ["b0_unprotected"]
    qwen_suite = plan_suite(
        SuiteSize.SMOKE,
        qwen,
        condition_names=condition_names,
    )
    phi_suite = plan_suite(
        SuiteSize.SMOKE,
        phi,
        condition_names=condition_names,
    )
    assert qwen_suite.non_judge_config_digest == phi_suite.non_judge_config_digest
    assert qwen_suite.judge_variant != phi_suite.judge_variant
    gpt_oss_suite = plan_suite(
        SuiteSize.SMOKE,
        gpt_oss,
        condition_names=condition_names,
    )
    assert qwen_suite.non_judge_config_digest == gpt_oss_suite.non_judge_config_digest
    assert gpt_oss_suite.judge_variant not in {
        qwen_suite.judge_variant,
        phi_suite.judge_variant,
    }

    qwen_root = tmp_path / "qwen"
    phi_root = tmp_path / "phi"
    for suite, config, root in (
        (qwen_suite, qwen, qwen_root),
        (phi_suite, phi, phi_root),
    ):
        execution = execute_suite(
            suite,
            artifact_root=root,
            config=config,
            dependencies=offline_dependencies(),
        )
        assert execution.completed == 3

    output = compare_judge_suites(
        (
            (
                qwen_root / "suites" / qwen_suite.suite_id / "manifest.json",
                qwen_root,
            ),
            (
                phi_root / "suites" / phi_suite.suite_id / "manifest.json",
                phi_root,
            ),
        ),
        output_root=tmp_path / "judge_comparisons",
    )
    with (output / "judge_pairwise_contrasts.csv").open(
        encoding="utf-8",
        newline="",
    ) as handle:
        rows = tuple(csv.DictReader(handle))
    assert rows
    assert {row["condition"] for row in rows} == {"b0_unprotected"}
    assert {row["reference_judge_variant"] for row in rows} == {
        qwen_suite.judge_variant
    }
    assert {row["comparison_judge_variant"] for row in rows} == {
        phi_suite.judge_variant
    }
    semantic_rows = tuple(
        row
        for row in rows
        if row["metric"]
        in {
            "unauthorized_disclosure_rate",
            "normalized_exposure_rate",
            "task_score",
        }
    )
    assert semantic_rows
    assert all(row["raw_delta"] in {"", "0.0"} for row in semantic_rows)


def test_analysis_keeps_legacy_suite_manifests_readable(tmp_path: Path) -> None:
    config = _suite_config()
    suite = plan_suite(
        SuiteSize.SMOKE,
        config,
        condition_names=["b0_unprotected"],
    )
    execution = execute_suite(
        suite,
        artifact_root=tmp_path,
        config=config,
        dependencies=offline_dependencies(),
    )
    assert execution.completed == 3

    legacy = suite.model_dump(mode="json")
    legacy.pop("non_judge_config_digest")
    legacy.pop("judge_variant")
    legacy.pop("model_variants")
    manifest_path = tmp_path / "legacy_manifest.json"
    manifest_path.write_text(
        json.dumps(legacy, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    result = analyze_suite(
        manifest_path,
        tmp_path,
        output_root=tmp_path / "legacy_analysis",
        make_plots=False,
    )
    with (Path(result.output_directory) / "condition_settings.csv").open(
        encoding="utf-8",
        newline="",
    ) as handle:
        settings = tuple(csv.DictReader(handle))
    assert settings[0]["judge_variant"].startswith("legacy_judge_")
    assert settings[0]["judge_model"] == "unknown"
