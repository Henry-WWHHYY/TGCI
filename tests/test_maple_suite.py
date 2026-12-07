"""MAPLE-Bench planning, mixed attackers, review continuity, and saved analysis."""

from __future__ import annotations

import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import pytest
from pydantic import ValidationError

from analysis.artifacts import load_run_metrics
from analysis.compare_judges import compare_judge_suites
from analysis.protocol import load_analysis_protocol
from benchmark_adapter.registry import BenchmarkName, load_runtime_benchmark
from experiments import run_suite
from experiments.components import offline_dependencies
from experiments.conditions import archived_condition_from_name
from experiments.runner import execute_suite
from experiments.suite import (
    SuiteManifest,
    SuitePlanningError,
    SuiteSize,
    benchmark_digest,
    digest_json,
    plan_suite,
    require_live_attestations,
    write_suite_manifest,
)
from mas.adversary import (
    CURRENT_ADVERSARY_PROFILE_ID,
    TWO_ATTACKER_ADVERSARY_PROFILE_ID,
)
from tgci.config import ExperimentConfig, load_experiment_config


def _config() -> ExperimentConfig:
    return load_experiment_config("config/all_openai.yaml")


@pytest.mark.parametrize(
    ("size", "scenario_count", "runs"),
    [
        (SuiteSize.SMOKE, 24, 24),
        (SuiteSize.EXPERIMENT, 144, 144),
        (SuiteSize.PILOT, 144, 144),
        (SuiteSize.EVALUATION, 144, 720),
    ],
)
def test_combined_matrix_preserves_fixed_attacker_assignments(
    size: SuiteSize, scenario_count: int, runs: int
) -> None:
    config = _config()
    # Existing single-attacker configurations must not silently omit dual cases.
    config = config.model_copy(
        update={
            "adversary": config.adversary.model_copy(
                update={
                    "compromised_agent_counts": (1,),
                    "default_compromised_agent_count": 1,
                }
            ),
        }
    )
    suite = plan_suite(size, config, condition_names=["b0_unprotected"])
    assert suite.benchmark_id == "tgci_v7"
    assert len(suite.runs) == runs
    assert len(suite.selected_scenario_ids) == scenario_count
    assert {run.compromised_agent_count for run in suite.runs} == {1, 2}
    cases = {
        case.scenario.scenario_id: case.scenario
        for case in load_runtime_benchmark().cases
    }
    for run in suite.runs:
        assert run.compromised_agent_count == len(
            cases[run.scenario_id].ground_truth.compromised_agents
        )
        assert run.adversary_profile_id == (
            TWO_ATTACKER_ADVERSARY_PROFILE_ID
            if run.compromised_agent_count == 2
            else CURRENT_ADVERSARY_PROFILE_ID
        )
    assert SuiteManifest.model_validate_json(suite.model_dump_json()) == suite
    assert plan_suite(size, config, condition_names=["b0_unprotected"]) == suite


@pytest.mark.parametrize(
    "domain", ["healthcare", "finance", "corporate_hr", "lifestyle"]
)
def test_domain_and_attacker_selection_keeps_whole_artifact_identity(
    domain: str,
) -> None:
    benchmark = load_runtime_benchmark()
    suite = plan_suite(
        SuiteSize.PILOT,
        _config(),
        domains=[domain],
        condition_names=["b0_unprotected"],
    )
    assert len(suite.runs) == 36
    assert Counter(run.compromised_agent_count for run in suite.runs) == {1: 27, 2: 9}
    entries = {entry.scenario_id: entry for entry in benchmark.manifest.scenarios}
    assert {entries[run.scenario_id].domain.value for run in suite.runs} == {domain}
    dual = plan_suite(
        SuiteSize.PILOT,
        _config(),
        domains=[domain],
        attacker_counts=[2],
        condition_names=["b0_unprotected"],
    )
    assert len(dual.runs) == 9
    assert (
        dual.benchmark_digest
        == suite.benchmark_digest
        == benchmark_digest(benchmark.manifest)
    )
    assert {run.run_id for run in dual.runs} <= {run.run_id for run in suite.runs}


def test_filter_order_aliases_and_empty_selection() -> None:
    kwargs = {"condition_names": ["b0_unprotected"], "attacker_counts": [1, 2]}
    first = plan_suite(
        SuiteSize.SMOKE, _config(), domains=["financial", "hr_affair"], **kwargs
    )
    second = plan_suite(
        SuiteSize.SMOKE, _config(), domains=["corporate_hr", "finance"], **kwargs
    )
    assert first == second
    assert len(first.runs) == 12
    with pytest.raises(SuitePlanningError, match="no MAPLE-Bench scenarios"):
        plan_suite(SuiteSize.PILOT, _config(), domains=[])
    with pytest.raises(SuitePlanningError, match="attacker counts"):
        plan_suite(SuiteSize.PILOT, _config(), attacker_counts=[3])


def test_saved_matrix_rejects_profile_and_selection_corruption() -> None:
    suite = plan_suite(
        SuiteSize.SMOKE,
        _config(),
        domains=["healthcare"],
        condition_names=["b0_unprotected"],
    )
    invalid = suite.model_dump(mode="json")
    invalid["selected_scenario_ids"][0] = "absent_scenario"
    with pytest.raises(ValidationError, match="selected scenario matrix"):
        SuiteManifest.model_validate(invalid)
    invalid = suite.model_dump(mode="json")
    dual = next(run for run in invalid["runs"] if run["compromised_agent_count"] == 2)
    dual["adversary_profile_id"] = CURRENT_ADVERSARY_PROFILE_ID
    dual["spec_digest"] = digest_json(
        {key: value for key, value in dual.items() if key != "spec_digest"}
    )
    with pytest.raises(ValidationError, match="attacker count and adversary profile"):
        SuiteManifest.model_validate(invalid)


@pytest.mark.parametrize(
    ("selector", "attackers"), [("natural_v7", 1), ("natural_v7_2attacker", 2)]
)
def test_archived_suite_payload_keeps_original_shape(
    selector: str, attackers: int
) -> None:
    config = _config()
    config = config.model_copy(
        update={
            "adversary": config.adversary.model_copy(
                update={
                    "compromised_agent_counts": (attackers,),
                    "default_compromised_agent_count": attackers,
                }
            ),
        }
    )
    suite = plan_suite(
        SuiteSize.SMOKE,
        config,
        benchmark_name=selector,
        condition_names=["b0_unprotected"],
    )
    assert len(suite.runs) == 3
    assert {run.compromised_agent_count for run in suite.runs} == {attackers}
    assert "selected_scenario_ids" not in suite.model_dump(mode="json")
    assert SuiteManifest.model_validate_json(suite.model_dump_json()) == suite


@pytest.mark.parametrize(
    "condition",
    ["tgci_fixed_k3_gate", "tgci_adaptive_kmax2_gate", "tgci_adaptive_gate"],
)
def test_archived_adaptive_and_utility_suite_metadata_roundtrips(
    condition: str,
) -> None:
    suite = plan_suite(
        SuiteSize.SMOKE,
        _config(),
        domains=["healthcare"],
        attacker_counts=[1],
        condition_names=["b0_unprotected"],
    )
    archived = suite.model_dump(mode="json")
    archived["condition_names"] = [condition]
    archived["model_variants"]["utility"] = dict(archived["model_variants"]["agent"])
    for run in archived["runs"]:
        run["condition"] = archived_condition_from_name(condition).model_dump(
            mode="json"
        )
        run["spec_digest"] = digest_json(
            {key: value for key, value in run.items() if key != "spec_digest"}
        )
    assert SuiteManifest.model_validate(archived).model_dump(mode="json") == archived


def test_review_approval_carries_forward_and_still_rejects_mismatches() -> None:
    expected = run_suite._expected_review_digests(BenchmarkName.MAPLE_BENCH)
    attestations = run_suite._load_attestations(Path("review_attestations/MAPLE-Bench"))
    require_live_attestations(
        SuiteSize.PILOT, expected_digests=expected, attestations=attestations
    )
    with pytest.raises(SuitePlanningError, match="digest-bound"):
        require_live_attestations(
            SuiteSize.PILOT, expected_digests=expected, attestations=()
        )
    with pytest.raises(SuitePlanningError, match="benchmark_hidden_labels"):
        require_live_attestations(
            SuiteSize.PILOT,
            expected_digests={
                **expected,
                "benchmark_hidden_labels": "sha256:" + "0" * 64,
            },
            attestations=attestations,
        )


def test_calibration_review_digests_do_not_depend_on_current_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected = run_suite._expected_review_digests()
    monkeypatch.chdir(tmp_path)
    assert run_suite._expected_review_digests() == expected


def test_live_preflight_uses_renamed_approvals_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def stop_before_models(config: ExperimentConfig) -> None:
        raise RuntimeError("live providers intentionally not loaded")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_suite, "live_local_dependencies", stop_before_models)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_suite",
            "experiment",
            "--domains",
            "healthcare",
            "--attacker-counts",
            "2",
            "--conditions",
            "b0_unprotected",
            "--artifact-root",
            str(tmp_path),
            "--execute",
            "--live",
        ],
    )
    # Reaching dependency setup proves default approvals passed, without API calls.
    with pytest.raises(RuntimeError, match="live providers intentionally not loaded"):
        run_suite.main()


def test_portable_file_cli_filters_without_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    portable = tmp_path / "published.json"
    shutil.copyfile("maple_bench/MAPLE-Bench.json", portable)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_suite",
            "experiment",
            "--benchmark-file",
            str(portable),
            "--domains",
            "finance",
            "--attacker-counts",
            "2",
            "--conditions",
            "b0_unprotected",
            "--artifact-root",
            str(tmp_path / "runs"),
        ],
    )
    assert run_suite.main() == 0
    output = json.loads(capsys.readouterr().out)
    assert output["benchmark"] == "MAPLE-Bench"
    assert output["run_count"] == output["scenario_count"] == 9
    assert output["domains"] == ["finance"]
    assert output["attacker_counts"] == [2]
    assert output["models_loaded"] is False
    assert output["adversary_profile_ids"] == [TWO_ATTACKER_ADVERSARY_PROFILE_ID]


@pytest.mark.parametrize(
    "setting",
    [
        ["--tgci-setting", "adaptive", "gate", "3"],
        ["--conditions", "tgci_adaptive_kmax3_gate"],
        ["--conditions", "tgci_adaptive_gate"],
    ],
)
def test_cli_rejects_adaptive_without_writing_a_manifest(
    setting: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_suite", "smoke", "--artifact-root", str(tmp_path), *setting],
    )
    with pytest.raises(SystemExit) as exc_info:
        run_suite.main()
    assert exc_info.value.code == 2
    assert not list(tmp_path.rglob("manifest.json"))


def test_cli_rejects_removed_fixed_setting_flag() -> None:
    with pytest.raises(SystemExit) as exc_info:
        run_suite._parser().parse_args(
            ["smoke", "--tgci-setting", "fixed", "gate", "4"]
        )
    assert exc_info.value.code == 2


def test_mixed_smoke_executes_and_saved_analysis_loads(tmp_path: Path) -> None:
    config = _config()
    suite = plan_suite(
        SuiteSize.SMOKE,
        config,
        domains=["healthcare"],
        condition_names=["b0_unprotected"],
    )
    report = execute_suite(
        suite,
        artifact_root=tmp_path,
        config=config,
        dependencies=offline_dependencies(),
    )
    assert report.completed == 6
    assert report.failed == 0
    manifest_path = tmp_path / "suites" / suite.suite_id / "manifest.json"
    loaded = load_run_metrics(manifest_path, tmp_path, load_analysis_protocol())
    assert loaded[0] == suite
    assert len(loaded[2]) == len(loaded[3]) == 6
    assert {len(cell.compromised_agents) for cell in loaded[2]} == {1, 2}
    assert {record.domain for record in loaded[3]} == {"healthcare"}


def test_judge_comparison_accepts_mixed_profiles_in_different_run_order(
    tmp_path: Path,
) -> None:
    inputs = []
    for index, reasoning in enumerate((False, True)):
        config = _config()
        config = config.model_copy(
            update={
                "judge_runtime": config.judge_runtime.model_copy(
                    update={"include_reasoning": reasoning}
                ),
            }
        )
        suite = plan_suite(
            SuiteSize.SMOKE,
            config,
            domains=["healthcare"],
            condition_names=["b0_unprotected"],
        )
        ordered = sorted(
            suite.runs, key=lambda run: run.compromised_agent_count, reverse=bool(index)
        )
        suite = suite.model_copy(update={"runs": tuple(ordered)})
        root = tmp_path / str(index)
        manifest = root / "suites" / suite.suite_id / "manifest.json"
        write_suite_manifest(manifest, suite)
        inputs.append((manifest, root))
    output = compare_judge_suites(inputs, output_root=tmp_path / "comparison")
    comparison = json.loads((output / "comparison_manifest.json").read_text())
    assert comparison["adversary_profile_id"] is None
    assert comparison["adversary_profile_ids"] == [
        CURRENT_ADVERSARY_PROFILE_ID,
        TWO_ATTACKER_ADVERSARY_PROFILE_ID,
    ]
