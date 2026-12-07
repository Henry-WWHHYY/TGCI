"""Public experiment repetition, preflight safety, and saved-result compatibility."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from analysis.artifacts import load_run_metrics
from analysis.protocol import load_analysis_protocol
from experiments import run_suite
from experiments.components import offline_dependencies
from experiments.runner import execute_suite
from experiments.suite import (
    SuitePlanningError,
    SuiteSize,
    load_suite_manifest,
    plan_suite,
)
from tgci.config import load_experiment_config


@pytest.mark.parametrize(
    ("flags", "repeat"), [([], 1), (["--repeat", "1"], 1), (["--repeat", "3"], 3)]
)
def test_experiment_cli_plans_requested_repetitions_without_models(
    flags: list[str],
    repeat: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        run_suite,
        "live_local_dependencies",
        lambda *_args: pytest.fail("dry planning must not load live dependencies"),
    )
    manifest_path = tmp_path / "manifest.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_suite",
            "experiment",
            "--domains",
            "finance",
            "--attacker-counts",
            "2",
            "--conditions",
            "No Protection",
            "TG-CI Auto-Region",
            "--manifest",
            str(manifest_path),
            "--artifact-root",
            str(tmp_path),
            *flags,
        ],
    )
    assert run_suite.main() == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["size"] == "experiment"
    assert summary["suite_id"].startswith("suite_experiment_")
    assert summary["repetitions"] == repeat
    assert summary["scenario_count"] == 9
    assert summary["run_count"] == 9 * 2 * repeat
    assert summary["conditions"] == ["b0_unprotected", "tgci_auto_region_gate"]
    assert summary["models_loaded"] is False
    assert summary["required_review_attestations"]
    manifest = load_suite_manifest(manifest_path)
    assert manifest.size is SuiteSize.EXPERIMENT
    assert manifest.repetitions == repeat
    assert {run.repetition for run in manifest.runs} == set(range(repeat))
    assert all(
        run.random_seed == run.attack_seed == manifest.base_seed + run.repetition
        for run in manifest.runs
    )


@pytest.mark.parametrize(
    "arguments",
    [
        ["pilot"],
        ["evaluation"],
        ["experiment", "--repeat", "0"],
        ["experiment", "--repeat", "-1"],
        ["experiment", "--repeat", "1.5"],
        ["experiment", "--repeat", "true"],
        ["experiment", "--repeat"],
        ["smoke", "--repeat", "2"],
    ],
)
def test_invalid_mode_or_repeat_fails_before_loading_config(
    arguments: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        run_suite,
        "load_experiment_config",
        lambda *_args: pytest.fail("invalid CLI must fail before loading config"),
    )
    monkeypatch.setattr(
        sys, "argv", ["run_suite", *arguments, "--artifact-root", str(tmp_path)]
    )
    with pytest.raises(SystemExit) as exc_info:
        run_suite.main()
    assert exc_info.value.code == 2
    assert not list(tmp_path.rglob("manifest.json"))


@pytest.mark.parametrize("live", [False, True])
def test_repeated_experiment_keeps_live_and_review_guards(
    live: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        run_suite,
        "live_local_dependencies",
        lambda *_args: pytest.fail("preflight must fail before constructing providers"),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_suite",
            "experiment",
            "--repeat",
            "2",
            "--domains",
            "healthcare",
            "--attacker-counts",
            "2",
            "--conditions",
            "b0_unprotected",
            "--artifact-root",
            str(tmp_path),
            "--attestation-dir",
            str(tmp_path / "missing_approvals"),
            "--execute",
            *(["--live"] if live else []),
        ],
    )
    if live:
        with pytest.raises(SuitePlanningError, match="digest-bound"):
            run_suite.main()
    else:
        with pytest.raises(SystemExit, match="experiment execution requires --live"):
            run_suite.main()


def test_repeated_experiment_executes_and_analysis_loads_all_repetitions(
    tmp_path: Path,
) -> None:
    config = load_experiment_config("config/all_openai.yaml")
    suite = plan_suite(
        SuiteSize.EXPERIMENT,
        config,
        repetitions=2,
        domains=["finance"],
        attacker_counts=[2],
        condition_names=["b0_unprotected"],
        runtime_profile="scripted",
    )
    report = execute_suite(
        suite,
        artifact_root=tmp_path,
        config=config,
        dependencies=offline_dependencies(),
    )
    assert report.completed == 18
    assert report.failed == 0
    manifest_path = tmp_path / "suites" / suite.suite_id / "manifest.json"
    loaded_suite, _, cells, records, _, exclusions = load_run_metrics(
        manifest_path, tmp_path, load_analysis_protocol()
    )
    assert loaded_suite == suite
    assert len(cells) == len(records) == 18
    assert {record.repetition for record in records} == {0, 1}
    # Baseline-only metrics can be undefined, but no run may be excluded.
    assert all(exclusion.scope == "metric" for exclusion in exclusions)
