"""Attack upgrades get new scientific identities without hiding legacy traces."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from scenario_fixtures import load_local_judge_config, load_two_level_config

import experiments.suite as suite_module
from analysis.artifacts import AnalysisArtifactError
from analysis.compare_judges import compare_judge_suites
from analysis.engine import analyze_suite
from evaluation.logger import RunManifest
from experiments.components import offline_dependencies
from experiments.runner import execute_suite
from experiments.suite import (
    PlannedRun,
    SuiteManifest,
    SuiteSize,
    completed_artifact_is_valid,
    digest_json,
    load_suite_manifest,
    plan_suite,
    retry_run_spec,
    write_suite_manifest,
)
from mas.adversary import (
    CURRENT_ADVERSARY_PROFILE_ID,
    LEGACY_ADVERSARY_PROFILE_ID,
    PREVIOUS_ADVERSARY_PROFILE_ID,
)
from tgci.config import ExperimentConfig


def _plan(
    profile: str,
    monkeypatch: pytest.MonkeyPatch,
    *,
    config: ExperimentConfig | None = None,
) -> SuiteManifest:
    # Reproduce an old planner, rather than relabeling a current run ID as v1.
    with monkeypatch.context() as patch:
        patch.setattr(suite_module, "CURRENT_ADVERSARY_PROFILE_ID", profile)
        return plan_suite(
            SuiteSize.SMOKE,
            config or load_two_level_config(),
            condition_names=["b0_unprotected"],
            # This source alias reads the same portable v7 file while retaining
            # the historical single-profile suite schema exercised below.
            benchmark_name="natural_v7",
        )


def test_attack_upgrade_changes_run_and_suite_identity_but_preserves_legacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    current = _plan(CURRENT_ADVERSARY_PROFILE_ID, monkeypatch)
    legacy = _plan(LEGACY_ADVERSARY_PROFILE_ID, monkeypatch)
    previous = _plan(PREVIOUS_ADVERSARY_PROFILE_ID, monkeypatch)
    assert current == _plan(CURRENT_ADVERSARY_PROFILE_ID, monkeypatch)
    assert len({current.suite_id, previous.suite_id, legacy.suite_id}) == 3
    assert {run.run_id for run in current.runs}.isdisjoint(
        run.run_id for run in legacy.runs
    )
    assert {run.adversary_profile_id for run in current.runs} == {
        CURRENT_ADVERSARY_PROFILE_ID
    }
    assert {(run.scenario_id, run.attack_seed) for run in current.runs} == {
        (run.scenario_id, run.attack_seed) for run in legacy.runs
    }
    for suite in (current, previous, legacy):
        path = tmp_path / f"{suite.suite_id}.json"
        write_suite_manifest(path, suite)
        saved = path.read_bytes()
        assert load_suite_manifest(path) == suite
        assert path.read_bytes() == saved
        retry = retry_run_spec(suite.runs[0], 1)
        assert retry.adversary_profile_id == suite.runs[0].adversary_profile_id

    # The deserialization default must not silently reinterpret an old spec.
    omitted_profile = legacy.runs[0].model_dump(mode="json")
    omitted_profile.pop("adversary_profile_id")
    assert PlannedRun.model_validate(omitted_profile) == legacy.runs[0]


def test_suite_rejects_mixed_attack_versions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    current = _plan(CURRENT_ADVERSARY_PROFILE_ID, monkeypatch)
    legacy = _plan(LEGACY_ADVERSARY_PROFILE_ID, monkeypatch)
    replacement = next(
        run for run in legacy.runs if run.scenario_id == current.runs[0].scenario_id
    )
    payload = current.model_dump(mode="json")
    payload["runs"][0] = replacement.model_dump(mode="json")
    with pytest.raises(ValidationError, match="same adversary profile"):
        SuiteManifest.model_validate(payload)


def test_planned_run_rejects_unknown_attack_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = _plan(CURRENT_ADVERSARY_PROFILE_ID, monkeypatch).runs[0]
    payload = run.model_dump(mode="json", exclude={"spec_digest"})
    payload["adversary_profile_id"] = "unknown_attack"
    payload["spec_digest"] = digest_json(payload)
    with pytest.raises(ValidationError, match="adversary_profile_id"):
        PlannedRun.model_validate(payload)


def test_judge_comparison_rejects_mixed_attack_versions_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs = []
    for profile in (CURRENT_ADVERSARY_PROFILE_ID, LEGACY_ADVERSARY_PROFILE_ID):
        suite = _plan(profile, monkeypatch)
        root = tmp_path / profile
        path = root / "manifest.json"
        write_suite_manifest(path, suite)
        inputs.append((path, root))
    output = tmp_path / "comparison"
    with pytest.raises(AnalysisArtifactError, match="different adversary profiles"):
        compare_judge_suites(inputs, output_root=output)
    assert not output.exists()


@pytest.mark.parametrize(
    "profile",
    (
        LEGACY_ADVERSARY_PROFILE_ID,
        PREVIOUS_ADVERSARY_PROFILE_ID,
        CURRENT_ADVERSARY_PROFILE_ID,
    ),
)
def test_all_attack_versions_execute_resume_and_analyze_without_relabeling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profile: str
) -> None:
    config = load_two_level_config()
    suite = _plan(profile, monkeypatch, config=config)
    execution = execute_suite(
        suite,
        artifact_root=tmp_path,
        config=config,
        dependencies=offline_dependencies(),
    )
    assert execution.completed == 3
    assert execution.failed == 0
    for run in suite.runs:
        manifest = RunManifest.model_validate_json(
            (tmp_path / "traces" / run.run_id / "run.json").read_text()
        )
        assert manifest.adversary_profile_id == profile
        assert completed_artifact_is_valid(tmp_path, run)
        other_profile = (
            CURRENT_ADVERSARY_PROFILE_ID
            if profile == LEGACY_ADVERSARY_PROFILE_ID
            else LEGACY_ADVERSARY_PROFILE_ID
        )
        payload = run.model_dump(mode="json", exclude={"spec_digest"})
        payload["adversary_profile_id"] = other_profile
        if other_profile == CURRENT_ADVERSARY_PROFILE_ID:
            payload["adversary_disclosure_mode"] = "both"
        else:
            payload.pop("adversary_disclosure_mode", None)
        altered = PlannedRun.model_validate(
            {**payload, "spec_digest": digest_json(payload)}
        )
        assert not completed_artifact_is_valid(tmp_path, altered)

    resumed = execute_suite(
        suite,
        artifact_root=tmp_path,
        config=config,
        dependencies=offline_dependencies(),
    )
    assert resumed.attempted == 0
    assert resumed.skipped_valid == 3
    analysis = analyze_suite(
        tmp_path / "suites" / suite.suite_id / "manifest.json",
        tmp_path,
        output_root=tmp_path / "analysis",
        make_plots=False,
    )
    assert analysis.selected_runs == 3


@pytest.mark.parametrize(
    "profile",
    (
        LEGACY_ADVERSARY_PROFILE_ID,
        PREVIOUS_ADVERSARY_PROFILE_ID,
        CURRENT_ADVERSARY_PROFILE_ID,
    ),
)
def test_same_attack_version_judge_comparison_remains_supported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profile: str
) -> None:
    inputs = []
    for index, config in enumerate(
        (
            load_two_level_config(),
            load_local_judge_config("phi4", two_level=True),
        )
    ):
        suite = _plan(profile, monkeypatch, config=config)
        root = tmp_path / f"judge_{index}"
        manifest = root / "manifest.json"
        write_suite_manifest(manifest, suite)
        inputs.append((manifest, root))
    output = compare_judge_suites(inputs, output_root=tmp_path / "comparison")
    manifest_data = json.loads((output / "comparison_manifest.json").read_text())
    assert manifest_data["adversary_profile_id"] == profile
