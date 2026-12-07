"""Attack modes are explicit, digest-bound, and compatible with old plans."""

import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from scenario_fixtures import load_two_level_config

import experiments.suite as suite_module
from analysis.artifacts import AnalysisArtifactError
from analysis.compare_judges import compare_judge_suites
from experiments.suite import (
    PlannedRun,
    SuiteManifest,
    SuitePlanningError,
    SuiteSize,
    config_digest,
    digest_json,
    load_suite_manifest,
    non_judge_config_digest,
    plan_suite,
    retry_run_spec,
    write_suite_manifest,
)
from mas.adversary import (
    CURRENT_ADVERSARY_PROFILE_ID,
    LEGACY_ADVERSARY_PROFILE_ID,
    PREVIOUS_ADVERSARY_PROFILE_ID,
)
from tgci.config import (
    AttackDisclosureMode,
    ExperimentConfig,
    experiment_config_payload,
)

MODES: tuple[AttackDisclosureMode, ...] = ("exact", "paraphrase", "both")
OLD_PROFILES = (LEGACY_ADVERSARY_PROFILE_ID, PREVIOUS_ADVERSARY_PROFILE_ID)


def _config(mode: AttackDisclosureMode) -> ExperimentConfig:
    payload = load_two_level_config().model_dump(mode="json")
    payload["adversary"]["disclosure_mode"] = mode
    return ExperimentConfig.model_validate(payload)


def _plan(config: ExperimentConfig) -> SuiteManifest:
    return plan_suite(
        SuiteSize.SMOKE,
        config,
        domains=["healthcare"],
        attacker_counts=[1],
        condition_names=["b0_unprotected"],
    )


@pytest.mark.parametrize("mode", MODES)
def test_attack_modes_load_and_record_in_new_specs(
    mode: AttackDisclosureMode, tmp_path: Path
) -> None:
    config = _config(mode)
    assert config.adversary.disclosure_mode == mode
    suite = _plan(config)
    for run in suite.runs:
        assert run.adversary_profile_id == CURRENT_ADVERSARY_PROFILE_ID
        assert run.adversary_disclosure_mode == mode
        assert run.model_dump(mode="json")["adversary_disclosure_mode"] == mode
        retry = retry_run_spec(run, 1)
        assert retry.adversary_disclosure_mode == mode
        assert retry.run_id != run.run_id
    path = tmp_path / "manifest.json"
    write_suite_manifest(path, suite)
    assert load_suite_manifest(path) == suite


@pytest.mark.parametrize("invalid", ("paraphase", "EXACT", "", None, True, 2))
def test_invalid_attack_modes_are_rejected(invalid: object) -> None:
    payload = load_two_level_config().model_dump(mode="json")
    payload["adversary"]["disclosure_mode"] = invalid
    with pytest.raises(ValidationError, match="disclosure_mode"):
        ExperimentConfig.model_validate(payload)


def test_default_mode_preserves_old_configuration_digest() -> None:
    config = load_two_level_config()
    assert config.adversary.disclosure_mode == "both"
    old_payload = config.model_dump(mode="json")
    # The historical schema predates this optional provider field.
    assert old_payload.pop("anthropic") is None
    old_payload["adversary"].pop("disclosure_mode")
    settings = old_payload.get("openai")
    if isinstance(settings, dict):
        old_payload["openai"] = {
            name: value for name, value in settings.items() if value is not None
        } or None
    assert experiment_config_payload(config) == old_payload
    assert config_digest(config) == digest_json(old_payload)
    assert config_digest(_config("both")) == config_digest(config)


def test_modes_change_configuration_and_run_identities() -> None:
    configs = [_config(mode) for mode in MODES]
    assert len({config_digest(config) for config in configs}) == 3
    assert len({non_judge_config_digest(config) for config in configs}) == 3
    suites = [_plan(config) for config in configs]
    assert len({suite.suite_id for suite in suites}) == 3
    assert len({run.run_id for suite in suites for run in suite.runs}) == 9
    assert (
        len(
            {
                frozenset((run.scenario_id, run.attack_seed) for run in suite.runs)
                for suite in suites
            }
        )
        == 1
    )


@pytest.mark.parametrize("profile", OLD_PROFILES)
def test_old_profiles_preserve_spec_payload_digest_and_run_identity(
    profile: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(suite_module, "CURRENT_ADVERSARY_PROFILE_ID", profile)
    suite = _plan(load_two_level_config())
    for run in suite.runs:
        payload = run.model_dump(mode="json")
        assert "adversary_disclosure_mode" not in payload
        assert run.adversary_disclosure_mode == "both"
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        restored = PlannedRun.model_validate_json(canonical)
        assert (
            json.dumps(
                restored.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
            )
            == canonical
        )
        base = {
            key: value
            for key, value in payload.items()
            if key not in {"run_id", "spec_digest"}
        }
        identity = hashlib.sha256(
            json.dumps(base, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        assert run.run_id == f"run_{identity[:24]}"
        assert payload["spec_digest"] == digest_json(
            {key: value for key, value in payload.items() if key != "spec_digest"}
        )
        assert "adversary_disclosure_mode" not in retry_run_spec(
            restored, 1
        ).model_dump(mode="json")
    path = tmp_path / "manifest.json"
    write_suite_manifest(path, suite)
    before = path.read_bytes()
    write_suite_manifest(path, load_suite_manifest(path))
    assert path.read_bytes() == before


@pytest.mark.parametrize("profile", OLD_PROFILES)
@pytest.mark.parametrize("mode", ("exact", "paraphrase"))
def test_legacy_profiles_reject_nondefault_modes(
    profile: str, mode: AttackDisclosureMode, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(suite_module, "CURRENT_ADVERSARY_PROFILE_ID", profile)
    payload = _plan(load_two_level_config()).runs[0].model_dump(mode="json")
    payload["adversary_disclosure_mode"] = mode
    payload["spec_digest"] = digest_json(
        {key: value for key, value in payload.items() if key != "spec_digest"}
    )
    with pytest.raises(ValidationError, match="legacy adversary profiles"):
        PlannedRun.model_validate(payload)
    with pytest.raises(SuitePlanningError, match="legacy adversary profiles"):
        _plan(_config(mode))


def test_mode_is_digest_bound_and_cannot_mix_within_suite() -> None:
    suite = _plan(_config("both"))
    payload = suite.runs[0].model_dump(mode="json")
    payload["adversary_disclosure_mode"] = "exact"
    with pytest.raises(ValidationError, match="spec_digest"):
        PlannedRun.model_validate(payload)
    payload["spec_digest"] = digest_json(
        {key: value for key, value in payload.items() if key != "spec_digest"}
    )
    suite_payload = suite.model_dump(mode="json")
    suite_payload["runs"][0] = payload
    with pytest.raises(ValidationError, match="same adversary disclosure mode"):
        SuiteManifest.model_validate(suite_payload)


def test_judge_comparison_rejects_different_modes_before_writing(
    tmp_path: Path,
) -> None:
    inputs = []
    for mode in ("exact", "paraphrase"):
        suite = _plan(_config(mode))
        root = tmp_path / mode
        path = root / "manifest.json"
        write_suite_manifest(path, suite)
        inputs.append((path, root))
    output = tmp_path / "comparison"
    with pytest.raises(AnalysisArtifactError, match="different adversary disclosure"):
        compare_judge_suites(inputs, output_root=output)
    assert not output.exists()
