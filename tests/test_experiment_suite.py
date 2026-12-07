"""Configurable experiment repetitions and legacy suite compatibility."""

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from scenario_fixtures import load_local_config

from experiments.suite import (
    SuiteManifest,
    SuitePlanningError,
    SuiteSize,
    digest_json,
    load_suite_manifest,
    plan_suite,
    require_live_attestations,
    write_suite_manifest,
)
from tgci.config import ExperimentConfig


@pytest.fixture
def config() -> ExperimentConfig:
    return load_local_config()


def _plan(
    config: ExperimentConfig,
    size: SuiteSize = SuiteSize.EXPERIMENT,
    **kwargs: Any,
) -> SuiteManifest:
    return plan_suite(
        size,
        config,
        condition_names=("b0_unprotected", "b2_historical_ci"),
        domains=("healthcare",),
        attacker_counts=(1,),
        **kwargs,
    )


def test_experiment_defaults_to_one_repeat_and_reuses_pilot_runs(
    config: ExperimentConfig,
) -> None:
    experiment = _plan(config)
    pilot = _plan(config, SuiteSize.PILOT)

    assert experiment.size is SuiteSize.EXPERIMENT
    assert experiment.repetitions == 1
    assert len(experiment.runs) == 54
    assert experiment.runs == pilot.runs
    assert experiment.suite_id.startswith("suite_experiment_")
    assert experiment.suite_id != pilot.suite_id


@pytest.mark.parametrize("repetitions", (1, 3, 5))
def test_experiment_repeat_count_is_paired_and_deterministic(
    config: ExperimentConfig,
    repetitions: int,
) -> None:
    experiment = _plan(config, repetitions=repetitions)

    assert experiment.repetitions == repetitions
    assert len(experiment.runs) == 54 * repetitions
    assert {run.random_seed for run in experiment.runs} == {
        config.experiment.random_seed + repetition for repetition in range(repetitions)
    }
    assert {
        (run.scenario_id, run.repetition, run.condition.name) for run in experiment.runs
    } == {
        (scenario_id, repetition, condition)
        for scenario_id in experiment.selected_scenario_ids
        for repetition in range(repetitions)
        for condition in experiment.condition_names
    }
    assert all(
        run.random_seed
        == run.attack_seed
        == config.experiment.random_seed + run.repetition
        for run in experiment.runs
    )
    assert (
        experiment.model_dump_json()
        == _plan(config, repetitions=repetitions).model_dump_json()
    )


def test_increasing_repeat_count_preserves_existing_run_specs(
    config: ExperimentConfig,
) -> None:
    single = _plan(config)
    repeated = _plan(config, repetitions=5)
    evaluation = _plan(config, SuiteSize.EVALUATION)

    assert single.suite_id != repeated.suite_id
    assert tuple(run for run in repeated.runs if run.repetition == 0) == single.runs
    assert repeated.runs == evaluation.runs


@pytest.mark.parametrize("repetitions", (0, -1, True, False, 1.5, "2"))
def test_planner_rejects_invalid_repeats_before_loading_benchmark(
    config: ExperimentConfig,
    repetitions: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_load(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("invalid repeat count must fail before benchmark loading")

    monkeypatch.setattr("experiments.suite.load_runtime_benchmark", unexpected_load)
    with pytest.raises(SuitePlanningError, match="positive integer"):
        _plan(config, repetitions=repetitions)


@pytest.mark.parametrize(
    ("size", "repetitions", "expected"),
    (
        (SuiteSize.SMOKE, 2, 1),
        (SuiteSize.PILOT, 2, 1),
        (SuiteSize.EVALUATION, 1, 5),
    ),
)
def test_legacy_modes_keep_their_original_repeat_counts(
    config: ExperimentConfig,
    size: SuiteSize,
    repetitions: int,
    expected: int,
) -> None:
    with pytest.raises(SuitePlanningError, match=f"requires {expected} repetitions"):
        _plan(config, size, repetitions=repetitions)


@pytest.mark.parametrize("size", tuple(SuiteSize))
def test_current_and_legacy_manifests_round_trip_unchanged(
    config: ExperimentConfig,
    tmp_path: Path,
    size: SuiteSize,
) -> None:
    suite = _plan(config, size)
    path = tmp_path / "manifest.json"
    write_suite_manifest(path, suite)

    loaded = load_suite_manifest(path)
    assert loaded == suite
    assert loaded.model_dump_json() == suite.model_dump_json()


def test_experiment_manifest_rejects_incomplete_repeat_matrix(
    config: ExperimentConfig,
) -> None:
    suite = _plan(config, repetitions=2)
    incomplete = suite.model_dump(mode="json")
    incomplete["runs"].pop()
    with pytest.raises(ValidationError, match="requires 108 runs"):
        SuiteManifest.model_validate(incomplete)

    missing_cell = suite.model_dump(mode="json")
    changed_run = missing_cell["runs"][0]
    changed_run["repetition"] = 2
    changed_run["random_seed"] = changed_run["attack_seed"] = suite.base_seed + 2
    changed_run["spec_digest"] = digest_json(
        {key: value for key, value in changed_run.items() if key != "spec_digest"}
    )
    with pytest.raises(
        ValidationError, match="do not cover the selected scenario matrix"
    ):
        SuiteManifest.model_validate(missing_cell)


def test_experiment_still_requires_review_attestations() -> None:
    with pytest.raises(SuitePlanningError, match="digest-bound reviewed labels"):
        require_live_attestations(
            SuiteSize.EXPERIMENT,
            expected_digests={"benchmark_hidden_labels": "sha256:" + "0" * 64},
            attestations=(),
        )
