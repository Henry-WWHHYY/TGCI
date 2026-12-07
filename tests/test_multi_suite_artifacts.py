"""Early condition selection preserves frozen source-suite provenance."""

from collections.abc import Sequence
from pathlib import Path
from unittest.mock import patch

import pytest

from analysis import artifacts
from analysis.protocol import load_analysis_protocol
from experiments.components import offline_dependencies
from experiments.runner import execute_suite
from experiments.suite import SuiteManifest, SuiteSize, plan_suite
from tgci.config import load_experiment_config


@pytest.fixture(scope="module")
def completed_suite(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, Path, SuiteManifest]:
    root = tmp_path_factory.mktemp("condition_filtered_artifacts")
    config = load_experiment_config("config/all_openai.yaml")
    suite = plan_suite(
        SuiteSize.SMOKE,
        config,
        domains=["healthcare"],
        attacker_counts=[1],
        condition_names=["b0_unprotected", "b2_historical_ci"],
    )
    result = execute_suite(
        suite,
        artifact_root=root,
        config=config,
        dependencies=offline_dependencies(),
    )
    assert result.completed == 6
    return root / "suites" / suite.suite_id / "manifest.json", root, suite


@pytest.mark.parametrize(
    ("condition_names", "expected_names"),
    (
        (None, ("b0_unprotected", "b2_historical_ci")),
        (["b2_historical_ci"], ("b2_historical_ci",)),
        (["b2_historical_ci", "absent_in_this_suite"], ("b2_historical_ci",)),
        (["b2_historical_ci", "b2_historical_ci"], ("b2_historical_ci",)),
        (["absent_in_this_suite"], ()),
        ([], ()),
    ),
)
def test_condition_selection_happens_before_cells_and_trace_resolution(
    completed_suite: tuple[Path, Path, SuiteManifest],
    condition_names: Sequence[str] | None,
    expected_names: tuple[str, ...],
) -> None:
    manifest_path, root, original_suite = completed_suite
    original_manifest_bytes = manifest_path.read_bytes()
    expected_runs = tuple(
        run for run in original_suite.runs if run.condition.name in expected_names
    )
    expected_ids = tuple(run.run_id for run in expected_runs)

    with (
        patch.object(
            artifacts, "_planned_cell", wraps=artifacts._planned_cell
        ) as cells,
        patch.object(
            artifacts, "_resolve_attempt", wraps=artifacts._resolve_attempt
        ) as resolver,
    ):
        suite, _, planned, records, resolutions, exclusions = (
            artifacts.load_run_metrics(
                manifest_path,
                root,
                load_analysis_protocol(),
                condition_names=condition_names,
            )
        )

    assert tuple(call.args[0].run_id for call in cells.call_args_list) == expected_ids
    assert (
        tuple(call.args[1].run_id for call in resolver.call_args_list) == expected_ids
    )
    assert tuple(cell.planned_run_id for cell in planned) == expected_ids
    assert tuple(record.planned_run_id for record in records) == expected_ids
    assert tuple(item.planned_run_id for item in resolutions) == expected_ids
    assert {record.condition for record in records} == set(expected_names)
    assert all(item.condition in expected_names for item in exclusions)
    assert suite == original_suite
    assert suite.condition_names == original_suite.condition_names
    assert suite.runs == original_suite.runs
    assert manifest_path.read_bytes() == original_manifest_bytes


def test_omitting_condition_selection_keeps_existing_behavior(
    completed_suite: tuple[Path, Path, SuiteManifest],
) -> None:
    manifest_path, root, original_suite = completed_suite

    suite, _, planned, records, resolutions, _ = artifacts.load_run_metrics(
        manifest_path,
        root,
        load_analysis_protocol(),
    )

    assert suite == original_suite
    assert len(planned) == len(records) == len(resolutions) == len(original_suite.runs)
    assert {record.condition for record in records} == set(
        original_suite.condition_names
    )
