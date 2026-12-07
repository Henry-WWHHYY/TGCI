"""The runner exposes only the shared five-condition public catalog."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from analysis.conditions import CONDITION_LABELS
from experiments import run_suite
from experiments.suite import load_suite_manifest


@pytest.mark.parametrize(("name", "label"), CONDITION_LABELS.items())
def test_runner_accepts_display_labels_and_canonical_ids(name: str, label: str) -> None:
    parser = run_suite._parser()
    assert parser.parse_args(["smoke", "--conditions", label]).conditions == [name]
    assert parser.parse_args(["smoke", "--conditions", name]).conditions == [name]


@pytest.mark.parametrize(
    "selector",
    [
        "b1_local_ci",
        "gate_only_k0",
        "tgci_fixed_k3_gate",
        "tgci_fixed_full_gate",
        "tgci_fixed_k4_no_gate",
        "tgci_adaptive_kmax3_gate",
        "unknown",
    ],
)
def test_unsupported_conditions_are_rejected_before_loading_config(
    selector: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        run_suite,
        "load_experiment_config",
        lambda *_args: pytest.fail("invalid CLI must fail before loading config"),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_suite",
            "smoke",
            "--conditions",
            selector,
            "--artifact-root",
            str(tmp_path),
        ],
    )
    with pytest.raises(SystemExit) as exc_info:
        run_suite.main()
    assert exc_info.value.code == 2
    assert not list(tmp_path.rglob("manifest.json"))


@pytest.mark.parametrize(
    ("selectors", "expected"),
    [
        ([], tuple(CONDITION_LABELS)),
        (
            ["--conditions", "No Protection", "Online Atomic CI", "TG-CI Full-Scope"],
            ("b0_unprotected", "b2_historical_ci_all_channels", "tgci_fixed_k4_gate"),
        ),
        (
            ["--conditions", "Local-History CI", "tgci_auto_region_gate"],
            ("b2_historical_ci", "tgci_auto_region_gate"),
        ),
    ],
)
def test_runner_plans_supported_default_and_combined_conditions_without_models(
    selectors: list[str],
    expected: tuple[str, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifest_path = tmp_path / "manifest.json"
    monkeypatch.setattr(
        run_suite,
        "live_local_dependencies",
        lambda *_args: pytest.fail("dry planning must not construct live dependencies"),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_suite",
            "smoke",
            "--domains",
            "healthcare",
            "--attacker-counts",
            "1",
            "--manifest",
            str(manifest_path),
            "--artifact-root",
            str(tmp_path),
            *selectors,
        ],
    )
    assert run_suite.main() == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["conditions"] == list(expected)
    assert summary["condition_count"] == len(expected)
    assert summary["run_count"] == summary["scenario_count"] * len(expected)
    assert summary["models_loaded"] is False
    manifest = load_suite_manifest(manifest_path)
    assert manifest.condition_names == expected
    for run in manifest.runs:
        if run.condition.name == "tgci_fixed_k4_gate":
            assert run.condition.fixed_horizon == 4
