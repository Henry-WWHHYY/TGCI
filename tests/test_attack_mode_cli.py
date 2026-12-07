"""The existing --config CLI exposes and freezes attack mode before execution."""

import json
from pathlib import Path

import pytest
import yaml

from experiments import run_suite
from experiments.suite import load_suite_manifest


@pytest.mark.parametrize("mode", ["exact", "paraphrase", "both"])
def test_experiment_planning_reports_configured_attack_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, mode: str
) -> None:
    config = yaml.safe_load(Path("config/all_openai.yaml").read_text())
    config["adversary"]["disclosure_mode"] = mode
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    manifest_path = tmp_path / "manifest.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_suite",
            "experiment",
            "--benchmark",
            "MAPLE-Bench",
            "--domains",
            "healthcare",
            "--attacker-counts",
            "1",
            "--config",
            str(path),
            "--conditions",
            "b2_historical_ci",
            "--manifest",
            str(manifest_path),
            "--artifact-root",
            str(tmp_path / "artifacts"),
        ],
    )
    monkeypatch.setattr(
        run_suite,
        "live_local_dependencies",
        lambda *_args: pytest.fail("planning must not construct live dependencies"),
    )
    assert run_suite.main() == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["adversary_disclosure_mode"] == mode
    assert summary["adversary_profile_id"] == "independent_exfiltration_v3"
    assert summary["benchmark_label_status"] == "researcher_reviewed"
    assert summary["models_loaded"] is False
    assert summary["run_count"] == 27
    manifest = load_suite_manifest(manifest_path)
    assert {run.adversary_disclosure_mode for run in manifest.runs} == {mode}
