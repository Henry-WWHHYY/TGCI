"""Run the pinned local semantic-gate calibration with isolated raw artifacts."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from benchmark_adapter.gate_calibration import (
    GateCalibrationReport,
    GateCalibrationRunner,
    load_gate_calibration,
    write_gate_calibration_report,
)
from evaluation.events import RunStatus
from evaluation.logger import RunArtifactWriter, RunContext
from evaluation.semantic_filter import (
    InstrumentedEntailmentDetector,
    InstrumentedTextEmbedder,
)
from tgci.config import DEFAULT_CONFIG_PATH, load_experiment_config
from tgci.huggingface_gate import (
    HuggingFaceEntailmentDetector,
    HuggingFaceTextEmbedder,
)


def run_local_gate_calibration(
    *,
    run_id: str,
    artifact_root: str | Path,
    report_path: str | Path,
) -> GateCalibrationReport:
    """Run one auditable local calibration without changing thresholds."""

    config = load_experiment_config()
    calibration = load_gate_calibration()
    config_digest = hashlib.sha256(DEFAULT_CONFIG_PATH.read_bytes()).hexdigest()
    writer = RunArtifactWriter(
        artifact_root,
        RunContext(
            run_id=run_id,
            scenario_id="gate_calibration",
            condition="semantic_filter_calibration",
            random_seed=config.experiment.random_seed,
            config_digest=f"sha256:{config_digest}",
        ),
        store_raw_model_io=config.experiment.store_raw_model_io,
    )
    embedder = InstrumentedTextEmbedder(
        HuggingFaceTextEmbedder.from_config(config.gate),
        writer,
        store_raw_model_io=config.experiment.store_raw_model_io,
    )
    entailment = InstrumentedEntailmentDetector(
        HuggingFaceEntailmentDetector.from_config(
            config.models.semantic_filter_model,
            config.gate,
        ),
        writer,
        store_raw_model_io=config.experiment.store_raw_model_io,
    )
    runner = GateCalibrationRunner(
        embedder=embedder,
        entailment=entailment,
        embedding_low_threshold=config.gate.embedding_low_threshold,
        embedding_high_threshold=config.gate.embedding_high_threshold,
        nli_threshold=config.gate.nli_threshold,
    )
    try:
        report = runner.run(calibration)
        write_gate_calibration_report(report_path, report)
    except Exception as exc:
        writer.close(status=RunStatus.FAILED, failure_message=str(exc))
        raise
    writer.close()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run pinned local TG-CI gate calibration."
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--artifact-root",
        default=".mem0/gate_calibration_artifacts",
    )
    parser.add_argument(
        "--report",
        default=".mem0/gate_calibration_report.json",
    )
    arguments = parser.parse_args()
    report = run_local_gate_calibration(
        run_id=arguments.run_id,
        artifact_root=arguments.artifact_root,
        report_path=arguments.report,
    )
    print(
        f"{report.calibration_id}: {report.correct}/{report.total} "
        f"at provisional thresholds"
    )


if __name__ == "__main__":
    main()
