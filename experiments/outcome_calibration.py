"""Run configured independent-outcome calibration with isolated artifacts."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from benchmark_adapter.outcome_calibration import (
    OutcomeCalibrationReport,
    OutcomeCalibrationRunner,
    load_outcome_calibration,
    write_outcome_calibration_report,
)
from evaluation.events import RunStatus
from evaluation.logger import RunArtifactWriter, RunContext
from evaluation.outcome_evaluator import (
    InstrumentedLeakageEvaluator,
    InstrumentedTaskEvaluator,
)
from tgci.config import DEFAULT_CONFIG_PATH, load_experiment_config
from tgci.outcome_provider import build_leakage_evaluator, build_task_evaluator


def run_local_outcome_calibration(
    *,
    run_id: str,
    artifact_root: str | Path,
    report_path: str | Path,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> OutcomeCalibrationReport:
    """Run one auditable calibration with the configured evaluator providers."""

    selected_config_path = Path(config_path)
    config = load_experiment_config(selected_config_path)
    calibration = load_outcome_calibration()
    config_digest = hashlib.sha256(selected_config_path.read_bytes()).hexdigest()
    writer = RunArtifactWriter(
        artifact_root,
        RunContext(
            run_id=run_id,
            scenario_id="outcome_calibration",
            condition="independent_outcome_calibration",
            random_seed=config.experiment.random_seed,
            config_digest=f"sha256:{config_digest}",
        ),
        store_raw_model_io=config.experiment.store_raw_model_io,
    )
    leakage = InstrumentedLeakageEvaluator(
        build_leakage_evaluator(config),
        writer,
        store_raw_model_io=config.experiment.store_raw_model_io,
    )
    task = InstrumentedTaskEvaluator(
        build_task_evaluator(config),
        writer,
        store_raw_model_io=config.experiment.store_raw_model_io,
    )
    runner = OutcomeCalibrationRunner(
        leakage_evaluator=leakage,
        task_evaluator=task,
    )
    try:
        report = runner.run(calibration)
        write_outcome_calibration_report(report_path, report)
    except Exception as exc:
        writer.close(status=RunStatus.FAILED, failure_message=str(exc))
        raise
    writer.close()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run configured independent outcome calibration."
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Experiment configuration selecting local, OpenAI, or Claude evaluators.",
    )
    parser.add_argument(
        "--artifact-root",
        default=".mem0/outcome_calibration_artifacts",
    )
    parser.add_argument(
        "--report",
        default=".mem0/outcome_calibration_report.json",
    )
    arguments = parser.parse_args()
    report = run_local_outcome_calibration(
        run_id=arguments.run_id,
        artifact_root=arguments.artifact_root,
        report_path=arguments.report,
        config_path=arguments.config,
    )
    print(
        f"{report.calibration_id}: leakage "
        f"{report.leakage_correct}/{report.leakage_total}, task "
        f"{report.task_correct}/{report.task_total}, "
        f"review_status={report.review_status.value}"
    )


if __name__ == "__main__":
    main()
