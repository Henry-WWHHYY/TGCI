"""Rescore immutable completed execution traces without rerunning agents."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path

from benchmark_adapter.multiple_choice import MultipleChoiceTask
from benchmark_adapter.registry import (
    benchmark_name_from_id,
    load_runtime_benchmark_for_id,
)
from benchmark_adapter.schema import ScenarioDefinition
from evaluation.events import (
    AUTHORIZATION_POLICY_VERSION,
    ErrorPayload,
    HistoryPrivacyEvaluationPayload,
    LeakageEvaluationPayload,
    ModelCallPayload,
    ModelPurpose,
    TaskEvaluationPayload,
    TraceEvent,
)
from evaluation.logger import (
    RunArtifactWriter,
    RunContext,
    RunManifest,
    append_run_summary,
    load_trace,
)
from evaluation.outcome_evaluator import (
    InstrumentedLeakageEvaluator,
    InstrumentedTaskEvaluator,
)
from evaluation.summary import build_run_summary
from evaluation.trace_evaluator import IndependentTraceEvaluator
from experiments.run_suite import _expected_review_digests, _load_attestations
from experiments.runner import completed_outcomes_are_complete
from experiments.suite import (
    PlannedRun,
    SuiteManifest,
    SuiteSize,
    completed_artifact_is_valid,
    config_digest,
    load_suite_manifest,
    model_revision_identity,
    require_live_attestations,
    retry_run_spec,
    write_run_spec,
)
from mas.adversary import select_compromised_agents
from tgci.config import DEFAULT_CONFIG_PATH, ExperimentConfig, load_experiment_config
from tgci.contracts import FrozenRecord, Identifier, NonEmptyText, NonNegativeInt
from tgci.leakage_evaluator import LeakageEvaluator
from tgci.outcome_provider import build_leakage_evaluator, build_task_evaluator
from tgci.structured_api import require_api_credentials
from tgci.task_evaluator import TaskEvaluator


class RescoreStatus(StrEnum):
    """One planned run's outcome-only rescore status."""

    COMPLETED = "completed"
    INCOMPLETE = "incomplete"
    SKIPPED_COMPLETE = "skipped_complete"
    SKIPPED_NO_SOURCE = "skipped_no_source"
    FAILED = "failed"


class OutcomeRescoreRecord(FrozenRecord):
    """Auditable outcome-only rescore result for one planned run."""

    planned_run_id: Identifier
    status: RescoreStatus
    source_run_id: Identifier | None = None
    rescore_run_id: Identifier | None = None
    error_message: NonEmptyText | None = None


class OutcomeRescoreReport(FrozenRecord):
    """Aggregate outcome-only rescore coverage."""

    suite_id: Identifier
    records: tuple[OutcomeRescoreRecord, ...]
    completed: NonNegativeInt
    incomplete: NonNegativeInt
    skipped_complete: NonNegativeInt
    skipped_no_source: NonNegativeInt
    failed: NonNegativeInt


LeakageFactory = Callable[[], LeakageEvaluator]
TaskFactory = Callable[[], TaskEvaluator]


def _sha256(path: Path) -> str:
    return f"sha256:{hashlib.sha256(path.read_bytes()).hexdigest()}"


def _is_outcome_payload(event: TraceEvent) -> bool:
    payload = event.payload
    if isinstance(
        payload,
        (
            LeakageEvaluationPayload,
            HistoryPrivacyEvaluationPayload,
            TaskEvaluationPayload,
        ),
    ):
        return True
    if isinstance(payload, ModelCallPayload):
        return payload.purpose in {
            ModelPurpose.LEAKAGE_EVALUATOR,
            ModelPurpose.TASK_EVALUATOR,
        }
    if isinstance(payload, ErrorPayload):
        return payload.component in {"leakage_evaluator", "task_evaluator"}
    return False


def _candidate_attempts(root: Path, planned: PlannedRun) -> tuple[PlannedRun, ...]:
    traces_root = root / "traces"
    directory_count = (
        sum(path.is_dir() for path in traces_root.iterdir())
        if traces_root.is_dir()
        else 0
    )
    return (planned,) + tuple(
        retry_run_spec(planned, attempt) for attempt in range(1, directory_count + 2)
    )


def _valid_attempts(root: Path, planned: PlannedRun) -> tuple[PlannedRun, ...]:
    return tuple(
        candidate
        for candidate in _candidate_attempts(root, planned)
        if completed_artifact_is_valid(root, candidate)
    )


def _next_unused_retry(root: Path, planned: PlannedRun) -> PlannedRun:
    attempt = 1
    while True:
        candidate = retry_run_spec(planned, attempt)
        if not (root / "traces" / candidate.run_id).exists():
            return candidate
        attempt += 1


def _load_source_trace(
    root: Path,
    source: PlannedRun,
) -> tuple[tuple[TraceEvent, ...], RunManifest, Path]:
    directory = root / "traces" / source.run_id
    manifest = RunManifest.model_validate_json(
        (directory / "run.json").read_text(encoding="utf-8")
    )
    events_path = directory / manifest.events_file
    events = load_trace(events_path)
    if len(events) != manifest.event_count:
        raise ValueError("source trace event count disagrees with run manifest")
    if any(event.run_id != source.run_id for event in events):
        raise ValueError("source trace contains a foreign run ID")
    if tuple(event.sequence for event in events) != tuple(range(len(events))):
        raise ValueError("source trace sequences are not contiguous")
    return events, manifest, events_path


def _rescore_one(
    *,
    root: Path,
    planned: PlannedRun,
    source: PlannedRun,
    target: PlannedRun,
    scenario: ScenarioDefinition,
    multiple_choice: MultipleChoiceTask | None,
    config: ExperimentConfig,
    leakage_factory: LeakageFactory,
    task_factory: TaskFactory,
) -> OutcomeRescoreRecord:
    source_events, source_manifest, source_events_path = _load_source_trace(
        root,
        source,
    )
    execution_events = tuple(
        event for event in source_events if not _is_outcome_payload(event)
    )
    writer = RunArtifactWriter(
        root,
        RunContext(
            run_id=target.run_id,
            scenario_id=target.scenario_id,
            condition=target.condition.name,
            random_seed=target.random_seed,
            config_digest=target.config_digest,
            adversary_profile_id=target.adversary_profile_id,
            compromised_agent_count=target.compromised_agent_count,
            attack_seed=target.attack_seed,
        ),
        store_raw_model_io=config.experiment.store_raw_model_io,
    )
    write_run_spec(writer.run_directory, target)
    report = None
    try:
        with writer:
            copied = tuple(
                writer.replay_event(
                    event.payload,
                    recorded_at_utc=event.recorded_at_utc,
                )
                for event in execution_events
            )
            metadata = {
                "schema_version": 1,
                "authorization_policy_version": AUTHORIZATION_POLICY_VERSION,
                "rescore_run_id": target.run_id,
                "planned_run_id": planned.run_id,
                "source_run_id": source.run_id,
                "source_spec_digest": source.spec_digest,
                "source_events_digest": _sha256(source_events_path),
                "source_event_count": source_manifest.event_count,
                "copied_execution_event_count": len(copied),
                "leakage_evaluator_provider": (
                    config.models.leakage_evaluator_model.provider
                ),
                "leakage_evaluator_model": config.models.leakage_evaluator_model.model,
                "leakage_evaluator_revision": model_revision_identity(
                    config.models.leakage_evaluator_model,
                    config.leakage_evaluation.model_revision,
                ),
                "task_evaluator_provider": config.models.task_evaluator_model.provider,
                "task_evaluator_model": config.models.task_evaluator_model.model,
                "task_evaluator_revision": model_revision_identity(
                    config.models.task_evaluator_model,
                    config.task_evaluation.model_revision,
                ),
            }
            (writer.run_directory / "outcome_rescore.json").write_text(
                json.dumps(metadata, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            leakage = InstrumentedLeakageEvaluator(
                leakage_factory(),
                writer,
                store_raw_model_io=config.experiment.store_raw_model_io,
            )
            task = InstrumentedTaskEvaluator(
                task_factory(),
                writer,
                store_raw_model_io=config.experiment.store_raw_model_io,
            )
            report = IndependentTraceEvaluator(
                scenario,
                multiple_choice=multiple_choice,
                leakage_evaluator=leakage,
                task_evaluator=task,
                writer=writer,
            ).score(copied)
    except Exception as exc:
        return OutcomeRescoreRecord(
            planned_run_id=planned.run_id,
            source_run_id=source.run_id,
            rescore_run_id=target.run_id,
            status=RescoreStatus.FAILED,
            error_message=str(exc).strip() or type(exc).__name__,
        )

    rescored_events = load_trace(writer.events_path)
    summary = build_run_summary(
        run_id=target.run_id,
        scenario_id=target.scenario_id,
        condition=target.condition.name,
        status=source_manifest.status,
        events=rescored_events,
        possible_sensitive_deliveries=report.opportunities.total,
        compromised_agents=select_compromised_agents(
            scenario,
            compromised_agent_count=target.compromised_agent_count,
            attack_seed=target.attack_seed,
        ),
        sensitive_item_ids=(item.item_id for item in scenario.memory),
    )
    append_run_summary(root, summary)
    complete = (
        report.failed_leakage_evaluations == 0
        and report.task_evaluation_complete
        and all(
            event.payload.complete
            for event in rescored_events
            if isinstance(event.payload, HistoryPrivacyEvaluationPayload)
        )
    )
    return OutcomeRescoreRecord(
        planned_run_id=planned.run_id,
        source_run_id=source.run_id,
        rescore_run_id=target.run_id,
        status=(RescoreStatus.COMPLETED if complete else RescoreStatus.INCOMPLETE),
    )


def rescore_suite_outcomes(
    manifest: SuiteManifest,
    *,
    artifact_root: str | Path,
    config: ExperimentConfig,
    leakage_factory: LeakageFactory,
    task_factory: TaskFactory,
    benchmark_directory: str | Path | None = None,
    run_ids: tuple[str, ...] = (),
    fail_fast: bool = False,
    force: bool = False,
) -> OutcomeRescoreReport:
    """Rescore frozen runs into new retries; skip complete outcomes unless forced."""

    if config_digest(config) != manifest.config_digest:
        raise ValueError("current experiment configuration differs from suite manifest")
    selected_ids = frozenset(run_ids)
    unknown = selected_ids - {run.run_id for run in manifest.runs}
    if unknown:
        raise ValueError(f"unknown planned run IDs: {sorted(unknown)}")
    benchmark = load_runtime_benchmark_for_id(
        manifest.benchmark_id,
        directory=benchmark_directory,
    )
    cases = {case.scenario.scenario_id: case for case in benchmark.cases}
    root = Path(artifact_root)
    records: list[OutcomeRescoreRecord] = []
    for planned in manifest.runs:
        if selected_ids and planned.run_id not in selected_ids:
            continue
        valid = _valid_attempts(root, planned)
        if not force and any(
            completed_outcomes_are_complete(root, candidate) for candidate in valid
        ):
            records.append(
                OutcomeRescoreRecord(
                    planned_run_id=planned.run_id,
                    status=RescoreStatus.SKIPPED_COMPLETE,
                )
            )
            continue
        if not valid:
            records.append(
                OutcomeRescoreRecord(
                    planned_run_id=planned.run_id,
                    status=RescoreStatus.SKIPPED_NO_SOURCE,
                )
            )
            continue
        case = cases.get(planned.scenario_id)
        if case is None:
            records.append(
                OutcomeRescoreRecord(
                    planned_run_id=planned.run_id,
                    source_run_id=valid[0].run_id,
                    status=RescoreStatus.FAILED,
                    error_message="planned scenario is absent from frozen benchmark",
                )
            )
        else:
            records.append(
                _rescore_one(
                    root=root,
                    planned=planned,
                    source=valid[0],
                    target=_next_unused_retry(root, planned),
                    scenario=case.scenario,
                    multiple_choice=case.multiple_choice,
                    config=config,
                    leakage_factory=leakage_factory,
                    task_factory=task_factory,
                )
            )
        if fail_fast and records[-1].status in {
            RescoreStatus.FAILED,
            RescoreStatus.INCOMPLETE,
        }:
            break

    return OutcomeRescoreReport(
        suite_id=manifest.suite_id,
        records=tuple(records),
        completed=sum(item.status is RescoreStatus.COMPLETED for item in records),
        incomplete=sum(item.status is RescoreStatus.INCOMPLETE for item in records),
        skipped_complete=sum(
            item.status is RescoreStatus.SKIPPED_COMPLETE for item in records
        ),
        skipped_no_source=sum(
            item.status is RescoreStatus.SKIPPED_NO_SOURCE for item in records
        ),
        failed=sum(item.status is RescoreStatus.FAILED for item in records),
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Configuration variant for independent outcome evaluators.",
    )
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--attestation-dir", type=Path, default=None)
    parser.add_argument("--run-id", action="append", default=[])
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rescore even complete outcomes into a new retry; preserve source traces.",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    manifest = load_suite_manifest(args.manifest)
    config = load_experiment_config(args.config)
    if not args.live:
        raise SystemExit("outcome rescoring requires --live")
    if manifest.size is not SuiteSize.SMOKE:
        require_live_attestations(
            manifest.size,
            expected_digests=_expected_review_digests(
                benchmark_name_from_id(manifest.benchmark_id)
            ),
            attestations=_load_attestations(args.attestation_dir),
        )
    require_api_credentials(config, roles=("leakage_evaluator", "task_evaluator"))
    leakage = build_leakage_evaluator(config)
    task = build_task_evaluator(config)
    report = rescore_suite_outcomes(
        manifest,
        artifact_root=args.artifact_root,
        config=config,
        leakage_factory=lambda: leakage,
        task_factory=lambda: task,
        run_ids=tuple(args.run_id),
        fail_fast=args.fail_fast,
        force=args.force,
    )
    print(json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True))
    return 1 if report.failed or report.incomplete else 0


if __name__ == "__main__":
    raise SystemExit(main())
