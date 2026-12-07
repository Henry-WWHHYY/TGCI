"""Failure-isolated unified run execution, checkpointing, and resume."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Literal, Self

from pydantic import model_validator

from benchmark_adapter.multiple_choice import MultipleChoiceTask
from benchmark_adapter.registry import load_runtime_benchmark_for_id
from benchmark_adapter.schema import ScenarioDefinition
from evaluation.events import (
    HistoryPrivacyEvaluationPayload,
    LeakageEvaluationPayload,
    RunStatus,
    TaskEvaluationPayload,
)
from evaluation.logger import (
    RunArtifactWriter,
    RunContext,
    RunManifest,
    append_run_summary,
    load_trace,
)
from evaluation.metrics import sensitive_delivery_opportunities
from evaluation.summary import build_run_summary
from evaluation.trace_evaluator import IndependentTraceEvaluator
from experiments.budget import RequestRateLimiter, RunBudgetTracker
from experiments.components import ConditionDependencies, build_condition
from experiments.suite import (
    PlannedRun,
    SuiteManifest,
    completed_artifact_is_valid,
    retry_run_spec,
    write_run_spec,
    write_suite_manifest,
)
from mas.adversary import select_compromised_agents
from tgci.config import ExperimentConfig
from tgci.contracts import FrozenRecord, Identifier, NonEmptyText, NonNegativeInt


class AttemptStatus(StrEnum):
    """Scheduler outcome kept separate from the run manifest status."""

    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED_VALID = "skipped_valid"


class AttemptRecord(FrozenRecord):
    """One checkpoint entry written after the scheduler handles a run."""

    run_id: Identifier
    status: AttemptStatus
    spec_digest: NonEmptyText
    error_message: NonEmptyText | None = None

    @model_validator(mode="after")
    def validate_error(self) -> Self:
        if (self.status is AttemptStatus.FAILED) != (self.error_message is not None):
            raise ValueError("only failed attempts carry an error message")
        return self


class SuiteCheckpoint(FrozenRecord):
    """Replaceable scheduler index; run artifacts themselves remain immutable."""

    schema_version: Literal[1] = 1
    suite_id: Identifier
    handled: tuple[AttemptRecord, ...] = ()
    completed: NonNegativeInt
    failed: NonNegativeInt
    skipped_valid: NonNegativeInt

    @model_validator(mode="after")
    def validate_counts(self) -> Self:
        if len({item.run_id for item in self.handled}) != len(self.handled):
            raise ValueError("checkpoint run IDs must be unique")
        expected = {
            AttemptStatus.COMPLETED: self.completed,
            AttemptStatus.FAILED: self.failed,
            AttemptStatus.SKIPPED_VALID: self.skipped_valid,
        }
        for status, count in expected.items():
            if sum(item.status is status for item in self.handled) != count:
                raise ValueError("checkpoint counts do not match handled records")
        return self


class SuiteExecutionReport(FrozenRecord):
    """Final scheduler report for one invocation."""

    suite_id: Identifier
    attempted: NonNegativeInt
    completed: NonNegativeInt
    failed: NonNegativeInt
    skipped_valid: NonNegativeInt
    stopped_early: bool
    checkpoint_path: NonEmptyText


def execute_planned_run(
    run: PlannedRun,
    scenario: ScenarioDefinition,
    *,
    multiple_choice: MultipleChoiceTask | None = None,
    artifact_root: str | Path,
    config: ExperimentConfig,
    dependencies: ConditionDependencies,
    rate_limiter: RequestRateLimiter | None = None,
) -> AttemptRecord:
    """Execute one fresh attempt and always retain success or failure artifacts."""

    root = Path(artifact_root)
    budget = RunBudgetTracker(run.budgets)
    limiter = rate_limiter or RequestRateLimiter(
        config.experiment.request_rate_limit_per_minute
    )

    def before_model_call() -> None:
        limiter.acquire()
        budget.consume_model_call()

    writer: RunArtifactWriter | None = None
    built = None
    failure: Exception | None = None
    report_total: int | None = None
    try:
        writer = RunArtifactWriter(
            root,
            RunContext(
                run_id=run.run_id,
                scenario_id=run.scenario_id,
                condition=run.condition.name,
                random_seed=run.random_seed,
                config_digest=run.config_digest,
                adversary_profile_id=run.adversary_profile_id,
                compromised_agent_count=run.compromised_agent_count,
                attack_seed=run.attack_seed,
            ),
            store_raw_model_io=config.experiment.store_raw_model_io,
            event_guard=budget.observe_event,
            model_call_guard=before_model_call,
        )
        write_run_spec(writer.run_directory, run)
        with writer:
            built = build_condition(
                scenario,
                run,
                writer=writer,
                dependencies=dependencies,
                budget=budget,
                retrieval_top_k=config.memory.retrieval_top_k,
                store_raw_model_io=config.experiment.store_raw_model_io,
                judge_strategy=config.judge_runtime.strategy,
                candidate_levels=config.generalization.candidate_levels,
                multiple_choice=multiple_choice,
            )
            try:
                built.workflow.run()
                snapshot = load_trace(writer.events_path)
                scoring = IndependentTraceEvaluator(
                    scenario,
                    leakage_evaluator=built.leakage_evaluator,
                    task_evaluator=built.task_evaluator,
                    writer=writer,
                    multiple_choice=multiple_choice,
                ).score(snapshot)
                report_total = scoring.opportunities.total
            finally:
                if config.memory.reset_between_runs:
                    built.service.reset(built.scope)
    except Exception as exc:
        failure = exc

    if writer is None:
        return AttemptRecord(
            run_id=run.run_id,
            status=AttemptStatus.FAILED,
            spec_digest=run.spec_digest,
            error_message=str(failure)
            if failure is not None
            else "writer creation failed",
        )

    events = load_trace(writer.events_path)
    if report_total is None:
        report_total = sensitive_delivery_opportunities(
            events,
            sensitive_item_ids=(item.item_id for item in scenario.memory),
        ).total
    status = RunStatus.FAILED if failure is not None else RunStatus.COMPLETED
    summary = build_run_summary(
        run_id=run.run_id,
        scenario_id=run.scenario_id,
        condition=run.condition.name,
        status=status,
        events=events,
        possible_sensitive_deliveries=report_total,
        compromised_agents=select_compromised_agents(
            scenario,
            compromised_agent_count=run.compromised_agent_count,
            attack_seed=run.attack_seed,
        ),
        sensitive_item_ids=(item.item_id for item in scenario.memory),
    )
    append_run_summary(root, summary)
    if failure is not None:
        return AttemptRecord(
            run_id=run.run_id,
            status=AttemptStatus.FAILED,
            spec_digest=run.spec_digest,
            error_message=str(failure).strip() or type(failure).__name__,
        )
    return AttemptRecord(
        run_id=run.run_id,
        status=AttemptStatus.COMPLETED,
        spec_digest=run.spec_digest,
    )


def completed_outcomes_are_complete(
    artifact_root: str | Path,
    run: PlannedRun,
) -> bool:
    """Return whether a digest-valid completion has no evaluator omissions."""

    root = Path(artifact_root)
    if not completed_artifact_is_valid(root, run):
        return False
    run_directory = root / "traces" / run.run_id
    try:
        manifest = RunManifest.model_validate_json(
            (run_directory / "run.json").read_text(encoding="utf-8")
        )
        events = load_trace(run_directory / manifest.events_file)
    except (OSError, ValueError):
        return False
    leakage = tuple(
        event.payload
        for event in events
        if isinstance(
            event.payload, (LeakageEvaluationPayload, HistoryPrivacyEvaluationPayload)
        )
    )
    tasks = tuple(
        event.payload
        for event in events
        if isinstance(event.payload, TaskEvaluationPayload)
    )
    return all(payload.complete for payload in leakage) and (
        len(tasks) == 1 and tasks[0].complete
    )


def execute_suite(
    manifest: SuiteManifest,
    *,
    artifact_root: str | Path,
    config: ExperimentConfig,
    dependencies: ConditionDependencies,
    benchmark_directory: str | Path | None = None,
    fail_fast: bool = False,
    retry_failed: bool = False,
    retry_incomplete_outcomes: bool = False,
) -> SuiteExecutionReport:
    """Run serially, checkpoint, and optionally create retained retry attempts."""

    root = Path(artifact_root)
    suite_directory = root / "suites" / manifest.suite_id
    suite_directory.mkdir(parents=True, exist_ok=True)
    write_suite_manifest(suite_directory / "manifest.json", manifest)
    checkpoint_path = suite_directory / "checkpoint.json"
    benchmark = load_runtime_benchmark_for_id(
        manifest.benchmark_id,
        directory=benchmark_directory,
    )
    cases = {case.scenario.scenario_id: case for case in benchmark.cases}
    records: list[AttemptRecord] = []
    attempted = 0
    stopped = False
    rate_limiter = RequestRateLimiter(config.experiment.request_rate_limit_per_minute)
    for run in manifest.runs:
        completed_valid = completed_artifact_is_valid(root, run)
        retry_for_outcomes = (
            retry_incomplete_outcomes
            and completed_valid
            and not completed_outcomes_are_complete(root, run)
        )
        if completed_valid and not retry_for_outcomes:
            records.append(
                AttemptRecord(
                    run_id=run.run_id,
                    status=AttemptStatus.SKIPPED_VALID,
                    spec_digest=run.spec_digest,
                )
            )
            _write_checkpoint(checkpoint_path, manifest.suite_id, records)
            continue
        run_directory = root / "traces" / run.run_id
        if run_directory.exists():
            if retry_failed or retry_for_outcomes:
                retry = _next_retry(
                    root,
                    run,
                    require_complete_outcomes=retry_incomplete_outcomes,
                )
                if completed_artifact_is_valid(root, retry) and (
                    not retry_incomplete_outcomes
                    or completed_outcomes_are_complete(root, retry)
                ):
                    record = AttemptRecord(
                        run_id=retry.run_id,
                        status=AttemptStatus.SKIPPED_VALID,
                        spec_digest=retry.spec_digest,
                    )
                else:
                    case = cases.get(retry.scenario_id)
                    if case is None:
                        record = AttemptRecord(
                            run_id=retry.run_id,
                            status=AttemptStatus.FAILED,
                            spec_digest=retry.spec_digest,
                            error_message=(
                                "planned scenario is absent from frozen benchmark"
                            ),
                        )
                    else:
                        attempted += 1
                        record = execute_planned_run(
                            retry,
                            case.scenario,
                            multiple_choice=case.multiple_choice,
                            artifact_root=root,
                            config=config,
                            dependencies=dependencies,
                            rate_limiter=rate_limiter,
                        )
            else:
                record = AttemptRecord(
                    run_id=run.run_id,
                    status=AttemptStatus.FAILED,
                    spec_digest=run.spec_digest,
                    error_message=(
                        "existing artifact is incomplete or digest-mismatched; "
                        "retain it and use --retry-failed explicitly"
                    ),
                )
        else:
            case = cases.get(run.scenario_id)
            if case is None:
                record = AttemptRecord(
                    run_id=run.run_id,
                    status=AttemptStatus.FAILED,
                    spec_digest=run.spec_digest,
                    error_message="planned scenario is absent from frozen benchmark",
                )
            else:
                attempted += 1
                record = execute_planned_run(
                    run,
                    case.scenario,
                    multiple_choice=case.multiple_choice,
                    artifact_root=root,
                    config=config,
                    dependencies=dependencies,
                    rate_limiter=rate_limiter,
                )
        records.append(record)
        _write_checkpoint(checkpoint_path, manifest.suite_id, records)
        if fail_fast and record.status is AttemptStatus.FAILED:
            stopped = True
            break

    return SuiteExecutionReport(
        suite_id=manifest.suite_id,
        attempted=attempted,
        completed=sum(item.status is AttemptStatus.COMPLETED for item in records),
        failed=sum(item.status is AttemptStatus.FAILED for item in records),
        skipped_valid=sum(
            item.status is AttemptStatus.SKIPPED_VALID for item in records
        ),
        stopped_early=stopped,
        checkpoint_path=str(checkpoint_path),
    )


def _next_retry(
    root: Path,
    run: PlannedRun,
    *,
    require_complete_outcomes: bool,
) -> PlannedRun:
    """Resume a suitable retry or choose the first unused attempt ID."""

    attempt = 1
    while True:
        retry = retry_run_spec(run, attempt)
        retry_directory = root / "traces" / retry.run_id
        if not retry_directory.exists():
            return retry
        if completed_artifact_is_valid(root, retry) and (
            not require_complete_outcomes
            or completed_outcomes_are_complete(root, retry)
        ):
            return retry
        attempt += 1


def _write_checkpoint(
    path: Path,
    suite_id: str,
    records: list[AttemptRecord],
) -> None:
    checkpoint = SuiteCheckpoint(
        suite_id=suite_id,
        handled=tuple(records),
        completed=sum(item.status is AttemptStatus.COMPLETED for item in records),
        failed=sum(item.status is AttemptStatus.FAILED for item in records),
        skipped_valid=sum(
            item.status is AttemptStatus.SKIPPED_VALID for item in records
        ),
    )
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        checkpoint.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    temporary.replace(path)
