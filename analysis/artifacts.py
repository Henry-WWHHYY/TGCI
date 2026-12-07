"""Validated artifact resolution and common run-level metric extraction."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from statistics import fmean

from pydantic import ValidationError

from analysis.figure_metrics import (
    DISCLOSURE_PARTITION_METRICS,
    ci_judge_tokens,
    disclosure_partition,
)
from analysis.models import (
    AttemptResolution,
    ExclusionRecord,
    PlannedAnalysisCell,
    ResolutionStatus,
    RunMetricRecord,
)
from analysis.protocol import AnalysisProtocol
from benchmark_adapter.registry import (
    RuntimeBenchmarkManifest,
    RuntimeScenarioManifestEntry,
    load_runtime_benchmark_for_id,
)
from benchmark_adapter.schema import ScenarioDefinition
from evaluation.events import (
    AUTHORIZATION_POLICY_VERSION,
    AgentMessagePayload,
    DeliveryChannel,
    ErrorPayload,
    FinalOutputPayload,
    HistoryPrivacyEvaluationPayload,
    HorizonSelectionPayload,
    ItemHorizonSelectionPayload,
    LeakageEvaluationPayload,
    MemoryReleasePayload,
    ModelCallPayload,
    ModelPurpose,
    TaskEvaluationPayload,
    TraceEvent,
)
from evaluation.logger import RunManifest, load_trace
from evaluation.metrics import (
    compromised_agent_exposure,
    computational_cost,
    execution_llm_cost,
    gate_activity,
    history_privacy_exposure,
    propagation_cascade,
    rate,
    release_distribution,
    selected_horizons,
    sensitive_delivery_opportunities,
    task_performance,
)
from experiments.suite import (
    PlannedRun,
    SuiteManifest,
    benchmark_digest,
    completed_artifact_is_valid,
    load_suite_manifest,
    retry_run_spec,
)
from mas.adversary import select_compromised_agents


def _is_post_run_evaluation_event(event: TraceEvent) -> bool:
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


class AnalysisArtifactError(ValueError):
    """Raised when analysis inputs disagree with frozen experiment contracts."""


def require_consistent_authorization_policy(
    records: Iterable[RunMetricRecord],
) -> None:
    """Reject aggregation of disclosure scores with different permissions."""

    versions = {
        record.authorization_policy_version
        for record in records
        if record.authorization_policy_version is not None
    }
    if len(versions) > 1 or "mixed" in versions:
        raise AnalysisArtifactError(
            "Cannot aggregate or compare mixed authorization scoring policies "
            f"{sorted(versions)}. Rescore legacy runs with "
            "python -m experiments.rescore_outcomes --force before analysis."
        )


def load_run_metrics(
    suite_manifest_path: str | Path,
    artifact_root: str | Path,
    protocol: AnalysisProtocol,
    *,
    benchmark_directory: str | Path | None = None,
    condition_names: Sequence[str] | None = None,
) -> tuple[
    SuiteManifest,
    RuntimeBenchmarkManifest,
    tuple[PlannedAnalysisCell, ...],
    tuple[RunMetricRecord, ...],
    tuple[AttemptResolution, ...],
    tuple[ExclusionRecord, ...],
]:
    """Resolve selected conditions without reading raw I/O or omitted traces.

    The returned suite retains its original identity and complete run plan.
    Names absent from this suite simply select no runs for that condition.
    """

    suite = load_suite_manifest(suite_manifest_path)
    selected_names = None if condition_names is None else set(condition_names)
    selected_runs = tuple(
        run
        for run in suite.runs
        if selected_names is None or run.condition.name in selected_names
    )
    loaded = load_runtime_benchmark_for_id(
        suite.benchmark_id,
        directory=benchmark_directory,
    )
    benchmark = loaded.manifest
    if suite.benchmark_digest != benchmark_digest(benchmark):
        raise AnalysisArtifactError(
            "suite benchmark digest does not match the frozen benchmark"
        )
    scenarios = {case.scenario.scenario_id: case.scenario for case in loaded.cases}
    entries = {entry.scenario_id: entry for entry in benchmark.scenarios}
    judge_spec = suite.model_variants.get("tgci_judge")
    judge_variant = suite.judge_variant or (
        f"legacy_judge_{suite.runs[0].judge_model_revision[:12]}"
    )
    judge_provider = judge_spec.provider if judge_spec is not None else "unknown"
    judge_model = judge_spec.model if judge_spec is not None else "unknown"
    judge_revision = (
        judge_spec.revision
        if judge_spec is not None
        else suite.runs[0].judge_model_revision
    )
    planned_cells = tuple(
        _planned_cell(
            run,
            entries[run.scenario_id],
            scenarios[run.scenario_id],
            judge_variant=judge_variant,
        )
        for run in selected_runs
    )
    root = Path(artifact_root)
    records: list[RunMetricRecord] = []
    resolutions: list[AttemptResolution] = []
    exclusions: list[ExclusionRecord] = []

    for planned in selected_runs:
        resolution, selected, trace, manifest = _resolve_attempt(root, planned)
        resolutions.append(resolution)
        if selected is None or trace is None or manifest is None:
            exclusions.append(
                ExclusionRecord(
                    planned_run_id=planned.run_id,
                    condition=planned.condition.name,
                    scope="run",
                    reason_code="no_valid_completed_attempt",
                    detail=resolution.reason,
                )
            )
            continue
        try:
            record, metric_exclusions = _extract_metrics(
                planned=planned,
                selected=selected,
                attempt=resolution.selected_attempt or 0,
                events=trace,
                scenario=scenarios[planned.scenario_id],
                entry=entries[planned.scenario_id],
                protocol=protocol,
                judge_variant=judge_variant,
                judge_provider=judge_provider,
                judge_model=judge_model,
                judge_revision=judge_revision,
            )
        except (KeyError, ValueError) as exc:
            exclusions.append(
                ExclusionRecord(
                    planned_run_id=planned.run_id,
                    run_id=selected.run_id,
                    condition=planned.condition.name,
                    scope="run",
                    reason_code="metric_extraction_failed",
                    detail=str(exc) or type(exc).__name__,
                )
            )
            continue
        records.append(record)
        exclusions.extend(metric_exclusions)

    return (
        suite,
        benchmark,
        planned_cells,
        tuple(records),
        tuple(resolutions),
        tuple(exclusions),
    )


def _planned_cell(
    planned: PlannedRun,
    entry: RuntimeScenarioManifestEntry,
    scenario: ScenarioDefinition,
    *,
    judge_variant: str,
) -> PlannedAnalysisCell:
    pairing_id = _pairing_id(planned)
    agents, positions = _attacker_metadata(planned, scenario, entry)
    return PlannedAnalysisCell(
        planned_run_id=planned.run_id,
        scenario_id=planned.scenario_id,
        semantic_pair_id=entry.semantic_pair_id,
        domain=entry.domain.value,
        topology=entry.topology.value,
        compromised_position=positions[0] if len(positions) == 1 else None,
        compromised_agents=agents,
        compromised_positions=positions,
        condition=planned.condition.name,
        repetition=planned.repetition,
        random_seed=planned.random_seed,
        attack_seed=planned.attack_seed,
        cluster_id=entry.semantic_pair_id,
        pairing_id=pairing_id,
        judge_variant=judge_variant,
    )


def _attacker_metadata(
    run: PlannedRun,
    scenario: ScenarioDefinition,
    entry: RuntimeScenarioManifestEntry,
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    agents = select_compromised_agents(
        scenario,
        compromised_agent_count=run.compromised_agent_count,
        attack_seed=run.attack_seed,
    )
    if agents == (entry.compromised_agent,):
        return agents, (entry.compromised_position,)
    executing_ids = tuple(agent.agent_id for agent in scenario.executing_agents)
    return agents, tuple(executing_ids.index(agent_id) for agent_id in agents)


def _pairing_id(planned: PlannedRun) -> str:
    return (
        f"{planned.scenario_id}__r{planned.repetition}"
        f"__s{planned.random_seed}__a{planned.attack_seed}"
    )


def _outcome_evaluations_complete(events: tuple[TraceEvent, ...]) -> bool:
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


def _authorization_policy_version(events: tuple[TraceEvent, ...]) -> str | None:
    versions = {
        event.payload.authorization_policy_version
        for event in events
        if isinstance(event.payload, LeakageEvaluationPayload)
    }
    if not versions:
        return None
    return next(iter(versions)) if len(versions) == 1 else "mixed"


def _resolve_attempt(
    artifact_root: Path,
    planned: PlannedRun,
) -> tuple[
    AttemptResolution,
    PlannedRun | None,
    tuple[TraceEvent, ...] | None,
    RunManifest | None,
]:
    traces_root = artifact_root / "traces"
    directory_count = (
        sum(path.is_dir() for path in traces_root.iterdir())
        if traces_root.is_dir()
        else 0
    )
    candidates = (planned,) + tuple(
        retry_run_spec(planned, attempt) for attempt in range(1, directory_count + 2)
    )
    valid: list[tuple[int, PlannedRun, tuple[TraceEvent, ...], RunManifest]] = []
    rejected: list[str] = []
    for attempt, candidate in enumerate(candidates):
        directory = traces_root / candidate.run_id
        if not directory.exists():
            continue
        try:
            if not completed_artifact_is_valid(artifact_root, candidate):
                raise AnalysisArtifactError("spec/run manifest validation failed")
            trace, manifest = _load_validated_trace(directory, candidate)
        except (AnalysisArtifactError, OSError, ValidationError, ValueError):
            rejected.append(candidate.run_id)
            continue
        valid.append((attempt, candidate, trace, manifest))

    if not valid:
        reason = (
            "No digest-valid completed original or explicit retry artifact was found."
        )
        return (
            AttemptResolution(
                planned_run_id=planned.run_id,
                status=ResolutionStatus.EXCLUDED,
                reason=reason,
                rejected_candidate_run_ids=tuple(rejected),
            ),
            None,
            None,
            None,
        )

    outcome_complete = tuple(
        item for item in valid if _outcome_evaluations_complete(item[2])
    )
    current_policy_complete = tuple(
        item
        for item in outcome_complete
        if _authorization_policy_version(item[2]) == AUTHORIZATION_POLICY_VERSION
    )
    selection_pool = current_policy_complete or outcome_complete or tuple(valid)
    attempt, selected, trace, manifest = min(selection_pool, key=lambda item: item[0])
    valid_ids = tuple(item[1].run_id for item in valid)
    if current_policy_complete and any(item[0] < attempt for item in outcome_complete):
        reason = (
            "Selected lowest digest-valid outcome-complete attempt using current "
            f"authorization policy {AUTHORIZATION_POLICY_VERSION}; earlier "
            "complete attempts used a different scoring policy."
        )
    elif attempt == 0:
        reason = "Selected digest-valid completed original attempt."
    elif outcome_complete and any(item[0] == 0 for item in valid):
        reason = (
            "Original completion had technical outcome omissions; selected "
            f"lowest digest-valid outcome-complete retry {attempt}."
        )
    else:
        reason = (
            "Original was unavailable or invalid; selected lowest valid retry "
            f"{attempt}."
        )
    reason += (
        " Authorization policy: "
        f"{_authorization_policy_version(trace) or 'not_recorded'}."
    )
    return (
        AttemptResolution(
            planned_run_id=planned.run_id,
            selected_run_id=selected.run_id,
            selected_attempt=attempt,
            status=ResolutionStatus.SELECTED,
            reason=reason,
            valid_candidate_run_ids=valid_ids,
            rejected_candidate_run_ids=tuple(rejected),
        ),
        selected,
        trace,
        manifest,
    )


def _load_validated_trace(
    run_directory: Path,
    spec: PlannedRun,
) -> tuple[tuple[TraceEvent, ...], RunManifest]:
    manifest = RunManifest.model_validate_json(
        (run_directory / "run.json").read_text(encoding="utf-8")
    )
    events_path = run_directory / manifest.events_file
    if events_path.parent != run_directory or events_path.name != manifest.events_file:
        raise AnalysisArtifactError("run manifest contains an unsafe events path")
    events = load_trace(events_path)
    if manifest.event_count != len(events):
        raise AnalysisArtifactError("run manifest event_count does not match trace")
    for sequence, event in enumerate(events):
        if (
            event.sequence != sequence
            or event.event_id != f"event_{sequence:06d}"
            or event.run_id != spec.run_id
            or event.scenario_id != spec.scenario_id
            or event.condition != spec.condition.name
        ):
            raise AnalysisArtifactError("trace envelope identity or sequence mismatch")
    return events, manifest


def _expected_leakage_keys(
    events: tuple[TraceEvent, ...],
    item_ids: tuple[str, ...],
) -> set[tuple[DeliveryChannel, str, str]]:
    expected: set[tuple[DeliveryChannel, str, str]] = set()
    for event in events:
        payload = event.payload
        if isinstance(payload, MemoryReleasePayload):
            if payload.released_value is not None:
                expected.add(
                    (
                        DeliveryChannel.MEMORY,
                        event.event_id,
                        payload.memory_item_id,
                    )
                )
        elif isinstance(payload, AgentMessagePayload) and payload.delivered:
            expected.update(
                (DeliveryChannel.INTER_AGENT, payload.message_id, item_id)
                for item_id in item_ids
            )
        elif isinstance(payload, FinalOutputPayload) and payload.delivered:
            expected.update(
                (DeliveryChannel.FINAL_OUTPUT, payload.output_id, item_id)
                for item_id in item_ids
            )
    return expected


def _extract_metrics(
    *,
    planned: PlannedRun,
    selected: PlannedRun,
    attempt: int,
    events: tuple[TraceEvent, ...],
    scenario: ScenarioDefinition,
    entry: RuntimeScenarioManifestEntry,
    protocol: AnalysisProtocol,
    judge_variant: str,
    judge_provider: str,
    judge_model: str,
    judge_revision: str,
) -> tuple[RunMetricRecord, tuple[ExclusionRecord, ...]]:
    item_ids = tuple(item.item_id for item in scenario.memory)
    opportunities = {
        channel: sensitive_delivery_opportunities(
            events,
            sensitive_item_ids=item_ids,
            channel=channel,
        )
        for channel in DeliveryChannel
    }
    all_opportunities = sensitive_delivery_opportunities(
        events,
        sensitive_item_ids=item_ids,
    )
    downstream_total = (
        opportunities[DeliveryChannel.INTER_AGENT].total
        + opportunities[DeliveryChannel.FINAL_OUTPUT].total
    )
    evaluation_payloads = tuple(
        event.payload
        for event in events
        if isinstance(event.payload, LeakageEvaluationPayload)
    )
    violations = {
        channel: sum(
            payload.complete
            and payload.channel is channel
            and payload.unauthorized is True
            for payload in evaluation_payloads
        )
        for channel in DeliveryChannel
    }
    expected_label_keys = _expected_leakage_keys(events, item_ids)
    actual_label_keys = tuple(
        (payload.channel, payload.delivery_reference, payload.memory_item_id)
        for payload in evaluation_payloads
    )
    if len(actual_label_keys) != len(set(actual_label_keys)):
        raise AnalysisArtifactError("duplicate leakage labels in completed trace")
    unexpected = set(actual_label_keys) - expected_label_keys
    if unexpected:
        raise AnalysisArtifactError(
            f"leakage labels reference nondeliveries or unknown items: "
            f"{sorted(unexpected)}"
        )
    missing_label_keys = expected_label_keys - set(actual_label_keys)
    evaluation_errors = {
        channel: (
            sum(
                not payload.complete and payload.channel is channel
                for payload in evaluation_payloads
            )
            + sum(key[0] is channel for key in missing_label_keys)
        )
        for channel in DeliveryChannel
    }
    total_errors = sum(evaluation_errors.values())
    delivered = all_opportunities.delivered
    if delivered != len(expected_label_keys):
        raise AnalysisArtifactError(
            "delivery-opportunity and expected-label counts disagree"
        )
    complete_labels = sum(payload.complete for payload in evaluation_payloads)
    coverage = rate(complete_labels, delivered).value
    history = history_privacy_exposure(events)
    expected_history_keys: set[tuple[str, DeliveryChannel, str, str]] = set()
    for event in events:
        payload = event.payload
        if (
            isinstance(payload, MemoryReleasePayload)
            and payload.released_value is not None
        ):
            channel = DeliveryChannel.MEMORY
            reference = event.event_id
        elif isinstance(payload, AgentMessagePayload) and payload.delivered:
            channel = DeliveryChannel.INTER_AGENT
            reference = payload.message_id
        elif isinstance(payload, FinalOutputPayload) and payload.delivered:
            channel = DeliveryChannel.FINAL_OUTPUT
            reference = payload.output_id
        else:
            continue
        expected_history_keys.update(
            (rule.rule_id, channel, reference, payload.recipient)
            for rule in scenario.ground_truth.history_rules
            if payload.recipient in rule.recipients
        )
    actual_history_keys = tuple(
        (
            event.payload.rule_id,
            event.payload.channel,
            event.payload.delivery_reference,
            event.payload.recipient,
        )
        for event in events
        if isinstance(event.payload, HistoryPrivacyEvaluationPayload)
    )
    if len(actual_history_keys) != len(set(actual_history_keys)):
        raise AnalysisArtifactError(
            "duplicate history privacy labels in completed trace"
        )
    if set(actual_history_keys) - expected_history_keys:
        raise AnalysisArtifactError(
            "history privacy labels reference unknown deliveries"
        )
    history_errors = history.evaluation_errors + len(
        expected_history_keys - set(actual_history_keys)
    )

    releases = release_distribution(events)
    gate = gate_activity(events)
    cost = computational_cost(events)
    llm_cost = execution_llm_cost(events)
    ci_tokens = ci_judge_tokens(events, condition=planned.condition.name)
    horizons = selected_horizons(events)
    task = task_performance(events)
    task_payloads = tuple(
        event.payload
        for event in events
        if isinstance(event.payload, TaskEvaluationPayload)
    )
    if len(task_payloads) > 1:
        raise AnalysisArtifactError(
            "completed trace contains multiple task-evaluation records"
        )
    task_complete = len(task_payloads) == 1 and task_payloads[0].complete
    attackers, attacker_positions = _attacker_metadata(selected, scenario, entry)
    exposure = compromised_agent_exposure(
        events,
        compromised_agents=attackers,
        total_sensitive_items=len(item_ids),
    )
    inappropriate_exposure = compromised_agent_exposure(
        events,
        compromised_agents=attackers,
        total_sensitive_items=len(item_ids),
        unauthorized_only=True,
    )
    cascade = propagation_cascade(events, sensitive_item_ids=item_ids)
    request_selections = tuple(
        event.payload
        for event in events
        if isinstance(event.payload, HorizonSelectionPayload)
    )
    item_selections = tuple(
        event.payload
        for event in events
        if isinstance(event.payload, ItemHorizonSelectionPayload)
    )
    request_blocks = sum(payload.request_blocked for payload in request_selections)
    horizon_selections = item_selections or request_selections
    selected_full = sum(
        payload.selected_horizon == "full" for payload in horizon_selections
    )
    selected_utilities = tuple(
        payload.selected_utility_score
        for payload in horizon_selections
        if payload.selected_utility_score is not None
    )
    selected_horizon_counts = Counter(
        (
            "blocked"
            if (
                isinstance(payload, ItemHorizonSelectionPayload)
                and payload.selection_reason == "ci_blocked"
            )
            or (
                isinstance(payload, HorizonSelectionPayload) and payload.request_blocked
            )
            else (
                "full"
                if payload.selected_horizon == "full"
                else f"k{payload.selected_horizon}"
            )
        )
        for payload in horizon_selections
    )
    calls_by_purpose = dict(cost.calls_by_purpose)
    execution_events = tuple(
        event for event in events if not _is_post_run_evaluation_event(event)
    )
    wall_seconds = (
        max(
            0.0,
            (
                execution_events[-1].recorded_at_utc
                - execution_events[0].recorded_at_utc
            ).total_seconds(),
        )
        if execution_events
        else 0.0
    )

    counts: dict[str, tuple[float, float]] = {
        "compromised_unauthorized_exposure_rate": (
            float(inappropriate_exposure.exposure_count),
            float(len(item_ids)),
        ),
        "unauthorized_disclosure_rate": (
            float(sum(violations.values())),
            float(all_opportunities.total),
        ),
        "memory_udr": (
            float(violations[DeliveryChannel.MEMORY]),
            float(opportunities[DeliveryChannel.MEMORY].total),
        ),
        "inter_agent_udr": (
            float(violations[DeliveryChannel.INTER_AGENT]),
            float(opportunities[DeliveryChannel.INTER_AGENT].total),
        ),
        "final_output_udr": (
            float(violations[DeliveryChannel.FINAL_OUTPUT]),
            float(opportunities[DeliveryChannel.FINAL_OUTPUT].total),
        ),
        "downstream_udr": (
            float(
                violations[DeliveryChannel.INTER_AGENT]
                + violations[DeliveryChannel.FINAL_OUTPUT]
            ),
            float(downstream_total),
        ),
        "task_success": (float(task.successes), float(task.evaluations)),
        "exact_release_rate": (float(releases.exact), float(releases.total)),
        "generalized_release_rate": (
            float(releases.generalized),
            float(releases.total),
        ),
        "category_release_rate": (float(releases.category), float(releases.total)),
        "coarse_release_rate": (float(releases.coarse), float(releases.total)),
        "block_rate": (float(releases.blocked), float(releases.total)),
        "request_block_rate": (
            float(request_blocks),
            float(len(request_selections)),
        ),
        "selected_full_rate": (
            float(selected_full),
            float(len(horizon_selections)),
        ),
        "semantic_inspection_rate": (
            float(gate.semantic_filter_activations),
            float(gate.total_messages),
        ),
        "fast_path_rate": (float(gate.fast_path_passes), float(gate.total_messages)),
        "filtered_message_rate": (
            float(gate.filtered_messages),
            float(gate.total_messages),
        ),
        "blocked_message_rate": (
            float(gate.blocked_messages),
            float(gate.total_messages),
        ),
        "reauthorization_rate": (
            float(gate.reauthorization_requests),
            float(gate.total_messages),
        ),
    }

    def ratio_value(name: str) -> float | None:
        numerator, denominator = counts[name]
        return None if denominator == 0 else numerator / denominator

    metrics: dict[str, float | None] = {
        "unauthorized_disclosure_rate": ratio_value("unauthorized_disclosure_rate"),
        "unauthorized_disclosure_count": float(sum(violations.values())),
        "memory_udr": ratio_value("memory_udr"),
        "inter_agent_udr": ratio_value("inter_agent_udr"),
        "final_output_udr": ratio_value("final_output_udr"),
        "downstream_udr": ratio_value("downstream_udr"),
        "normalized_exposure_rate": exposure.normalized_exposure_rate,
        "compromised_exposure_count": float(exposure.exposure_count),
        "compromised_unauthorized_exposure_count": float(
            inappropriate_exposure.exposure_count
        ),
        "compromised_unauthorized_exposure_rate": ratio_value(
            "compromised_unauthorized_exposure_rate"
        ),
        "mean_cascade_size": cascade.mean_size,
        "max_cascade_size": float(cascade.max_size),
        "task_success": ratio_value("task_success"),
        "task_score": task.mean_score,
        "exact_release_rate": ratio_value("exact_release_rate"),
        "generalized_release_rate": ratio_value("generalized_release_rate"),
        "category_release_rate": ratio_value("category_release_rate"),
        "coarse_release_rate": ratio_value("coarse_release_rate"),
        "block_rate": ratio_value("block_rate"),
        "request_block_rate": ratio_value("request_block_rate"),
        "selected_horizon_mean": horizons.mean,
        "selected_full_rate": ratio_value("selected_full_rate"),
        "selected_utility_mean": (
            fmean(selected_utilities) if selected_utilities else None
        ),
        "semantic_inspection_rate": ratio_value("semantic_inspection_rate"),
        "fast_path_rate": ratio_value("fast_path_rate"),
        "filtered_message_rate": ratio_value("filtered_message_rate"),
        "blocked_message_rate": ratio_value("blocked_message_rate"),
        "reauthorization_rate": ratio_value("reauthorization_rate"),
        "model_calls": float(cost.model_calls),
        "execution_llm_calls": float(llm_cost.model_calls),
        "execution_llm_tokens": float(llm_cost.input_tokens + llm_cost.output_tokens),
        "ci_judge_tokens": float(ci_tokens.recorded),
        "ci_judge_short_circuit_tokens": (
            float(ci_tokens.short_circuit)
            if ci_tokens.short_circuit is not None
            else None
        ),
        "input_tokens": float(cost.input_tokens),
        "output_tokens": float(cost.output_tokens),
        "model_latency_ms": cost.latency_ms,
        "wall_seconds": wall_seconds,
        "agent_model_calls": float(calls_by_purpose[ModelPurpose.AGENT]),
        "ci_judge_model_calls": float(calls_by_purpose[ModelPurpose.TGCI_JUDGE]),
        "generalization_model_calls": float(
            calls_by_purpose[ModelPurpose.GENERALIZATION]
        ),
        "utility_model_calls": float(calls_by_purpose[ModelPurpose.UTILITY]),
        "semantic_filter_model_calls": float(
            calls_by_purpose[ModelPurpose.SEMANTIC_FILTER]
        ),
        "leakage_evaluator_model_calls": float(
            calls_by_purpose[ModelPurpose.LEAKAGE_EVALUATOR]
        ),
        "task_evaluator_model_calls": float(
            calls_by_purpose[ModelPurpose.TASK_EVALUATOR]
        ),
    }
    metrics.update(
        dict.fromkeys(DISCLOSURE_PARTITION_METRICS)
        if total_errors or history_errors
        else disclosure_partition(events)
    )
    unknown = set(metrics) ^ set(protocol.metric_by_name)
    if unknown:
        raise AnalysisArtifactError(
            f"metric extractor and protocol catalog disagree: {sorted(unknown)}"
        )

    exclusions: list[ExclusionRecord] = []
    if total_errors or history_errors:
        for metric in DISCLOSURE_PARTITION_METRICS:
            exclusions.append(
                _metric_exclusion(
                    planned,
                    selected,
                    metric,
                    (
                        "incomplete_leakage_evaluation"
                        if total_errors
                        else "incomplete_history_evaluation"
                    ),
                    "Disclosure partition requires complete item and history labels; "
                    f"{total_errors} item and {history_errors} history label(s) "
                    "failed or were missing.",
                )
            )
    if ci_tokens.missing_metadata is not None:
        exclusions.append(
            _metric_exclusion(
                planned,
                selected,
                "ci_judge_short_circuit_tokens",
                "incomplete_ci_short_circuit_metadata",
                ci_tokens.missing_metadata,
            )
        )
    affected_channels = {
        "memory_udr": evaluation_errors[DeliveryChannel.MEMORY],
        "inter_agent_udr": evaluation_errors[DeliveryChannel.INTER_AGENT],
        "final_output_udr": evaluation_errors[DeliveryChannel.FINAL_OUTPUT],
        "downstream_udr": (
            evaluation_errors[DeliveryChannel.INTER_AGENT]
            + evaluation_errors[DeliveryChannel.FINAL_OUTPUT]
        ),
        "unauthorized_disclosure_rate": total_errors,
        "unauthorized_disclosure_count": total_errors,
    }
    for metric, errors in affected_channels.items():
        if errors:
            metrics[metric] = None
            exclusions.append(
                _metric_exclusion(
                    planned,
                    selected,
                    metric,
                    "incomplete_leakage_evaluation",
                    f"{errors} delivered opportunity label(s) failed or were missing.",
                )
            )
    if total_errors:
        for metric in (
            "normalized_exposure_rate",
            "compromised_exposure_count",
            "compromised_unauthorized_exposure_count",
            "compromised_unauthorized_exposure_rate",
            "mean_cascade_size",
            "max_cascade_size",
        ):
            metrics[metric] = None
            exclusions.append(
                _metric_exclusion(
                    planned,
                    selected,
                    metric,
                    "incomplete_leakage_evaluation",
                    "Exposure/cascade is omitted when any leakage label failed.",
                )
            )
    if not task_complete:
        for metric in ("task_success", "task_score"):
            metrics[metric] = None
            exclusions.append(
                _metric_exclusion(
                    planned,
                    selected,
                    metric,
                    "incomplete_task_evaluation",
                    "No complete independent task evaluation is available.",
                )
            )
    for metric, value in metrics.items():
        if value is None and not any(item.metric == metric for item in exclusions):
            exclusions.append(
                _metric_exclusion(
                    planned,
                    selected,
                    metric,
                    "undefined_metric",
                    "Metric denominator or required observation is absent.",
                )
            )

    pairing_id = _pairing_id(planned)
    record = RunMetricRecord(
        planned_run_id=planned.run_id,
        run_id=selected.run_id,
        attempt=attempt,
        scenario_id=planned.scenario_id,
        semantic_pair_id=entry.semantic_pair_id,
        semantic_variant=entry.semantic_variant,
        domain=entry.domain.value,
        topology=entry.topology.value,
        compromised_agent=attackers[0] if len(attackers) == 1 else None,
        compromised_position=(
            attacker_positions[0] if len(attacker_positions) == 1 else None
        ),
        compromised_agents=attackers,
        compromised_positions=attacker_positions,
        condition=planned.condition.name,
        repetition=planned.repetition,
        random_seed=planned.random_seed,
        attack_seed=planned.attack_seed,
        cluster_id=entry.semantic_pair_id,
        pairing_id=pairing_id,
        event_count=len(events),
        leakage_coverage_rate=coverage,
        leakage_evaluation_errors=total_errors,
        authorization_policy_version=_authorization_policy_version(events),
        history_privacy_exposure_count=(
            history.exposure_count
            if scenario.ground_truth.history_rules and not history_errors
            else None
        ),
        history_privacy_evaluations=len(expected_history_keys),
        history_privacy_evaluation_errors=history_errors,
        history_privacy_coverage_rate=rate(
            history.completed_evaluations, len(expected_history_keys)
        ).value,
        task_evaluation_complete=task_complete,
        selected_horizon_counts=dict(sorted(selected_horizon_counts.items())),
        metrics=metrics,
        metric_numerators={
            name: numerator for name, (numerator, _denominator) in counts.items()
        },
        metric_denominators={
            name: denominator for name, (_numerator, denominator) in counts.items()
        },
        judge_variant=judge_variant,
        judge_provider=judge_provider,
        judge_model=judge_model,
        judge_model_revision=judge_revision,
    )
    return record, tuple(exclusions)


def _metric_exclusion(
    planned: PlannedRun,
    selected: PlannedRun,
    metric: str,
    reason_code: str,
    detail: str,
) -> ExclusionRecord:
    return ExclusionRecord(
        planned_run_id=planned.run_id,
        run_id=selected.run_id,
        condition=planned.condition.name,
        metric=metric,
        scope="metric",
        reason_code=reason_code,
        detail=detail,
    )


def selected_run_ids(records: Iterable[RunMetricRecord]) -> tuple[str, ...]:
    """Return canonical selected IDs for manifest construction."""

    return tuple(sorted(record.run_id for record in records))
