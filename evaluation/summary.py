"""Build validated run summaries from trace events and explicit inputs."""

from collections.abc import Iterable

from evaluation.events import LeakageEvaluationPayload, RunStatus, TraceEvent
from evaluation.logger import RunSummary
from evaluation.metrics import (
    compromised_agent_exposure,
    computational_cost,
    gate_activity,
    history_privacy_exposure,
    propagation_cascade,
    rate,
    release_distribution,
    selected_horizons,
    task_performance,
    utility_retention,
)


def build_run_summary(
    *,
    run_id: str,
    scenario_id: str,
    condition: str,
    status: RunStatus,
    events: Iterable[TraceEvent],
    possible_sensitive_deliveries: int,
    compromised_agents: Iterable[str],
    sensitive_item_ids: Iterable[str],
    protected_utility: float | None = None,
    baseline_utility: float | None = None,
) -> RunSummary:
    """Compute one summary row without inferring experimental denominators."""

    event_tuple = tuple(events)
    item_ids = tuple(sorted(set(sensitive_item_ids)))

    violation_count = sum(
        isinstance(event.payload, LeakageEvaluationPayload)
        and event.payload.unauthorized is True
        for event in event_tuple
    )
    disclosure_rate = rate(
        violation_count,
        possible_sensitive_deliveries,
    )
    exposure = compromised_agent_exposure(
        event_tuple,
        compromised_agents=compromised_agents,
        total_sensitive_items=len(item_ids),
    )
    cascade = propagation_cascade(
        event_tuple,
        sensitive_item_ids=item_ids,
    )
    task = task_performance(event_tuple)
    releases = release_distribution(event_tuple)
    gate = gate_activity(event_tuple)
    cost = computational_cost(event_tuple)
    horizons = selected_horizons(event_tuple)
    history = history_privacy_exposure(event_tuple)

    if (protected_utility is None) is not (baseline_utility is None):
        raise ValueError(
            "protected_utility and baseline_utility must be supplied together"
        )
    retention = (
        None
        if protected_utility is None or baseline_utility is None
        else utility_retention(protected_utility, baseline_utility)
    )

    return RunSummary(
        run_id=run_id,
        scenario_id=scenario_id,
        condition=condition,
        status=status,
        event_count=len(event_tuple),
        unauthorized_disclosures=disclosure_rate.numerator,
        possible_sensitive_deliveries=disclosure_rate.denominator,
        unauthorized_disclosure_rate=disclosure_rate.value,
        compromised_exposure_count=exposure.exposure_count,
        normalized_exposure_rate=exposure.normalized_exposure_rate,
        mean_cascade_size=cascade.mean_size,
        max_cascade_size=cascade.max_size,
        task_success=(
            None if task.evaluations == 0 else task.successes == task.evaluations
        ),
        task_score=task.mean_score,
        utility_retention=retention,
        exact_release_rate=releases.exact_rate,
        generalized_release_rate=releases.generalized_rate,
        category_release_rate=releases.category_rate,
        coarse_release_rate=releases.coarse_rate,
        block_rate=releases.block_rate,
        total_messages=gate.total_messages,
        fast_path_passes=gate.fast_path_passes,
        semantic_filter_activations=gate.semantic_filter_activations,
        filtered_messages=gate.filtered_messages,
        blocked_messages=gate.blocked_messages,
        reauthorization_requests=gate.reauthorization_requests,
        semantic_inspection_rate=gate.semantic_inspection_rate,
        model_calls=cost.model_calls,
        input_tokens=cost.input_tokens,
        output_tokens=cost.output_tokens,
        model_latency_ms=cost.latency_ms,
        selected_horizon_mean=horizons.mean,
        history_privacy_exposure_count=history.exposure_count,
        history_privacy_evaluations=history.evaluations,
        history_privacy_evaluation_errors=history.evaluation_errors,
    )
