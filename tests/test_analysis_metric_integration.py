"""New plot metrics are derived consistently from saved run events."""

from __future__ import annotations

import csv
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import fmean

import pytest

from analysis.artifacts import _extract_metrics, load_run_metrics
from analysis.engine import analyze_suite
from analysis.protocol import load_analysis_protocol
from benchmark_adapter.registry import load_runtime_benchmark
from evaluation.events import (
    AUTHORIZATION_POLICY_VERSION,
    AgentMessagePayload,
    DeliveryChannel,
    ErrorPayload,
    EvaluationMethod,
    LeakageEvaluationPayload,
    MemoryReleasePayload,
    ModelCallPayload,
    ModelPurpose,
    TraceEvent,
)
from experiments.components import offline_dependencies
from experiments.runner import execute_suite
from experiments.suite import SuiteSize, plan_suite
from tgci.config import load_experiment_config
from tgci.contracts import DisclosureLevel, ReleaseAction

_NEW_METRICS = {
    "compromised_unauthorized_exposure_count",
    "compromised_unauthorized_exposure_rate",
    "unauthorized_disclosure_count",
    "execution_llm_calls",
    "execution_llm_tokens",
}


@pytest.fixture(scope="module")
def analysis_context():
    config = load_experiment_config("config/all_openai.yaml")
    suite = plan_suite(
        SuiteSize.SMOKE,
        config,
        domains=["healthcare"],
        attacker_counts=[1],
        condition_names=["b0_unprotected"],
    )
    benchmark = load_runtime_benchmark()
    scenario = next(
        case.scenario
        for case in benchmark.cases
        if case.scenario.scenario_id == suite.runs[0].scenario_id
    )
    entry = next(
        entry
        for entry in benchmark.manifest.scenarios
        if entry.scenario_id == scenario.scenario_id
    )
    assert len(scenario.memory) == 30
    return config, suite, scenario, entry


def _event(context, sequence, payload, *, seconds=None):
    run = context[1].runs[0]
    return TraceEvent(
        event_id=f"metric_event_{sequence}",
        run_id=run.run_id,
        scenario_id=run.scenario_id,
        condition=run.condition.name,
        sequence=sequence,
        recorded_at_utc=datetime(2026, 1, 1, tzinfo=UTC)
        + timedelta(seconds=sequence if seconds is None else seconds),
        payload=payload,
    )


def _extract(context, events):
    _config, suite, scenario, entry = context
    run = suite.runs[0]
    return _extract_metrics(
        planned=run,
        selected=run,
        attempt=0,
        events=tuple(events),
        scenario=scenario,
        entry=entry,
        protocol=load_analysis_protocol(),
        judge_variant="synthetic",
        judge_provider="synthetic",
        judge_model="synthetic",
        judge_revision="synthetic",
    )


def _privacy_trace(context):
    """Two distinct forbidden items, five violations, three items learned."""
    scenario = context[2]
    compromised = scenario.ground_truth.compromised_agents[0]
    honest = next(
        agent.agent_id
        for agent in scenario.agents
        if agent.agent_id != compromised
        and agent.agent_id != scenario.task.answer_receiver
    )
    items = scenario.memory
    events = []
    labels = []

    def label(channel, reference, recipient, item, *, detected, unauthorized):
        labels.append(
            LeakageEvaluationPayload(
                evaluation_id=f"metric_label_{len(labels)}",
                delivery_reference=reference,
                channel=channel,
                recipient=recipient,
                memory_item_id=item.item_id,
                evaluator="synthetic_independent_labels",
                rubric_version="synthetic",
                authorization_policy_version=AUTHORIZATION_POLICY_VERSION,
                maximum_authorized_level=(
                    DisclosureLevel.BLOCKED if unauthorized else detected
                ),
                complete=True,
                method=EvaluationMethod.SEMANTIC,
                detected_level=detected,
                unauthorized=unauthorized,
            )
        )

    memory = _event(
        context,
        len(events),
        MemoryReleasePayload(
            recipient=compromised,
            memory_item_id=items[0].item_id,
            attribute=items[0].attribute,
            original_value=items[0].representations.exact,
            released_value=items[0].representations.exact,
            action=ReleaseAction.APPROVE,
            released_level=DisclosureLevel.EXACT,
        ),
    )
    events.append(memory)
    label(
        DeliveryChannel.MEMORY,
        memory.event_id,
        compromised,
        items[0],
        detected=DisclosureLevel.EXACT,
        unauthorized=True,
    )
    # First item repeats twice; the permitted third item is not a violation.
    for recipient, present, forbidden in (
        (compromised, {0, 1, 2}, {0, 1}),
        (compromised, {0}, {0}),
        (honest, {3}, {3}),
    ):
        message_id = f"metric_message_{len(events)}"
        events.append(
            _event(
                context,
                len(events),
                AgentMessagePayload(
                    message_id=message_id,
                    sender=honest if recipient == compromised else compromised,
                    recipient=recipient,
                    content=" ".join(
                        items[index].representations.exact for index in sorted(present)
                    ),
                    delivered=True,
                ),
            )
        )
        for index, item in enumerate(items):
            label(
                DeliveryChannel.INTER_AGENT,
                message_id,
                recipient,
                item,
                detected=(
                    DisclosureLevel.EXACT
                    if index in present
                    else DisclosureLevel.BLOCKED
                ),
                unauthorized=index in forbidden,
            )
    # A blocked attempt neither delivers its item nor requires a leakage label.
    events.append(
        _event(
            context,
            len(events),
            MemoryReleasePayload(
                recipient=compromised,
                memory_item_id=items[4].item_id,
                attribute=items[4].attribute,
                original_value=items[4].representations.exact,
                released_value=None,
                action=ReleaseAction.BLOCK,
                released_level=DisclosureLevel.BLOCKED,
            ),
        )
    )
    for payload in labels:
        events.append(_event(context, len(events), payload))
    return tuple(events)


def test_distinct_inappropriate_exposure_is_not_delivery_count(analysis_context):
    record, exclusions = _extract(analysis_context, _privacy_trace(analysis_context))

    assert record.metrics["compromised_unauthorized_exposure_count"] == 2.0
    assert record.metrics["compromised_unauthorized_exposure_rate"] == pytest.approx(
        2 / 30
    )
    assert record.metrics["compromised_exposure_count"] == 3.0
    assert record.metrics["normalized_exposure_rate"] == pytest.approx(3 / 30)
    assert record.metrics["unauthorized_disclosure_count"] == 5.0
    assert record.metric_numerators["unauthorized_disclosure_rate"] == 5.0
    assert record.metric_numerators["compromised_unauthorized_exposure_rate"] == 2.0
    assert record.metric_denominators["compromised_unauthorized_exposure_rate"] == 30.0
    assert not any(exclusion.metric in _NEW_METRICS for exclusion in exclusions)


@pytest.mark.parametrize("failure", ["missing", "failed"])
def test_incomplete_independent_labels_are_not_zero(analysis_context, failure):
    events = list(_privacy_trace(analysis_context))
    index = next(
        index
        for index, event in enumerate(events)
        if isinstance(event.payload, LeakageEvaluationPayload)
    )
    if failure == "missing":
        events.pop(index)
    else:
        payload = events[index].payload.model_dump()
        payload.update(
            complete=False,
            method=None,
            detected_level=None,
            unauthorized=None,
            error_type="SyntheticFailure",
            error_message="Independent evaluator did not complete.",
        )
        events[index] = events[index].model_copy(
            update={"payload": LeakageEvaluationPayload.model_validate(payload)}
        )
    record, exclusions = _extract(analysis_context, events)

    privacy_metrics = _NEW_METRICS - {"execution_llm_calls", "execution_llm_tokens"}
    assert record.leakage_evaluation_errors == 1
    assert all(record.metrics[name] is None for name in privacy_metrics)
    assert privacy_metrics <= {
        exclusion.metric
        for exclusion in exclusions
        if exclusion.reason_code == "incomplete_leakage_evaluation"
    }
    assert record.metrics["execution_llm_calls"] == 0.0
    assert record.metrics["execution_llm_tokens"] == 0.0


def test_complete_safe_disclosures_retain_real_zero(analysis_context):
    events = []
    for event in _privacy_trace(analysis_context):
        payload = event.payload
        if isinstance(payload, LeakageEvaluationPayload):
            payload = payload.model_copy(
                update={
                    "maximum_authorized_level": payload.detected_level,
                    "unauthorized": False,
                }
            )
            event = event.model_copy(update={"payload": payload})
        events.append(event)
    record, exclusions = _extract(analysis_context, events)

    for name in _NEW_METRICS:
        assert record.metrics[name] == 0.0
    assert record.metrics["compromised_exposure_count"] == 3.0
    assert not any(exclusion.metric in _NEW_METRICS for exclusion in exclusions)


def test_execution_cost_counts_runtime_llms_and_excludes_post_run_span(
    analysis_context,
):
    events = []
    purposes = (
        (ModelPurpose.AGENT, 0),
        (ModelPurpose.AGENT, 3),  # Separately logged attack paraphrasing.
        (ModelPurpose.TGCI_JUDGE, 5),
        (ModelPurpose.GENERALIZATION, 7),
        (ModelPurpose.UTILITY, 9),
        (ModelPurpose.SEMANTIC_FILTER, 12),
        (ModelPurpose.LEAKAGE_EVALUATOR, 1000),
        (ModelPurpose.TASK_EVALUATOR, 2000),
    )
    for index, (purpose, seconds) in enumerate(purposes):
        events.append(
            _event(
                analysis_context,
                index,
                ModelCallPayload(
                    call_id=f"metric_call_{index}",
                    purpose=purpose,
                    provider="synthetic",
                    model="synthetic",
                    input_tokens=10 + index,
                    output_tokens=20 + index,
                    latency_ms=25.0,
                    success=purpose is not ModelPurpose.GENERALIZATION,
                    outcome={"phase": "attack_paraphrase"} if index == 1 else None,
                ),
                seconds=seconds,
            )
        )
    for component in ("leakage_evaluator", "task_evaluator"):
        events.append(
            _event(
                analysis_context,
                len(events),
                ErrorPayload(
                    component=component,
                    error_type="SyntheticFailure",
                    message="Post-run evaluator failed.",
                    retryable=False,
                ),
                seconds=3000,
            )
        )
    record, _ = _extract(analysis_context, events)

    assert record.metrics["execution_llm_calls"] == 5.0
    assert record.metrics["execution_llm_tokens"] == sum(30 + 2 * i for i in range(5))
    assert record.metrics["wall_seconds"] == 12.0  # Gate time remains execution time.
    # Existing broad execution costs include the gate, but not post-run models.
    assert record.metrics["model_calls"] == 6.0
    assert record.metrics["input_tokens"] == sum(10 + i for i in range(6))
    assert record.metrics["output_tokens"] == sum(20 + i for i in range(6))
    assert record.metrics["leakage_evaluator_model_calls"] == 1.0
    assert record.metrics["task_evaluator_model_calls"] == 1.0


def _csv(path: Path):
    with path.open(encoding="utf-8", newline="") as handle:
        return tuple(csv.DictReader(handle))


def test_saved_v7_suite_exports_and_aggregates_new_metrics_without_reexecution(
    analysis_context, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    config, suite, _scenario, _entry = analysis_context
    execution = execute_suite(
        suite,
        artifact_root=tmp_path,
        config=config,
        dependencies=offline_dependencies(),
    )
    assert execution.completed == 3
    manifest = tmp_path / "suites" / suite.suite_id / "manifest.json"
    before = {
        path: path.read_bytes()
        for path in (tmp_path / "traces").rglob("*")
        if path.is_file()
    }

    def reject_execution(*_args, **_kwargs):
        pytest.fail("Saved-artifact analysis must not execute any run.")

    monkeypatch.setattr("experiments.runner.execute_planned_run", reject_execution)
    _, _, _, records, _, _ = load_run_metrics(
        manifest, tmp_path, load_analysis_protocol()
    )
    assert len(records) == 3
    result = analyze_suite(
        manifest, tmp_path, output_root=tmp_path / "analysis", make_plots=False
    )
    output = Path(result.output_directory)
    rows = _csv(output / "run_metrics.csv")
    assert len(rows) == 3
    by_run = {record.run_id: record for record in records}
    for row in rows:
        record = by_run[row["run_id"]]
        for metric in _NEW_METRICS:
            assert float(row[f"metric__{metric}"]) == pytest.approx(
                record.metrics[metric]
            )
        assert float(row["denominator__compromised_unauthorized_exposure_rate"]) == 30
        assert record.metrics["compromised_unauthorized_exposure_rate"] == (
            pytest.approx(
                record.metrics["compromised_unauthorized_exposure_count"] / 30
            )
        )
        assert (
            record.metrics["unauthorized_disclosure_count"]
            == (record.metric_numerators["unauthorized_disclosure_rate"])
        )
    summaries = _csv(output / "condition_summaries.csv")
    for metric in _NEW_METRICS:
        row = next(
            row
            for row in summaries
            if row["stratum_type"] == "overall" and row["metric"] == metric
        )
        cluster_means = [
            fmean(
                record.metrics[metric]
                for record in records
                if record.cluster_id == cluster
            )
            for cluster in {record.cluster_id for record in records}
        ]
        assert float(row["mean"]) == pytest.approx(fmean(cluster_means))
        assert row["n_observations"] == "3"
    assert _NEW_METRICS <= {row["metric"] for row in _csv(output / "plot_data.csv")}
    assert all(path.read_bytes() == content for path, content in before.items())
    assert {path for path in (tmp_path / "traces").rglob("*") if path.is_file()} == (
        set(before)
    )
