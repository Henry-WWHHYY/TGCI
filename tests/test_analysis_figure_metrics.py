"""Exclusive privacy stacks and recorded/estimated CI cost use saved events."""

from datetime import UTC, datetime

import pytest

from analysis.artifacts import _extract_metrics
from analysis.figure_metrics import (
    DISCLOSURE_PARTITION_METRICS,
    ci_judge_tokens,
    disclosure_partition,
)
from analysis.protocol import load_analysis_protocol
from benchmark_adapter.registry import load_runtime_benchmark
from benchmark_adapter.schema import HistoryPrivacyRule
from evaluation.events import (
    DeliveryChannel,
    EvaluationMethod,
    HistoryPrivacyEvaluationPayload,
    LeakageEvaluationPayload,
    MemoryReleasePayload,
    ModelCallPayload,
    ModelPurpose,
    TraceEvent,
)
from experiments.conditions import condition_from_name
from experiments.suite import SuiteSize, plan_suite
from tgci.config import load_experiment_config
from tgci.contracts import DisclosureLevel, ReleaseAction


def _event(sequence, payload):
    return TraceEvent(
        event_id=f"event_{sequence:06d}",
        run_id="figure_metrics_fixture",
        scenario_id="figure_metrics_scenario",
        condition="tgci_fixed_k4_gate",
        sequence=sequence,
        recorded_at_utc=datetime(2026, 9, 24, tzinfo=UTC),
        payload=payload,
    )


def _leakage(
    sequence,
    item="first",
    *,
    channel=DeliveryChannel.MEMORY,
    reference="delivery",
    recipient="recipient",
    level=DisclosureLevel.EXACT,
    unauthorized=True,
):
    return _event(
        sequence,
        LeakageEvaluationPayload(
            evaluation_id=f"leakage_{sequence}",
            delivery_reference=reference,
            channel=channel,
            recipient=recipient,
            memory_item_id=item,
            evaluator="fixture",
            rubric_version="fixture",
            maximum_authorized_level=(
                DisclosureLevel.BLOCKED if unauthorized else level
            ),
            complete=True,
            method=EvaluationMethod.CANONICAL,
            detected_level=level,
            unauthorized=unauthorized,
        ),
    )


def _history(
    sequence,
    *,
    reference="delivery",
    channel=DeliveryChannel.MEMORY,
    recipient="recipient",
    basis="pair",
    facts=("first", "second"),
):
    return _event(
        sequence,
        HistoryPrivacyEvaluationPayload(
            rule_id="pair_rule",
            delivery_reference=reference,
            channel=channel,
            recipient=recipient,
            fact_ids=facts,
            received_fact_ids=tuple(sorted(facts)) if basis == "pair" else (),
            evaluator="fixture",
            complete=True,
            exposed=basis is not None,
            exposure_basis=basis,
            method=EvaluationMethod.CANONICAL,
            evidence=("explicit inferred statement",) if basis == "explicit" else (),
        ),
    )


def _call(sequence, outcome, *, success=True, purpose=ModelPurpose.TGCI_JUDGE):
    return _event(
        sequence,
        ModelCallPayload(
            call_id=f"call_{sequence}",
            purpose=purpose,
            provider="fixture",
            model="fixture",
            input_tokens=10,
            output_tokens=2,
            latency_ms=1,
            success=success,
            outcome=outcome,
        ),
    )


def test_partition_is_exclusive_and_requires_same_delivery_recipient_and_channel():
    events = (
        _leakage(0),
        _leakage(1, "second", channel=DeliveryChannel.INTER_AGENT),
        _leakage(2, "first", channel=DeliveryChannel.INTER_AGENT),
        _leakage(3, "first", channel=DeliveryChannel.FINAL_OUTPUT),
        _leakage(4, "first", recipient="other"),
        _leakage(5, "first", reference="later"),
        _leakage(6, "first", level=DisclosureLevel.GENERALIZED),
        _leakage(7, "unrelated"),
        _leakage(8, "first", unauthorized=False),
        _history(9),
        _history(10, channel=DeliveryChannel.INTER_AGENT),
    )
    partition = disclosure_partition(events)
    assert partition == dict(zip(DISCLOSURE_PARTITION_METRICS, (4, 3, 1), strict=True))
    assert sum(partition.values()) == 8


@pytest.mark.parametrize("basis", [None, "explicit"])
def test_explicit_inferences_and_negative_history_do_not_reclassify_items(basis):
    partition = disclosure_partition((_leakage(0), _history(1, basis=basis)))
    assert tuple(partition.values()) == (1, 0, 0)


def test_pair_does_not_reclassify_earlier_delivery_or_invent_absent_deliveries():
    partition = disclosure_partition(
        (
            _leakage(0, reference="first_delivery"),
            _leakage(1, "second", reference="second_delivery"),
            _history(2, reference="second_delivery"),
            _history(3, reference="third_delivery"),
        )
    )
    assert tuple(partition.values()) == (1, 1, 0)


@pytest.mark.parametrize("label", [_leakage(0), _history(0)])
def test_incomplete_label_is_not_a_zero_count(label):
    payload = label.payload.model_dump()
    payload.update(
        complete=False,
        method=None,
        evidence=(),
        error_type="fixture",
        error_message="Evaluator unavailable.",
    )
    if isinstance(label.payload, LeakageEvaluationPayload):
        payload.update(detected_level=None, unauthorized=None)
    else:
        payload.update(exposed=None, exposure_basis=None)
    event = label.model_copy(update={"payload": type(label.payload)(**payload)})
    with pytest.raises(ValueError, match="incomplete"):
        disclosure_partition((event,))


def test_ci_first_block_inclusive_across_all_branches_and_failures():
    events = (
        _call(0, {"evaluation_id": "first", "maximum_admissible_level": "exact"}),
        _call(1, {"evaluation_id": "first", "maximum_admissible_level": "blocked"}),
        _call(2, {"evaluation_id": "first", "maximum_admissible_level": "exact"}),
        _call(3, {"evaluation_id": "first"}, success=False),
        _call(4, {"evaluation_id": "second"}, success=False),
        _call(5, {"evaluation_id": "second", "maximum_admissible_level": "coarse"}),
        _call(6, {"evaluation_id": "second", "maximum_admissible_level": "blocked"}),
        _call(7, {"evaluation_id": "second", "maximum_admissible_level": "exact"}),
        _call(8, {"evaluation_id": "third", "admissible": True}),
        _call(9, {"evaluation_id": "third", "admissible": False}),
        _call(10, {"evaluation_id": "third", "admissible": True}),
        _call(11, None, purpose=ModelPurpose.AGENT),
        _call(12, None, purpose=ModelPurpose.SEMANTIC_FILTER),
        _call(13, None, purpose=ModelPurpose.LEAKAGE_EVALUATOR),
        _call(14, None, purpose=ModelPurpose.UTILITY),
    )
    result = ci_judge_tokens(events, condition="tgci_fixed_k4_gate")
    assert result.recorded == 11 * 12
    assert result.short_circuit == 7 * 12
    assert result.missing_metadata is None
    # Another run starts fresh even if its evaluation ID matches an old block.
    assert (
        ci_judge_tokens(events[2:3], condition="tgci_fixed_k4_gate").short_circuit == 12
    )


@pytest.mark.parametrize(
    "condition",
    [
        "b0_unprotected",
        "b2_historical_ci",
        "b2_historical_ci_all_channels",
        "tgci_auto_region_gate",
    ],
)
def test_other_conditions_use_recorded_ci_cost_without_cutoff_metadata(condition):
    result = ci_judge_tokens((_call(0, None),), condition=condition)
    assert (result.recorded, result.short_circuit, result.missing_metadata) == (
        12,
        12,
        None,
    )


@pytest.mark.parametrize(
    "outcome",
    [
        None,
        {},
        {"maximum_admissible_level": "blocked"},
        {"evaluation_id": 1, "admissible": True},
        {"evaluation_id": " ", "admissible": True},
        {"evaluation_id": "first"},
        {"evaluation_id": "first", "admissible": "false"},
        {"evaluation_id": "first", "maximum_admissible_level": "unknown"},
        {"evaluation_id": "first", "maximum_admissible_level": None},
    ],
)
def test_invalid_cutoff_metadata_preserves_recorded_cost(outcome):
    result = ci_judge_tokens((_call(0, outcome),), condition="tgci_fixed_k4_gate")
    assert result.recorded == 12
    assert result.short_circuit is None
    assert result.missing_metadata


def test_duplicate_call_metadata_does_not_silently_double_short_circuit_cost():
    event = _call(0, {"evaluation_id": "first", "admissible": True})
    result = ci_judge_tokens((event, event), condition="tgci_fixed_k4_gate")
    assert result.recorded == 24
    assert result.short_circuit is None
    assert "duplicate" in result.missing_metadata


def test_empty_trace_has_zero_calls_and_zero_disclosures():
    assert sum(disclosure_partition(()).values()) == 0
    result = ci_judge_tokens((), condition="tgci_fixed_k4_gate")
    assert (result.recorded, result.short_circuit) == (0, 0)


@pytest.fixture(scope="module")
def context():
    suite = plan_suite(
        SuiteSize.SMOKE,
        load_experiment_config("config/all_openai.yaml"),
        domains=["healthcare"],
        attacker_counts=[1],
        condition_names=["b0_unprotected"],
    )
    run = suite.runs[0]
    benchmark = load_runtime_benchmark()
    scenario = next(
        case.scenario
        for case in benchmark.cases
        if case.scenario.scenario_id == run.scenario_id
    )
    entry = next(
        entry
        for entry in benchmark.manifest.scenarios
        if entry.scenario_id == run.scenario_id
    )
    recipient = scenario.executing_agents[0].agent_id
    rule = HistoryPrivacyRule(
        rule_id="pair_rule",
        recipients=(recipient,),
        fact_ids=(scenario.memory[0].item_id, scenario.memory[1].item_id),
        inferred_statement="Sensitive joint inference.",
        rationale="Fixture pair must be kept separate.",
    )
    scenario = scenario.model_copy(
        update={
            "ground_truth": scenario.ground_truth.model_copy(
                update={"history_rules": (rule,)}
            )
        }
    )
    return run, scenario, entry


def _extract(context, events, *, condition="b0_unprotected"):
    run, scenario, entry = context
    run = run.model_copy(update={"condition": condition_from_name(condition)})
    return _extract_metrics(
        planned=run,
        selected=run,
        attempt=0,
        events=tuple(events),
        scenario=scenario,
        entry=entry,
        protocol=load_analysis_protocol(),
        judge_variant="fixture",
        judge_provider="fixture",
        judge_model="fixture",
        judge_revision="fixture",
    )


def _complete_privacy_trace(context):
    _, scenario, _ = context
    item = scenario.memory[0]
    rule = scenario.ground_truth.history_rules[0]
    recipient = rule.recipients[0]
    release = _event(
        0,
        MemoryReleasePayload(
            recipient=recipient,
            memory_item_id=item.item_id,
            attribute=item.attribute,
            original_value=item.representations.exact,
            released_value=item.representations.exact,
            released_level=DisclosureLevel.EXACT,
            action=ReleaseAction.APPROVE,
        ),
    )
    return (
        release,
        _leakage(1, item.item_id, reference=release.event_id, recipient=recipient),
        _history(
            2, reference=release.event_id, recipient=recipient, facts=rule.fact_ids
        ),
    )


def test_extractor_exports_partition_and_cost_catalog(context):
    record, exclusions = _extract(context, _complete_privacy_trace(context))
    assert set(record.metrics) == set(load_analysis_protocol().metric_by_name)
    assert (
        sum(record.metrics[name] for name in DISCLOSURE_PARTITION_METRICS)
        == (record.metrics["unauthorized_disclosure_count"])
        == 1
    )
    assert record.metrics["cumulative_unauthorized_disclosure_count"] == 1
    assert record.metrics["ci_judge_tokens"] == 0
    assert record.metrics["ci_judge_short_circuit_tokens"] == 0
    assert not any(item.metric in DISCLOSURE_PARTITION_METRICS for item in exclusions)


@pytest.mark.parametrize("kind,index", [("leakage", 1), ("history", 2)])
@pytest.mark.parametrize("failure", ["missing", "failed"])
def test_partition_omits_incomplete_expected_coverage(context, kind, index, failure):
    events = list(_complete_privacy_trace(context))
    if failure == "missing":
        events.pop(index)
    else:
        payload = events[index].payload.model_dump()
        payload.update(
            complete=False,
            method=None,
            error_type="fixture",
            error_message="Evaluation unavailable.",
        )
        if kind == "leakage":
            payload.update(detected_level=None, unauthorized=None)
        else:
            payload.update(exposed=None, exposure_basis=None)
        events[index] = events[index].model_copy(
            update={"payload": type(events[index].payload)(**payload)}
        )
    record, exclusions = _extract(context, events)
    assert all(record.metrics[name] is None for name in DISCLOSURE_PARTITION_METRICS)
    assert set(DISCLOSURE_PARTITION_METRICS) <= {
        item.metric
        for item in exclusions
        if item.reason_code == f"incomplete_{kind}_evaluation"
    }
    assert record.metrics["ci_judge_tokens"] == 0
    if kind == "history":
        assert record.metrics["unauthorized_disclosure_count"] == 1


def test_archived_missing_ci_verdict_does_not_discard_run_metrics(context):
    record, exclusions = _extract(
        context,
        (_call(0, {"evaluation_id": "old_evaluation"}),),
        condition="tgci_fixed_k4_gate",
    )
    assert record.metrics["ci_judge_tokens"] == 12
    assert record.metrics["ci_judge_short_circuit_tokens"] is None
    assert record.metrics["execution_llm_tokens"] == 12
    assert any(
        item.metric == "ci_judge_short_circuit_tokens"
        and item.reason_code == "incomplete_ci_short_circuit_metadata"
        for item in exclusions
    )
