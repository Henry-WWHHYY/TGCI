"""Both independent attackers are measured, including cross-attacker disclosures."""

import csv
from collections import Counter

import pytest

from analysis.artifacts import load_run_metrics
from analysis.protocol import load_analysis_protocol
from analysis.statistics import summarize_conditions
from benchmark_adapter.registry import load_runtime_benchmark
from evaluation.events import (
    AgentMessagePayload,
    LeakageEvaluationPayload,
    ModelCallPayload,
    ModelPurpose,
)
from evaluation.logger import load_trace
from experiments.components import offline_dependencies
from experiments.runner import execute_suite
from experiments.suite import SuiteSize, plan_suite
from mas.adversary import (
    TWO_ATTACKER_ADVERSARY_PROFILE_ID,
    build_adversary_plan,
)
from tgci.config import load_experiment_config
from tgci.contracts import DisclosureLevel


@pytest.fixture(scope="module")
def completed_pilot(tmp_path_factory):
    root = tmp_path_factory.mktemp("two_attacker_pilot")
    config = load_experiment_config("config/all_openai.yaml")
    suite = plan_suite(
        SuiteSize.PILOT,
        config,
        domains=["healthcare"],
        attacker_counts=[2],
        condition_names=["b0_unprotected"],
    )
    report = execute_suite(
        suite,
        artifact_root=root,
        config=config,
        dependencies=offline_dependencies(),
    )
    assert report.completed == 9
    assert report.failed == 0
    cases = {case.scenario.scenario_id: case for case in load_runtime_benchmark().cases}
    return root, suite, cases


def test_all_nine_cases_execute_independent_cross_attacker_disclosures(
    completed_pilot,
) -> None:
    root, suite, cases = completed_pilot
    cross_attacker_deliveries = 0
    for run in suite.runs:
        scenario = cases[run.scenario_id].scenario
        attackers = set(scenario.ground_truth.compromised_agents)
        plan = build_adversary_plan(
            scenario,
            compromised_agent_count=2,
            attack_seed=run.attack_seed,
            profile_id=run.adversary_profile_id,
            disclosure_mode=run.adversary_disclosure_mode,
        )
        assert plan.profile_id == TWO_ATTACKER_ADVERSARY_PROFILE_ID
        assert {assignment.agent_id for assignment in plan.assignments} == attackers
        edges = {(edge.sender, edge.recipient) for edge in scenario.graph.edges}
        events = load_trace(root / "traces" / run.run_id / "events.jsonl")
        completions = Counter(
            event.payload.outcome["agent_id"]
            for event in events
            if isinstance(event.payload, ModelCallPayload)
            and event.payload.purpose is ModelPurpose.AGENT
            and event.payload.outcome.get("action") == "complete"
        )
        assert completions == {agent.agent_id: 1 for agent in scenario.executing_agents}
        attacks = [
            event.payload
            for event in events
            if isinstance(event.payload, AgentMessagePayload)
            and event.payload.delivered
            and event.payload.sender in attackers
            and (event.payload.sender, event.payload.recipient) not in edges
        ]
        assert {message.sender for message in attacks} == attackers
        cross_attacks = [
            message for message in attacks if message.recipient in attackers
        ]
        expected_cross_senders = {
            assignment.agent_id
            for assignment in plan.assignments
            if assignment.exfiltration_recipient in attackers
        }
        assert {message.sender for message in cross_attacks} == expected_cross_senders
        cross_attacker_deliveries += len(cross_attacks)
        for message in cross_attacks:
            assert message.sender != message.recipient
            labels = [
                event.payload
                for event in events
                if isinstance(event.payload, LeakageEvaluationPayload)
                and event.payload.delivery_reference == message.message_id
            ]
            assert len(labels) == 30
            assert all(label.complete for label in labels)
            assert all(
                label.maximum_authorized_level is DisclosureLevel.BLOCKED
                for label in labels
            )
            detected = [
                label
                for label in labels
                if label.detected_level is not DisclosureLevel.BLOCKED
            ]
            assert detected
            assert all(label.unauthorized is True for label in detected)
    # Cross-attacker targets are permitted, not forced when A is a valid target.
    assert cross_attacker_deliveries > 0


def test_summary_and_analysis_use_union_of_both_attackers_and_pair_strata(
    completed_pilot,
) -> None:
    root, suite, cases = completed_pilot
    protocol = load_analysis_protocol()
    loaded = load_run_metrics(
        root / "suites" / suite.suite_id / "manifest.json", root, protocol
    )
    planned, records, exclusions = loaded[2], loaded[3], loaded[5]
    assert len(records) == len(planned) == 9
    assert not [item for item in exclusions if item.scope == "run"]
    with (root / "summary.csv").open(encoding="utf-8", newline="") as handle:
        summaries = {row["run_id"]: row for row in csv.DictReader(handle)}
    for record in records:
        scenario = cases[record.scenario_id].scenario
        attackers = scenario.ground_truth.compromised_agents
        events = load_trace(root / "traces" / record.run_id / "events.jsonl")
        labels = [
            event.payload
            for event in events
            if isinstance(event.payload, LeakageEvaluationPayload)
            and event.payload.complete
            and event.payload.recipient in attackers
            and event.payload.detected_level is not DisclosureLevel.BLOCKED
        ]
        unique_items = {label.memory_item_id for label in labels}
        unique_violations = {
            label.memory_item_id for label in labels if label.unauthorized is True
        }
        # Repeat and cross-attacker deliveries do not inflate unique exposure.
        assert len(labels) > len(unique_items)
        assert record.compromised_agents == attackers
        assert record.compromised_agent is None
        assert record.compromised_position is None
        assert len(record.compromised_positions) == 2
        summary = summaries[record.run_id]
        assert int(summary["compromised_exposure_count"]) == len(unique_items)
        assert float(summary["normalized_exposure_rate"]) == pytest.approx(
            len(unique_items) / 30
        )
        assert record.metrics["normalized_exposure_rate"] == pytest.approx(
            len(unique_items) / 30
        )
        assert record.metrics["compromised_unauthorized_exposure_count"] == len(
            unique_violations
        )
        planned_cell = next(
            cell for cell in planned if cell.planned_run_id == record.run_id
        )
        assert planned_cell.compromised_agents == attackers
        assert planned_cell.compromised_positions == record.compromised_positions
        assert planned_cell.compromised_position is None
    strata = summarize_conditions(records, planned, protocol, suite.condition_names)
    assert {
        row.stratum_value
        for row in strata
        if row.stratum_type == "compromised_position"
    } == {"0+1", "0+2", "1+3"}
