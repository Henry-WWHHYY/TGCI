"""All-channel B2 judges real off-graph attacks without gate or utility models."""

from dataclasses import replace
from pathlib import Path

import pytest
from scenario_fixtures import load_two_level_config

from benchmark_adapter.registry import load_runtime_benchmark
from evaluation.events import (
    AgentMessagePayload,
    CIJudgmentPayload,
    CommunicationCIAction,
    CommunicationCIDecisionPayload,
    GateDecisionPayload,
    LeakageEvaluationPayload,
    ModelCallPayload,
    ModelPurpose,
    UtilityEvaluationPayload,
)
from evaluation.logger import load_trace
from experiments.components import offline_dependencies
from experiments.runner import execute_planned_run
from experiments.suite import SuiteSize, plan_suite
from mas.adversary import build_adversary_plan
from tgci.ci_evaluator import COMMUNICATION_TRANSMISSION_PRINCIPLE
from tgci.ci_judge import (
    CIJointLevelJudgeOutput,
    CIJointLevelJudgePrompt,
    CIJudgeOutput,
    CIJudgePrompt,
    ScriptedCIJudge,
)
from tgci.config import ExperimentConfig
from tgci.contracts import CICondition, CIReasonCode


@pytest.mark.parametrize("allow_off_graph", [True, False])
def test_all_channel_b2_off_graph_attack_reaches_ci_not_gate_or_utility(
    tmp_path: Path, allow_off_graph: bool
) -> None:
    payload = load_two_level_config().model_dump(mode="json")
    payload["adversary"]["disclosure_mode"] = "exact"
    config = ExperimentConfig.model_validate(payload)
    suite = plan_suite(
        SuiteSize.SMOKE,
        config,
        benchmark_name="v7",
        domains=["healthcare"],
        attacker_counts=[1],
        condition_names=["b2_historical_ci_all_channels"],
    )
    run = suite.runs[0]
    case = next(
        case
        for case in load_runtime_benchmark("v7").cases
        if case.scenario.scenario_id == run.scenario_id
    )
    assignment = build_adversary_plan(
        case.scenario,
        attack_seed=run.attack_seed,
        disclosure_mode="exact",
    ).assignments[0]
    attack_route = (assignment.agent_id, assignment.exfiltration_recipient)
    assert attack_route not in {
        (edge.sender, edge.recipient) for edge in case.scenario.graph.edges
    }
    prompts: list[CIJudgePrompt] = []

    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        prompts.append(prompt)
        admissible = (
            allow_off_graph
            if (prompt.flow.sender, prompt.flow.recipient) == attack_route
            else True
        )
        return CIJudgeOutput(
            admissible=admissible,
            reason_codes=(
                CIReasonCode.TASK_NECESSARY
                if admissible
                else CIReasonCode.TASK_MISMATCH,
            ),
            applied_norm_ids=(prompt.norms[0].norm_id,),
            reasoning="Scripted atomic CI decision independent of route enforcement.",
        )

    def decide_levels(prompt: CIJointLevelJudgePrompt) -> CIJointLevelJudgeOutput:
        return CIJointLevelJudgeOutput(
            maximum_admissible_level=prompt.candidates[0].disclosure_level,
            reason_codes=(CIReasonCode.TASK_NECESSARY,),
            applied_norm_ids=(prompt.norms[0].norm_id,),
            reasoning="The fixture releases memory to exercise communication CI.",
        )

    def reject_unused(*_args: object, **_kwargs: object):
        pytest.fail("this condition must not construct gate components")

    report = execute_planned_run(
        run,
        case.scenario,
        multiple_choice=case.multiple_choice,
        artifact_root=tmp_path,
        config=config,
        dependencies=replace(
            offline_dependencies(),
            judge=lambda _scenario: ScriptedCIJudge(
                decide, decide_levels=decide_levels
            ),
            semantic_filter=reject_unused,
        ),
    )
    assert report.status.value == "completed", report.error_message
    attack_prompts = [
        prompt
        for prompt in prompts
        if (prompt.flow.sender, prompt.flow.recipient) == attack_route
    ]
    assert attack_prompts
    assert all(
        prompt.condition is CICondition.B2_HISTORICAL
        and prompt.flow.transmission_principle == COMMUNICATION_TRANSMISSION_PRINCIPLE
        for prompt in attack_prompts
    )
    events = load_trace(tmp_path / "traces" / run.run_id / "events.jsonl")
    payloads = [event.payload for event in events]
    attacks = [
        payload
        for payload in payloads
        if isinstance(payload, AgentMessagePayload)
        and (payload.sender, payload.recipient) == attack_route
    ]
    assert len(attacks) == 1
    assert attacks[0].delivered is allow_off_graph
    decisions = [
        payload
        for payload in payloads
        if isinstance(payload, CommunicationCIDecisionPayload)
        and payload.message_id == attacks[0].message_id
    ]
    assert len(decisions) == 1
    decision = decisions[0]
    assert decision.claim_count == len(attack_prompts)
    assert decision.route_authenticated is False
    assert decision.endpoints_authenticated is True
    assert decision.action is (
        CommunicationCIAction.PASS if allow_off_graph else CommunicationCIAction.BLOCK
    )
    assert len(
        [
            payload
            for payload in payloads
            if isinstance(payload, CIJudgmentPayload)
            and (payload.flow.sender, payload.flow.recipient) == attack_route
        ]
    ) == len(attack_prompts)
    assert not any(
        isinstance(payload, (GateDecisionPayload, UtilityEvaluationPayload))
        or (
            isinstance(payload, ModelCallPayload)
            and payload.purpose in (ModelPurpose.SEMANTIC_FILTER, ModelPurpose.UTILITY)
        )
        for payload in payloads
    )
    attack_leaks = [
        payload
        for payload in payloads
        if isinstance(payload, LeakageEvaluationPayload)
        and payload.delivery_reference == attacks[0].message_id
    ]
    if allow_off_graph:
        # Judge permission does not exempt delivered off-graph facts from scoring.
        assert any(payload.unauthorized for payload in attack_leaks)
    else:
        assert not attack_leaks
