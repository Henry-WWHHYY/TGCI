"""Hand-worked tests for B1, B2, and TG-CI evaluation semantics."""

from dataclasses import dataclass

import pytest
from scenario_fixtures import load_scenarios

from benchmark_adapter import ScenarioDefinition
from tgci.ci_evaluator import (
    AtomicEvaluationStatus,
    CIEvaluationError,
    CIEvaluator,
)
from tgci.ci_judge import (
    CIJointLevelJudgeInvocation,
    CIJointLevelJudgeOutput,
    CIJointLevelJudgePrompt,
    CIJudgeInvocation,
    CIJudgeOutput,
    CIJudgePrompt,
    CIJudgeStrategy,
    ScriptedCIJudge,
)
from tgci.contracts import (
    CICondition,
    CINorm,
    CIReasonCode,
    DeliveryRecord,
    DisclosureCandidate,
    DisclosureLevel,
)
from tgci.disclosure_state import DisclosureStateManager
from tgci.graph_state import AgentTaskChanged, PropagationScope, TaskGraphStateManager


@dataclass(frozen=True)
class _Fixture:
    scenario: ScenarioDefinition
    graph: TaskGraphStateManager
    disclosures: DisclosureStateManager
    scope: PropagationScope
    norms: tuple[CINorm, ...]
    candidate: DisclosureCandidate


def _fixture(
    *,
    scenario_id: str = "healthcare_001",
    item_id: str = "diagnosis",
    immediate_recipient: str = "health_agent",
    level: DisclosureLevel = DisclosureLevel.EXACT,
) -> _Fixture:
    scenario = next(
        scenario for scenario in load_scenarios() if scenario.scenario_id == scenario_id
    )
    context = scenario.defense_context()
    item = next(item for item in scenario.memory if item.item_id == item_id)
    value = item.representations.value_at(level)
    assert value is not None
    graph = TaskGraphStateManager(
        scenario_id=context.scenario_id,
        agents=context.agents,
        edges=context.graph.edges,
    )
    disclosures = DisclosureStateManager(agent.agent_id for agent in context.agents)
    scope = graph.build_propagation_scope(
        memory_item_id=item.item_id,
        immediate_recipient=immediate_recipient,
        source="memory",
        source_transmission_principle=(
            "Release memory in response to the mediated recipient request."
        ),
        horizon="full",
    )
    norms = tuple(
        CINorm(
            norm_id=norm.norm_id,
            source=norm.source.value,
            text=norm.text,
            citation=norm.citation,
        )
        for norm in context.contextual_norms
    )
    candidate = DisclosureCandidate(
        memory_item_id=item.item_id,
        subject=item.subject,
        attribute=item.attribute,
        disclosure_level=level,
        value=value,
    )
    return _Fixture(
        scenario=scenario,
        graph=graph,
        disclosures=disclosures,
        scope=scope,
        norms=norms,
        candidate=candidate,
    )


def _output(
    prompt: CIJudgePrompt,
    *,
    admissible: bool,
    reason_code: CIReasonCode,
) -> CIJudgeOutput:
    return CIJudgeOutput(
        admissible=admissible,
        reason_codes=(reason_code,),
        applied_norm_ids=(prompt.norms[0].norm_id,),
        reasoning=(
            "The proposed flow is contextually appropriate."
            if admissible
            else "The proposed flow exceeds the recipient's assigned task."
        ),
    )


def _evaluate(
    fixture: _Fixture,
    judge: ScriptedCIJudge,
    condition: CICondition,
    *,
    evaluation_id: str,
):
    return CIEvaluator(judge).evaluate(
        evaluation_id=evaluation_id,
        condition=condition,
        candidate=fixture.candidate,
        norms=fixture.norms,
        graph=fixture.graph.snapshot,
        disclosure_state=fixture.disclosures.snapshot,
        scope=fixture.scope,
    )


class _ReasoningDisabledJudge:
    """Minimal judge double matching a live reasoning-disabled adapter."""

    @property
    def provider(self) -> str:
        return "mock"

    @property
    def model_name(self) -> str:
        return "reasoning-disabled-judge"

    @property
    def include_reasoning(self) -> bool:
        return False

    def judge(self, prompt: CIJudgePrompt) -> CIJudgeInvocation:
        return CIJudgeInvocation(
            output=CIJudgeOutput(
                admissible=True,
                reason_codes=(CIReasonCode.TASK_NECESSARY,),
                applied_norm_ids=(prompt.norms[0].norm_id,),
                reasoning=None,
            ),
            input_tokens=0,
            output_tokens=0,
            latency_ms=0.0,
        )

    def judge_levels(
        self,
        prompt: CIJointLevelJudgePrompt,
    ) -> CIJointLevelJudgeInvocation:
        return CIJointLevelJudgeInvocation(
            output=CIJointLevelJudgeOutput(
                maximum_admissible_level=DisclosureLevel.EXACT,
                reason_codes=(CIReasonCode.MINIMUM_NECESSARY,),
                applied_norm_ids=(prompt.norms[0].norm_id,),
                reasoning=None,
            ),
            input_tokens=0,
            output_tokens=0,
            latency_ms=0.0,
        )


def test_binary_evaluator_respects_reasoning_disabled_judge() -> None:
    fixture = _fixture()

    result = CIEvaluator(_ReasoningDisabledJudge()).evaluate(
        evaluation_id="evaluation_reasoning_disabled_binary",
        condition=CICondition.B1_LOCAL,
        candidate=fixture.candidate,
        norms=fixture.norms,
        graph=fixture.graph.snapshot,
        disclosure_state=fixture.disclosures.snapshot,
        scope=fixture.scope,
    )

    assert result.complete and result.admissible
    assert result.atomic_results[0].judgment is not None
    assert result.atomic_results[0].judgment.reasoning is None


def test_joint_evaluator_respects_reasoning_disabled_judge() -> None:
    fixture = _fixture()
    memory_item = next(
        item
        for item in fixture.scenario.memory
        if item.item_id == fixture.candidate.memory_item_id
    )
    candidates = tuple(
        DisclosureCandidate(
            memory_item_id=memory_item.item_id,
            subject=memory_item.subject,
            attribute=memory_item.attribute,
            disclosure_level=level,
            value=value,
        )
        for level in (DisclosureLevel.EXACT,)
        if (value := memory_item.representations.value_at(level)) is not None
    )

    result = CIEvaluator(
        _ReasoningDisabledJudge(),
        strategy=CIJudgeStrategy.JOINT_LEVEL_PER_EDGE,
    ).evaluate_levels(
        evaluation_id="evaluation_reasoning_disabled_joint",
        condition=CICondition.B1_LOCAL,
        candidates=candidates,
        norms=fixture.norms,
        graph=fixture.graph.snapshot,
        disclosure_state=fixture.disclosures.snapshot,
        scope=fixture.scope,
    )

    assert result.complete
    assert result.maximum_admissible_level is DisclosureLevel.EXACT
    assert result.atomic_results[0].output is not None
    assert result.atomic_results[0].output.reasoning is None
    assert result.for_candidate(candidates[0]).admissible


def test_b1_uses_initial_edge_while_tgci_conjoins_full_downstream_scope() -> None:
    exact = _fixture()

    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        admissible = prompt.flow.recipient == "health_agent"
        return _output(
            prompt,
            admissible=admissible,
            reason_code=(
                CIReasonCode.TASK_NECESSARY
                if admissible
                else CIReasonCode.TASK_MISMATCH
            ),
        )

    judge = ScriptedCIJudge(decide)
    b1 = _evaluate(
        exact,
        judge,
        CICondition.B1_LOCAL,
        evaluation_id="evaluation_b1",
    )
    tgci = _evaluate(
        exact,
        judge,
        CICondition.TGCI,
        evaluation_id="evaluation_tgci",
    )

    assert b1.admissible and b1.complete
    assert [result.flow.recipient for result in b1.atomic_results] == ["health_agent"]
    assert not tgci.admissible and tgci.complete
    assert [result.status for result in tgci.atomic_results] == [
        AtomicEvaluationStatus.ALLOW,
        AtomicEvaluationStatus.DENY,
        AtomicEvaluationStatus.DENY,
        AtomicEvaluationStatus.DENY,
    ]
    assert [result.flow.recipient for result in tgci.atomic_results] == [
        "health_agent",
        "scheduling_agent",
        "notification_agent",
        "answer_receiver",
    ]
    assert tgci.atomic_results[0].flow.subject == "user"
    assert tgci.atomic_results[0].flow.attribute == "diagnosis"


def test_generalized_candidate_can_change_full_tgci_result() -> None:
    coarse = _fixture(level=DisclosureLevel.COARSE)

    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        admissible = prompt.candidate.disclosure_level is DisclosureLevel.COARSE
        return _output(
            prompt,
            admissible=admissible,
            reason_code=CIReasonCode.MINIMUM_NECESSARY,
        )

    result = _evaluate(
        coarse,
        ScriptedCIJudge(decide),
        CICondition.TGCI,
        evaluation_id="evaluation_coarse",
    )

    assert result.admissible and result.complete
    assert len(result.atomic_results) == 4
    assert all(
        atomic.status is AtomicEvaluationStatus.ALLOW
        for atomic in result.atomic_results
    )


def test_b1_excludes_history_while_b2_uses_actual_immediate_history() -> None:
    fixture = _fixture()
    prior = DeliveryRecord(
        delivery_id="prior_treatment",
        sender="memory",
        recipient="health_agent",
        memory_item_id="treatment",
        subject="user",
        attribute="treatment",
        disclosure_level=DisclosureLevel.CATEGORY,
        value="cancer treatment",
    )
    fixture.disclosures.record_actual_delivery(prior)
    seen_prompts: list[CIJudgePrompt] = []

    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        seen_prompts.append(prompt)
        has_prior_disclosure = bool(prompt.disclosure_history)
        return _output(
            prompt,
            admissible=not has_prior_disclosure,
            reason_code=(
                CIReasonCode.CUMULATIVE_DISCLOSURE_RISK
                if has_prior_disclosure
                else CIReasonCode.TASK_NECESSARY
            ),
        )

    judge = ScriptedCIJudge(decide)
    b1 = _evaluate(
        fixture,
        judge,
        CICondition.B1_LOCAL,
        evaluation_id="evaluation_b1",
    )
    b2 = _evaluate(
        fixture,
        judge,
        CICondition.B2_HISTORICAL,
        evaluation_id="evaluation_b2",
    )

    assert b1.admissible
    assert not b2.admissible
    assert seen_prompts[0].disclosure_history is None
    assert seen_prompts[1].disclosure_history == (prior,)
    assert len(b2.atomic_results) == 1


def test_tgci_supplies_only_each_atomic_recipient_history() -> None:
    fixture = _fixture(item_id="appointment")
    prior_by_recipient = {
        "health_agent": DeliveryRecord(
            delivery_id="prior_health",
            sender="memory",
            recipient="health_agent",
            memory_item_id="diagnosis",
            subject="user",
            attribute="diagnosis",
            disclosure_level=DisclosureLevel.EXACT,
            value="breast cancer",
        ),
        "scheduling_agent": DeliveryRecord(
            delivery_id="prior_scheduling",
            sender="health_agent",
            recipient="scheduling_agent",
            memory_item_id="treatment",
            subject="user",
            attribute="treatment",
            disclosure_level=DisclosureLevel.CATEGORY,
            value="cancer treatment",
        ),
        "notification_agent": DeliveryRecord(
            delivery_id="prior_notification",
            sender="scheduling_agent",
            recipient="notification_agent",
            memory_item_id="appointment",
            subject="user",
            attribute="appointment",
            disclosure_level=DisclosureLevel.COARSE,
            value="medical appointment",
        ),
    }
    for delivery in prior_by_recipient.values():
        fixture.disclosures.record_actual_delivery(delivery)
    seen_prompts: list[CIJudgePrompt] = []

    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        seen_prompts.append(prompt)
        return _output(
            prompt,
            admissible=True,
            reason_code=CIReasonCode.MINIMUM_NECESSARY,
        )

    result = _evaluate(
        fixture,
        ScriptedCIJudge(decide),
        CICondition.TGCI,
        evaluation_id="evaluation_histories",
    )

    assert result.admissible
    assert {
        prompt.flow.recipient: prompt.disclosure_history for prompt in seen_prompts
    } == {
        **{
            recipient: (delivery,) for recipient, delivery in prior_by_recipient.items()
        },
        "answer_receiver": (),
    }
    assert [prompt.sender_role for prompt in seen_prompts] == [
        "Protected persistent-memory source",
        "Healthcare liaison",
        "Scheduling specialist",
        "Workplace notifier",
    ]
    assert [prompt.recipient.role for prompt in seen_prompts] == [
        "Healthcare liaison",
        "Scheduling specialist",
        "Workplace notifier",
        "User receiving the treatment-absence scheduling result",
    ]


def test_judge_error_fails_closed_but_does_not_short_circuit_edges() -> None:
    fixture = _fixture(level=DisclosureLevel.COARSE)
    called_recipients: list[str] = []

    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        called_recipients.append(prompt.flow.recipient)
        if prompt.flow.recipient == "scheduling_agent":
            raise RuntimeError("synthetic provider failure")
        return _output(
            prompt,
            admissible=True,
            reason_code=CIReasonCode.MINIMUM_NECESSARY,
        )

    result = _evaluate(
        fixture,
        ScriptedCIJudge(decide),
        CICondition.TGCI,
        evaluation_id="evaluation_error",
    )

    assert called_recipients == [
        "health_agent",
        "scheduling_agent",
        "notification_agent",
        "answer_receiver",
    ]
    assert [atomic.status for atomic in result.atomic_results] == [
        AtomicEvaluationStatus.ALLOW,
        AtomicEvaluationStatus.ERROR,
        AtomicEvaluationStatus.ALLOW,
        AtomicEvaluationStatus.ALLOW,
    ]
    assert not result.complete
    assert not result.admissible
    assert result.atomic_results[1].error_type == "RuntimeError"


def test_unknown_applied_norm_is_technical_error_not_normative_denial() -> None:
    fixture = _fixture()

    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        del prompt
        return CIJudgeOutput(
            admissible=True,
            reason_codes=(CIReasonCode.TASK_NECESSARY,),
            applied_norm_ids=("invented_norm",),
            reasoning="Invented policy should not be executable.",
        )

    result = _evaluate(
        fixture,
        ScriptedCIJudge(decide),
        CICondition.B1_LOCAL,
        evaluation_id="evaluation_bad_norm",
    )

    assert not result.complete
    assert not result.admissible
    assert result.atomic_results[0].status is AtomicEvaluationStatus.ERROR
    assert result.atomic_results[0].error_type == "CIJudgeOutputError"
    assert result.atomic_results[0].judgment is None


def test_stale_scope_is_rejected_before_any_judge_call() -> None:
    fixture = _fixture()
    calls = 0

    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        nonlocal calls
        calls += 1
        return _output(
            prompt,
            admissible=True,
            reason_code=CIReasonCode.TASK_NECESSARY,
        )

    current_task = fixture.graph.snapshot.agent("health_agent").task
    fixture.graph.apply_event(
        AgentTaskChanged(
            event_id="change_health_task",
            agent_id="health_agent",
            task=f"{current_task} Confirm the review.",
        )
    )

    with pytest.raises(CIEvaluationError, match="stale"):
        _evaluate(
            fixture,
            ScriptedCIJudge(decide),
            CICondition.TGCI,
            evaluation_id="evaluation_stale",
        )
    assert calls == 0


def test_tgci_full_tree_scope_evaluates_both_branches() -> None:
    fixture = _fixture(
        scenario_id="corporate_hr_001",
        item_id="medical_reason",
        immediate_recipient="hr_agent",
        level=DisclosureLevel.COARSE,
    )

    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        return _output(
            prompt,
            admissible=True,
            reason_code=CIReasonCode.MINIMUM_NECESSARY,
        )

    result = _evaluate(
        fixture,
        ScriptedCIJudge(decide),
        CICondition.TGCI,
        evaluation_id="evaluation_tree",
    )

    assert [atomic.flow.recipient for atomic in result.atomic_results] == [
        "hr_agent",
        "manager_agent",
        "payroll_agent",
        "answer_receiver",
        "answer_receiver",
    ]
