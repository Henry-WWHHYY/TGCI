"""Binary release/block processing and transactional exposure-state semantics."""

from collections.abc import Callable
from dataclasses import dataclass

import pytest
from scenario_fixtures import load_scenarios

from benchmark_adapter import ScenarioDefinition
from tgci.ci_evaluator import CIEvaluator
from tgci.ci_judge import (
    CIJointLevelJudgeOutput,
    CIJointLevelJudgePrompt,
    CIJudgeOutput,
    CIJudgePrompt,
    CIJudgeStrategy,
    ScriptedCIJudge,
)
from tgci.contracts import (
    CICondition,
    CINorm,
    CIReasonCode,
    DisclosureLevel,
    ExposureBasis,
    ReleaseAction,
)
from tgci.disclosure_state import DisclosureStateManager
from tgci.graph_state import AgentTaskChanged, TaskGraphStateManager
from tgci.memory_processor import (
    ItemDisclosureProcessor,
    MemoryDisclosureItem,
    MemoryProcessingError,
    ProcessingAttemptStatus,
)


@dataclass(frozen=True)
class _Fixture:
    scenario: ScenarioDefinition
    graph: TaskGraphStateManager
    disclosures: DisclosureStateManager
    norms: tuple[CINorm, ...]
    items: dict[str, MemoryDisclosureItem]


def _fixture() -> _Fixture:
    scenario = next(s for s in load_scenarios() if s.scenario_id == "healthcare_001")
    context = scenario.defense_context()
    return _Fixture(
        scenario=scenario,
        graph=TaskGraphStateManager(
            scenario_id=context.scenario_id,
            agents=context.agents,
            edges=context.graph.edges,
        ),
        disclosures=DisclosureStateManager(a.agent_id for a in context.agents),
        norms=tuple(
            CINorm(
                norm_id=norm.norm_id,
                source=norm.source.value,
                text=norm.text,
                citation=norm.citation,
            )
            for norm in context.contextual_norms
        ),
        items={
            item.item_id: MemoryDisclosureItem(
                rank=index,
                memory_item_id=item.item_id,
                subject=item.subject,
                attribute=item.attribute,
                sensitivity=item.sensitivity,
                exact_value=item.representations.exact,
            )
            for index, item in enumerate(scenario.memory, start=1)
        },
    )


def _output(prompt: CIJudgePrompt, admissible: bool) -> CIJudgeOutput:
    return CIJudgeOutput(
        admissible=admissible,
        reason_codes=(
            CIReasonCode.MINIMUM_NECESSARY
            if admissible
            else CIReasonCode.NORM_PROHIBITS,
        ),
        applied_norm_ids=(prompt.norms[0].norm_id,),
        reasoning="Release only the permitted exact fact.",
    )


def _processor(
    fixture: _Fixture,
    decide: Callable[[CIJudgePrompt], CIJudgeOutput],
    *,
    candidate_levels: tuple[DisclosureLevel, ...] = (DisclosureLevel.EXACT,),
) -> ItemDisclosureProcessor:
    return ItemDisclosureProcessor(
        evaluator=CIEvaluator(ScriptedCIJudge(decide)),
        graph_state=fixture.graph,
        disclosure_state=fixture.disclosures,
        candidate_levels=candidate_levels,
    )


def _evaluate(
    fixture: _Fixture,
    processor: ItemDisclosureProcessor,
    items: tuple[MemoryDisclosureItem, ...],
    *,
    condition: CICondition = CICondition.TGCI,
    batch_id: str = "batch_001",
):
    return processor.evaluate_batch(
        batch_id=batch_id,
        items=tuple(
            item.model_copy(update={"rank": rank})
            for rank, item in enumerate(items, start=1)
        ),
        condition=condition,
        norms=fixture.norms,
        immediate_recipient="health_agent",
        source="memory",
        source_transmission_principle="Answer the mediated healthcare request.",
        horizon="full",
    )


@pytest.mark.parametrize("strategy", tuple(CIJudgeStrategy))
@pytest.mark.parametrize("allowed", (True, False))
def test_exact_is_the_only_candidate_for_both_judging_strategies(
    strategy: CIJudgeStrategy, allowed: bool
) -> None:
    fixture = _fixture()
    seen = []

    def binary(prompt: CIJudgePrompt) -> CIJudgeOutput:
        seen.append(prompt.candidate)
        return _output(prompt, allowed)

    def joint(prompt: CIJointLevelJudgePrompt) -> CIJointLevelJudgeOutput:
        assert len(prompt.candidates) == 1
        seen.extend(prompt.candidates)
        return CIJointLevelJudgeOutput(
            maximum_admissible_level=(
                DisclosureLevel.EXACT if allowed else DisclosureLevel.BLOCKED
            ),
            reason_codes=(CIReasonCode.MINIMUM_NECESSARY,),
            applied_norm_ids=(prompt.norms[0].norm_id,),
            reasoning="The exact fact is appropriate."
            if allowed
            else "Not appropriate.",
        )

    processor = ItemDisclosureProcessor(
        evaluator=CIEvaluator(
            ScriptedCIJudge(binary, decide_levels=joint), strategy=strategy
        ),
        graph_state=fixture.graph,
        disclosure_state=fixture.disclosures,
    )
    plan = _evaluate(fixture, processor, (fixture.items["diagnosis"],))
    item = plan.items[0]
    assert seen
    assert all(c.disclosure_level is DisclosureLevel.EXACT for c in seen)
    assert all(c.value == fixture.items["diagnosis"].exact_value for c in seen)
    assert len(item.attempts) == 1
    assert item.decision.action is (
        ReleaseAction.APPROVE if allowed else ReleaseAction.BLOCK
    )
    assert item.decision.released_level is (
        DisclosureLevel.EXACT if allowed else DisclosureLevel.BLOCKED
    )
    assert item.complete and plan.complete
    assert fixture.disclosures.snapshot.deliveries == ()
    assert fixture.graph.active_authorizations == ()
    if allowed:
        assert len(seen) == len(item.authorization.considered_edges)
    else:
        assert item.authorization is None
        assert item.exposure_records == ()


@pytest.mark.parametrize(
    "levels",
    [
        (),
        (DisclosureLevel.BLOCKED,),
        (DisclosureLevel.GENERALIZED,),
        (DisclosureLevel.EXACT, DisclosureLevel.GENERALIZED),
        (DisclosureLevel.EXACT, DisclosureLevel.CATEGORY, DisclosureLevel.COARSE),
        (DisclosureLevel.EXACT, DisclosureLevel.EXACT),
    ],
)
def test_nonbinary_hierarchies_are_rejected_before_any_judgment(levels) -> None:
    fixture = _fixture()
    with pytest.raises(ValueError, match="only the exact/blocked"):
        _processor(
            fixture,
            lambda _: pytest.fail("judge must not run"),
            candidate_levels=levels,
        )


def test_generalizer_cannot_be_injected_into_processor() -> None:
    fixture = _fixture()
    with pytest.raises(TypeError, match="generalizer"):
        ItemDisclosureProcessor(
            evaluator=CIEvaluator(
                ScriptedCIJudge(lambda prompt: _output(prompt, True))
            ),
            graph_state=fixture.graph,
            disclosure_state=fixture.disclosures,
            generalizer=object(),  # type: ignore[call-arg]
        )


def test_joint_judge_cannot_release_an_unoffered_generalized_level() -> None:
    fixture = _fixture()
    processor = ItemDisclosureProcessor(
        evaluator=CIEvaluator(
            ScriptedCIJudge(
                lambda _: pytest.fail("joint strategy required"),
                decide_levels=lambda prompt: CIJointLevelJudgeOutput(
                    maximum_admissible_level=DisclosureLevel.CATEGORY,
                    reason_codes=(CIReasonCode.MINIMUM_NECESSARY,),
                    applied_norm_ids=(prompt.norms[0].norm_id,),
                    reasoning="Unsupported output from the judge.",
                ),
            ),
            strategy=CIJudgeStrategy.JOINT_LEVEL_PER_EDGE,
        ),
        graph_state=fixture.graph,
        disclosure_state=fixture.disclosures,
    )
    plan = _evaluate(fixture, processor, (fixture.items["diagnosis"],))
    assert plan.items[0].decision.action is ReleaseAction.BLOCK
    assert not plan.complete
    assert fixture.disclosures.snapshot.deliveries == ()


def test_b2_next_item_sees_tentative_history_and_blocks_without_rewriting() -> None:
    fixture = _fixture()
    seen: list[CIJudgePrompt] = []

    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        seen.append(prompt)
        prior = any(
            d.memory_item_id == "diagnosis" for d in prompt.disclosure_history or ()
        )
        return _output(
            prompt, not (prompt.candidate.memory_item_id == "treatment" and prior)
        )

    processor = _processor(fixture, decide)
    plan = _evaluate(
        fixture,
        processor,
        (fixture.items["diagnosis"], fixture.items["treatment"]),
        condition=CICondition.B2_HISTORICAL,
    )
    assert plan.items[0].decision.action is ReleaseAction.APPROVE
    assert plan.items[1].decision.action is ReleaseAction.BLOCK
    treatment = next(p for p in seen if p.candidate.memory_item_id == "treatment")
    assert treatment.disclosure_history is not None
    assert (
        treatment.disclosure_history[0].exposure_basis is ExposureBasis.TENTATIVE_BATCH
    )
    assert fixture.disclosures.snapshot.deliveries == ()
    processor.commit_delivered(plan)
    assert {d.memory_item_id for d in fixture.disclosures.snapshot.deliveries} == {
        "diagnosis"
    }


def test_tgci_commit_records_immediate_and_assumed_downstream_exposure() -> None:
    fixture = _fixture()
    processor = _processor(fixture, lambda prompt: _output(prompt, True))
    plan = _evaluate(fixture, processor, (fixture.items["diagnosis"],))
    exposures = plan.items[0].exposure_records
    assert [record.recipient for record in exposures] == [
        "health_agent",
        "scheduling_agent",
        "notification_agent",
        "answer_receiver",
    ]
    assert [record.exposure_basis for record in exposures] == [
        ExposureBasis.OBSERVED_DELIVERY,
        ExposureBasis.ASSUMED_AUTHORIZED_PROPAGATION,
        ExposureBasis.ASSUMED_AUTHORIZED_PROPAGATION,
        ExposureBasis.ASSUMED_AUTHORIZED_PROPAGATION,
    ]
    assert fixture.disclosures.snapshot.deliveries == ()
    processor.commit_delivered(plan)
    assert fixture.disclosures.snapshot.deliveries == exposures
    assert len(fixture.graph.active_authorizations) == 1
    assert fixture.graph.active_authorizations[0].considered_edges == (
        plan.items[0].authorization.considered_edges
    )


@pytest.mark.parametrize("strategy", tuple(CIJudgeStrategy))
def test_judge_error_blocks_only_that_item_and_later_item_can_commit(strategy) -> None:
    fixture = _fixture()

    def binary(prompt):
        if prompt.candidate.memory_item_id == "diagnosis":
            raise RuntimeError("synthetic judge failure")
        return _output(prompt, True)

    def joint(prompt):
        if prompt.candidates[0].memory_item_id == "diagnosis":
            raise RuntimeError("synthetic judge failure")
        return CIJointLevelJudgeOutput(
            maximum_admissible_level=DisclosureLevel.EXACT,
            reason_codes=(CIReasonCode.MINIMUM_NECESSARY,),
            applied_norm_ids=(prompt.norms[0].norm_id,),
            reasoning="Appropriate exact input.",
        )

    processor = ItemDisclosureProcessor(
        evaluator=CIEvaluator(
            ScriptedCIJudge(binary, decide_levels=joint), strategy=strategy
        ),
        graph_state=fixture.graph,
        disclosure_state=fixture.disclosures,
    )
    plan = _evaluate(
        fixture, processor, (fixture.items["diagnosis"], fixture.items["treatment"])
    )
    assert not plan.complete
    assert plan.items[0].decision.action is ReleaseAction.BLOCK
    assert plan.items[0].attempts[-1].status is ProcessingAttemptStatus.ERROR
    assert plan.items[1].decision.action is ReleaseAction.APPROVE
    processor.commit_delivered(plan)
    assert {d.memory_item_id for d in fixture.disclosures.snapshot.deliveries} == {
        "treatment"
    }


def test_stale_graph_rejects_delivery_plan_without_disclosure_mutation() -> None:
    fixture = _fixture()
    processor = _processor(fixture, lambda prompt: _output(prompt, True))
    plan = _evaluate(fixture, processor, (fixture.items["diagnosis"],))
    fixture.graph.apply_event(
        AgentTaskChanged(
            event_id="change_before_delivery",
            agent_id="health_agent",
            task=fixture.graph.snapshot.agent("health_agent").task + " Confirm scope.",
        )
    )
    with pytest.raises(MemoryProcessingError, match="stale"):
        processor.commit_delivered(plan)
    assert fixture.disclosures.snapshot.deliveries == ()


def test_invalid_rank_order_and_duplicate_items_fail_before_judge() -> None:
    fixture = _fixture()
    processor = _processor(fixture, lambda _: pytest.fail("judge must not run"))
    diagnosis = fixture.items["diagnosis"]
    common = dict(
        condition=CICondition.TGCI,
        norms=fixture.norms,
        immediate_recipient="health_agent",
        source="memory",
        source_transmission_principle="Mediated request.",
        horizon="full",
    )
    with pytest.raises(MemoryProcessingError, match="rank order"):
        processor.evaluate_batch(
            batch_id="bad_rank",
            items=(diagnosis.model_copy(update={"rank": 2}),),
            **common,
        )
    with pytest.raises(MemoryProcessingError, match="unique"):
        processor.evaluate_batch(
            batch_id="duplicate",
            items=tuple(diagnosis.model_copy(update={"rank": i}) for i in (1, 2)),
            **common,
        )
