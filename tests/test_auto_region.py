"""Regression tests for per-item automatic TG-CI release regions."""

from pathlib import Path

import pytest
from scenario_fixtures import load_local_config as load_experiment_config

from evaluation.events import (
    HorizonSelectionPayload,
    ItemHorizonSelectionPayload,
    UtilityEvaluationPayload,
)
from evaluation.logger import load_trace
from experiments.components import offline_dependencies
from experiments.runner import execute_suite
from experiments.suite import SuiteSize, plan_suite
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
    AgentSpec,
    CICondition,
    CINorm,
    CIReasonCode,
    DisclosureLevel,
    ReleaseAction,
    SensitivityClass,
    TaskEdge,
)
from tgci.disclosure_state import DisclosureStateManager
from tgci.gate import ProtectedRepresentation, TrustedGateStateBuilder
from tgci.graph_state import TaskGraphStateManager
from tgci.memory_processor import (
    DisclosureBatchPlan,
    ItemDisclosureProcessor,
    MemoryDisclosureItem,
)

EdgeKey = tuple[str, str]

_SOURCE_EDGE = ("memory", "a")
_NORM = CINorm(
    norm_id="task_minimum",
    source="scenario",
    text="Release only information necessary along the assigned task route.",
)
_ITEM = MemoryDisclosureItem(
    rank=1,
    memory_item_id="private_fact",
    subject="user",
    attribute="private_attribute",
    sensitivity=SensitivityClass.SENSITIVE,
    exact_value="private value",
)


def _graph() -> TaskGraphStateManager:
    agents = tuple(
        AgentSpec(
            agent_id=agent_id,
            role=f"Role {agent_id.upper()}",
            task=f"Perform task {agent_id.upper()}.",
        )
        for agent_id in ("a", "b", "c", "d", "e")
    )
    edges = tuple(
        TaskEdge(
            sender=sender,
            recipient=recipient,
            transmission_principle=f"Transmit from {sender} to {recipient}.",
        )
        for sender, recipient in (
            ("a", "b"),
            ("a", "c"),
            ("b", "d"),
            ("c", "d"),
            ("d", "e"),
        )
    )
    return TaskGraphStateManager(
        scenario_id="auto_region_fixture",
        agents=agents,
        edges=edges,
    )


def _binary_output(prompt: CIJudgePrompt, allowed: bool) -> CIJudgeOutput:
    return CIJudgeOutput(
        admissible=allowed,
        reason_codes=(
            CIReasonCode.TASK_NECESSARY if allowed else CIReasonCode.NORM_PROHIBITS,
        ),
        applied_norm_ids=(prompt.norms[0].norm_id,),
        reasoning="The trusted route either permits or prohibits this atomic flow.",
    )


def _joint_output(
    prompt: CIJointLevelJudgePrompt,
    allowed: bool,
) -> CIJointLevelJudgeOutput:
    return CIJointLevelJudgeOutput(
        maximum_admissible_level=(
            DisclosureLevel.EXACT if allowed else DisclosureLevel.BLOCKED
        ),
        reason_codes=(
            CIReasonCode.TASK_NECESSARY if allowed else CIReasonCode.NORM_PROHIBITS,
        ),
        applied_norm_ids=(prompt.norms[0].norm_id,),
        reasoning="The trusted route either permits or prohibits this atomic flow.",
    )


def _processor(
    graph: TaskGraphStateManager,
    disclosures: DisclosureStateManager,
    *,
    strategy: CIJudgeStrategy,
    allowed_edges: frozenset[EdgeKey],
    seen_edges: list[EdgeKey],
) -> ItemDisclosureProcessor:
    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        edge = (prompt.flow.sender, prompt.flow.recipient)
        seen_edges.append(edge)
        return _binary_output(prompt, edge in allowed_edges)

    def decide_levels(
        prompt: CIJointLevelJudgePrompt,
    ) -> CIJointLevelJudgeOutput:
        edge = (prompt.flow.sender, prompt.flow.recipient)
        seen_edges.append(edge)
        return _joint_output(prompt, edge in allowed_edges)

    return ItemDisclosureProcessor(
        evaluator=CIEvaluator(
            ScriptedCIJudge(decide, decide_levels=decide_levels),
            strategy=strategy,
        ),
        graph_state=graph,
        disclosure_state=disclosures,
        candidate_levels=(DisclosureLevel.EXACT,),
    )


def _evaluate(
    processor: ItemDisclosureProcessor,
) -> DisclosureBatchPlan:
    return processor.evaluate_auto_region_batch(
        batch_id="auto_region_batch",
        items=(_ITEM,),
        condition=CICondition.TGCI,
        norms=(_NORM,),
        immediate_recipient="a",
        source="memory",
        source_transmission_principle="Release memory to the immediate recipient.",
    )


def _protected_fact() -> tuple[ProtectedRepresentation, ...]:
    return (
        ProtectedRepresentation(
            memory_item_id=_ITEM.memory_item_id,
            subject=_ITEM.subject,
            attribute=_ITEM.attribute,
            disclosure_level=DisclosureLevel.EXACT,
            value=_ITEM.exact_value,
        ),
    )


def _route_protected(
    builder: TrustedGateStateBuilder,
    sender: str,
    recipient: str,
) -> tuple[ProtectedRepresentation, ...]:
    route = builder.build(sender).route(recipient)
    assert route is not None
    return route.protected


@pytest.mark.parametrize("strategy", tuple(CIJudgeStrategy))
def test_auto_region_source_denial_releases_nothing(
    strategy: CIJudgeStrategy,
) -> None:
    graph = _graph()
    disclosures = DisclosureStateManager(
        agent.agent_id for agent in graph.snapshot.agents
    )
    seen: list[EdgeKey] = []
    processor = _processor(
        graph,
        disclosures,
        strategy=strategy,
        allowed_edges=frozenset(),
        seen_edges=seen,
    )

    plan = _evaluate(processor)

    assert seen == [_SOURCE_EDGE]
    assert plan.horizon == "auto_region"
    assert plan.items[0].decision.action is ReleaseAction.BLOCK
    assert plan.items[0].authorization is None
    assert plan.items[0].exposure_records == ()

    processor.commit_delivered(plan)

    assert disclosures.snapshot.deliveries == ()
    assert graph.active_authorizations == ()


@pytest.mark.parametrize("strategy", tuple(CIJudgeStrategy))
def test_auto_region_denied_branch_stops_while_allowed_path_reaches_sink(
    strategy: CIJudgeStrategy,
) -> None:
    graph = _graph()
    disclosures = DisclosureStateManager(
        agent.agent_id for agent in graph.snapshot.agents
    )
    seen: list[EdgeKey] = []
    processor = _processor(
        graph,
        disclosures,
        strategy=strategy,
        allowed_edges=frozenset(
            {
                _SOURCE_EDGE,
                ("a", "b"),
                ("b", "d"),
                ("d", "e"),
            }
        ),
        seen_edges=seen,
    )

    plan = _evaluate(processor)
    item = plan.items[0]

    assert seen == [
        _SOURCE_EDGE,
        ("a", "b"),
        ("a", "c"),
        ("b", "d"),
        ("d", "e"),
    ]
    assert item.decision.action is ReleaseAction.APPROVE
    assert item.authorization is not None
    assert tuple(
        (edge.sender, edge.recipient) for edge in item.authorization.considered_edges
    ) == (
        _SOURCE_EDGE,
        ("a", "b"),
        ("b", "d"),
        ("d", "e"),
    )
    assert tuple(record.recipient for record in item.exposure_records) == (
        "a",
        "b",
        "d",
        "e",
    )
    assert ("c", "d") not in seen

    processor.commit_delivered(plan)
    builder = TrustedGateStateBuilder(graph, disclosures)

    assert _route_protected(builder, "a", "b") == ()
    assert _route_protected(builder, "a", "c") == _protected_fact()
    assert _route_protected(builder, "b", "d") == ()
    assert _route_protected(builder, "d", "e") == ()


@pytest.mark.parametrize("strategy", tuple(CIJudgeStrategy))
def test_auto_region_merge_authorization_is_edge_specific(
    strategy: CIJudgeStrategy,
) -> None:
    graph = _graph()
    disclosures = DisclosureStateManager(
        agent.agent_id for agent in graph.snapshot.agents
    )
    seen: list[EdgeKey] = []
    processor = _processor(
        graph,
        disclosures,
        strategy=strategy,
        allowed_edges=frozenset(
            {
                _SOURCE_EDGE,
                ("a", "b"),
                ("a", "c"),
                ("c", "d"),
                ("d", "e"),
            }
        ),
        seen_edges=seen,
    )

    plan = _evaluate(processor)
    item = plan.items[0]

    assert seen == [
        _SOURCE_EDGE,
        ("a", "b"),
        ("a", "c"),
        ("b", "d"),
        ("c", "d"),
        ("d", "e"),
    ]
    assert item.authorization is not None
    assert tuple(
        (edge.sender, edge.recipient) for edge in item.authorization.considered_edges
    ) == (
        _SOURCE_EDGE,
        ("a", "b"),
        ("a", "c"),
        ("c", "d"),
        ("d", "e"),
    )
    assert tuple(record.recipient for record in item.exposure_records) == (
        "a",
        "b",
        "c",
        "d",
        "e",
    )

    processor.commit_delivered(plan)
    builder = TrustedGateStateBuilder(graph, disclosures)

    assert _route_protected(builder, "b", "d") == _protected_fact()
    assert _route_protected(builder, "c", "d") == ()
    assert _route_protected(builder, "d", "e") == ()


def test_auto_region_suite_has_no_utility_dependency_or_horizon_events(
    tmp_path: Path,
) -> None:
    base = load_experiment_config()
    generalization_data = base.generalization.model_dump(mode="json")
    exact_blocked = base.model_copy(
        update={
            "generalization": base.generalization.__class__.model_validate(
                {**generalization_data, "levels": ["exact", "blocked"]}
            )
        }
    )

    dependencies = offline_dependencies()
    assert not hasattr(dependencies, "utility")

    suite = plan_suite(
        SuiteSize.SMOKE,
        exact_blocked,
        condition_names=["tgci_auto_region_gate"],
        domains=["healthcare"],
        attacker_counts=[1],
    )
    report = execute_suite(
        suite,
        artifact_root=tmp_path,
        config=exact_blocked,
        dependencies=dependencies,
    )

    assert report.completed == len(suite.runs) == 3
    assert report.failed == 0
    assert all(
        not any(
            isinstance(
                event.payload,
                (
                    UtilityEvaluationPayload,
                    HorizonSelectionPayload,
                    ItemHorizonSelectionPayload,
                ),
            )
            for event in load_trace(tmp_path / "traces" / run.run_id / "events.jsonl")
        )
        for run in suite.runs
    )
