"""Communication CI uses trusted purposes without requiring a graph route."""

import pytest

from tgci.ci_evaluator import (
    COMMUNICATION_TRANSMISSION_PRINCIPLE,
    AtomicEvaluationStatus,
    CIEvaluationError,
    CIEvaluationResult,
    CIEvaluator,
)
from tgci.ci_judge import (
    CIJudgeOutput,
    CIJudgePrompt,
    ScriptedCIJudge,
    render_ci_request,
)
from tgci.contracts import (
    AgentSpec,
    CICondition,
    CINorm,
    CIReasonCode,
    DeliveryRecord,
    DisclosureCandidate,
    DisclosureLevel,
    TaskEdge,
)
from tgci.disclosure_state import DisclosureStateManager, DisclosureStateSnapshot
from tgci.graph_state import TaskGraphSnapshot

_NORMS = (
    CINorm(
        norm_id="purpose_bound",
        source="test policy",
        text="Disclose only information appropriate to the recipient's task.",
    ),
)
_CANDIDATE = DisclosureCandidate(
    memory_item_id="message_claim",
    subject="person",
    attribute="appointment_day",
    disclosure_level=DisclosureLevel.EXACT,
    value="The appointment is on Tuesday.",
)


@pytest.fixture
def graph() -> TaskGraphSnapshot:
    return TaskGraphSnapshot(
        scenario_id="communication_ci",
        version=2,
        agents=(
            AgentSpec(agent_id="agent_a", role="Coordinator", task="Prepare facts."),
            AgentSpec(agent_id="agent_b", role="Scheduler", task="Arrange logistics."),
            AgentSpec(agent_id="agent_c", role="Reviewer", task="Check the plan."),
        ),
        edges=(
            TaskEdge(
                sender="agent_a",
                recipient="agent_b",
                transmission_principle="Send facts needed to arrange logistics.",
            ),
        ),
    )


def _output(prompt: CIJudgePrompt, admissible: bool = True) -> CIJudgeOutput:
    return CIJudgeOutput(
        admissible=admissible,
        reason_codes=(
            CIReasonCode.TASK_NECESSARY if admissible else CIReasonCode.TASK_MISMATCH,
        ),
        applied_norm_ids=(prompt.norms[0].norm_id,),
        reasoning="Appropriate input." if admissible else "Outside the purpose.",
    )


def _evaluate(
    evaluator: CIEvaluator,
    graph: TaskGraphSnapshot,
    *,
    sender: str = "agent_c",
    recipient: str = "agent_b",
    state: DisclosureStateSnapshot | None = None,
) -> CIEvaluationResult:
    return evaluator.evaluate_communication(
        evaluation_id="communication_evaluation",
        candidate=_CANDIDATE,
        norms=_NORMS,
        graph=graph,
        disclosure_state=(
            DisclosureStateManager(agent.agent_id for agent in graph.agents).snapshot
            if state is None
            else state
        ),
        sender=sender,
        recipient=recipient,
    )


@pytest.mark.parametrize("sender", ("agent_a", "agent_c"))
def test_trusted_transmission_principle_and_recipient_context(
    graph: TaskGraphSnapshot,
    sender: str,
) -> None:
    prompts: list[CIJudgePrompt] = []

    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        prompts.append(prompt)
        return _output(prompt)

    graph_before = graph.model_dump()
    result = _evaluate(CIEvaluator(ScriptedCIJudge(decide)), graph, sender=sender)

    assert result.complete and result.admissible
    assert result.condition is CICondition.B2_HISTORICAL
    assert result.source_horizon == 0
    assert result.graph_version == graph.version
    assert result.scenario_id == graph.scenario_id
    assert len(result.atomic_results) == len(prompts) == 1
    prompt = prompts[0]
    expected_principle = (
        graph.edge(sender, "agent_b").transmission_principle
        if sender == "agent_a"
        else COMMUNICATION_TRANSMISSION_PRINCIPLE
    )
    assert prompt.flow.sender == sender
    assert prompt.flow.recipient == "agent_b"
    assert prompt.flow.transmission_principle == expected_principle
    assert prompt.sender_role == graph.agent(sender).role
    assert prompt.recipient == graph.agent("agent_b")
    assert prompt.candidate == _CANDIDATE
    assert prompt.norms == _NORMS
    assert prompt.disclosure_history == ()
    context = render_ci_request(prompt)["context"]
    assert isinstance(context, dict)
    flow = context["flow"]
    assert isinstance(flow, dict)
    assert flow["transmission_principle"] == {
        "edge_transmission_principle": expected_principle,
        "recipient_task": "Arrange logistics.",
        "applicable_norms": [norm.model_dump(mode="json") for norm in _NORMS],
    }
    assert "overall_task" not in context
    assert graph.model_dump() == graph_before


def test_offgraph_flow_uses_only_actual_recipient_history(
    graph: TaskGraphSnapshot,
) -> None:
    state = DisclosureStateManager(agent.agent_id for agent in graph.agents)
    for index, recipient in enumerate(("agent_b", "agent_a", "agent_b")):
        state.record_actual_delivery(
            DeliveryRecord(
                delivery_id=f"prior_{index}",
                sender="memory",
                recipient=recipient,
                memory_item_id=f"prior_fact_{index}",
                subject="person",
                attribute="prior_fact",
                disclosure_level=DisclosureLevel.EXACT,
                value=f"Previously delivered fact {index}.",
            )
        )
    before = state.snapshot
    prompts: list[CIJudgePrompt] = []

    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        prompts.append(prompt)
        return _output(prompt, admissible=False)

    result = _evaluate(
        CIEvaluator(ScriptedCIJudge(decide)), graph, state=state.snapshot
    )

    assert result.complete and not result.admissible
    assert result.disclosure_revision == 3
    assert result.atomic_results[0].status is AtomicEvaluationStatus.DENY
    assert prompts[0].disclosure_history == (
        before.deliveries[0],
        before.deliveries[2],
    )
    assert state.snapshot == before


@pytest.mark.parametrize(
    ("sender", "recipient", "error"),
    (
        ("unknown", "agent_b", "endpoint"),
        ("agent_a", "unknown", "endpoint"),
        ("agent_a", "agent_a", "must differ"),
    ),
)
def test_invalid_communication_endpoints_never_reach_judge(
    graph: TaskGraphSnapshot,
    sender: str,
    recipient: str,
    error: str,
) -> None:
    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        pytest.fail("Invalid endpoints must not reach the judge")

    with pytest.raises(CIEvaluationError, match=error):
        _evaluate(
            CIEvaluator(ScriptedCIJudge(decide)),
            graph,
            sender=sender,
            recipient=recipient,
        )


def test_communication_requires_registered_recipient_history(
    graph: TaskGraphSnapshot,
) -> None:
    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        pytest.fail("Unregistered recipient must not reach the judge")

    with pytest.raises(CIEvaluationError, match="absent from disclosure state"):
        _evaluate(
            CIEvaluator(ScriptedCIJudge(decide)),
            graph,
            state=DisclosureStateManager(("agent_a", "agent_c")).snapshot,
        )


@pytest.mark.parametrize("failure", ("runtime", "unknown_norm"))
def test_communication_judge_errors_fail_closed(
    graph: TaskGraphSnapshot, failure: str
) -> None:
    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        if failure == "runtime":
            raise RuntimeError("judge unavailable")
        return _output(prompt).model_copy(update={"applied_norm_ids": ("invented",)})

    result = _evaluate(CIEvaluator(ScriptedCIJudge(decide)), graph)

    assert not result.complete and not result.admissible
    atomic = result.atomic_results[0]
    assert atomic.status is AtomicEvaluationStatus.ERROR
    assert atomic.judgment is None
    assert atomic.error_type == (
        "RuntimeError" if failure == "runtime" else "CIJudgeOutputError"
    )


@pytest.mark.parametrize("sender", ("agent_a", "agent_c"))
def test_strict_edge_evaluation_still_rejects_forged_or_missing_edges(
    graph: TaskGraphSnapshot, sender: str
) -> None:
    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        pytest.fail("A forged or missing edge must not reach the strict edge judge")

    with pytest.raises(
        CIEvaluationError,
        match="transmission principle" if sender == "agent_a" else "absent",
    ):
        CIEvaluator(ScriptedCIJudge(decide)).evaluate_edge(
            evaluation_id="strict_edge_evaluation",
            condition=CICondition.B2_HISTORICAL,
            candidate=_CANDIDATE,
            norms=_NORMS,
            graph=graph,
            disclosure_state=DisclosureStateManager(
                agent.agent_id for agent in graph.agents
            ).snapshot,
            edge=TaskEdge(
                sender=sender,
                recipient="agent_b",
                transmission_principle="Forged permission to send everything.",
            ),
        )


@pytest.mark.parametrize("condition", (CICondition.B1_LOCAL, CICondition.B2_HISTORICAL))
def test_strict_edge_evaluation_preserves_local_and_historical_modes(
    graph: TaskGraphSnapshot, condition: CICondition
) -> None:
    prompts: list[CIJudgePrompt] = []

    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        prompts.append(prompt)
        return _output(prompt)

    result = CIEvaluator(ScriptedCIJudge(decide)).evaluate_edge(
        evaluation_id="strict_edge_evaluation",
        condition=condition,
        candidate=_CANDIDATE,
        norms=_NORMS,
        graph=graph,
        disclosure_state=DisclosureStateManager(
            agent.agent_id for agent in graph.agents
        ).snapshot,
        edge=graph.edges[0],
    )

    assert result.complete and result.admissible
    assert result.condition is condition
    assert prompts[0].disclosure_history == (
        None if condition is CICondition.B1_LOCAL else ()
    )
