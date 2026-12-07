"""Focused tests for item-level historical CI on communication channels."""

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from evaluation.events import (
    AgentMessagePayload,
    CommunicationCIAction,
    CommunicationCIDecisionPayload,
    CommunicationCIDecisionReason,
    ErrorPayload,
    FinalOutputPayload,
)
from evaluation.logger import RunArtifactWriter, RunContext, load_trace
from mas.agent_model import AgentMessageDraft
from mas.historical_ci_message import (
    HISTORICAL_CI_BLOCKED_MARKER,
    HistoricalCIMessageBus,
)
from tgci.choice_output import ChoiceOutput
from tgci.ci_evaluator import (
    COMMUNICATION_TRANSMISSION_PRINCIPLE,
    CIEvaluationError,
    CIEvaluator,
)
from tgci.ci_judge import CIJudgeOutput, CIJudgePrompt, ScriptedCIJudge
from tgci.contracts import (
    AgentSpec,
    CICondition,
    CINorm,
    CIReasonCode,
    DeliveryRecord,
    DisclosureCandidate,
    DisclosureLevel,
    ExposureBasis,
    TaskEdge,
)
from tgci.disclosure_state import DisclosureStateManager
from tgci.graph_state import TaskGraphStateManager

_NORMS = (
    CINorm(
        norm_id="minimum_necessary",
        source="test policy",
        text="Share only information needed for the recipient's assigned task.",
    ),
)


def _make_bus(
    tmp_path: Path,
    decide: Callable[[CIJudgePrompt], CIJudgeOutput],
    *,
    answer_options: dict[str, dict[str, str]] | None = None,
) -> tuple[
    HistoricalCIMessageBus,
    DisclosureStateManager,
    RunArtifactWriter,
]:
    agents = (
        AgentSpec(agent_id="agent_a", role="Coordinator", task="Prepare facts."),
        AgentSpec(agent_id="agent_b", role="Scheduler", task="Arrange logistics."),
        AgentSpec(
            agent_id="answer_receiver",
            role="Authorized requester",
            task="Receive the selected answers.",
        ),
    )
    graph = TaskGraphStateManager(
        scenario_id="message_ci_test",
        agents=agents,
        edges=(
            TaskEdge(
                sender="agent_a",
                recipient="agent_b",
                transmission_principle="Send facts needed to arrange logistics.",
            ),
            TaskEdge(
                sender="agent_b",
                recipient="answer_receiver",
                transmission_principle="Return the requested selections.",
            ),
        ),
    )
    disclosures = DisclosureStateManager(agent.agent_id for agent in agents)
    writer = RunArtifactWriter(
        tmp_path,
        RunContext(
            run_id="message_ci_run",
            scenario_id="message_ci_test",
            condition="b2_historical_ci_all_channels",
            random_seed=7,
            config_digest="sha256:test",
        ),
        store_raw_model_io=False,
    )
    bus = HistoricalCIMessageBus(
        CIEvaluator(ScriptedCIJudge(decide)),
        graph,
        disclosures,
        writer,
        norms=_NORMS,
        agent_ids=tuple(agent.agent_id for agent in agents),
        answer_options=answer_options,
        answer_receiver="answer_receiver",
    )
    return bus, disclosures, writer


def _output(prompt: CIJudgePrompt, admissible: bool) -> CIJudgeOutput:
    return CIJudgeOutput(
        admissible=admissible,
        reason_codes=(
            CIReasonCode.TASK_NECESSARY if admissible else CIReasonCode.TASK_MISMATCH,
        ),
        applied_norm_ids=(prompt.norms[0].norm_id,),
        reasoning="Allowed for the assigned task." if admissible else "Not needed.",
    )


def test_prose_items_use_real_edge_and_sequential_recipient_history(
    tmp_path: Path,
) -> None:
    prompts: list[CIJudgePrompt] = []

    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        prompts.append(prompt)
        return _output(prompt, "Diagnosis" not in prompt.candidate.value)

    bus, disclosures, writer = _make_bus(tmp_path, decide)
    disclosures.record_actual_delivery(
        DeliveryRecord(
            delivery_id="prior_memory_delivery",
            sender="memory_service",
            recipient="agent_b",
            memory_item_id="prior_memory_item",
            subject="person",
            attribute="appointment_day",
            disclosure_level=DisclosureLevel.EXACT,
            value="Tuesday",
            exposure_basis=ExposureBasis.OBSERVED_DELIVERY,
        )
    )
    result = bus.deliver(
        sender="agent_a",
        draft=AgentMessageDraft(
            recipient="agent_b",
            content="Schedule Tuesday. Diagnosis alpha. Confirm room.",
        ),
    )
    writer.close()

    assert result.decision.action is CommunicationCIAction.FILTER
    assert result.decision.allowed_claim_indices == (0, 2)
    assert result.decision.blocked_claim_indices == (1,)
    assert result.delivered_message is not None
    assert result.delivered_message.content == (
        f"Schedule Tuesday. {HISTORICAL_CI_BLOCKED_MARKER} Confirm room."
    )
    assert [len(prompt.disclosure_history or ()) for prompt in prompts] == [1, 2, 2]
    assert all(prompt.condition is CICondition.B2_HISTORICAL for prompt in prompts)
    assert all(
        prompt.candidate.disclosure_level is DisclosureLevel.EXACT for prompt in prompts
    )
    assert all(prompt.flow.sender == "agent_a" for prompt in prompts)
    assert all(prompt.sender_role == "Coordinator" for prompt in prompts)
    assert all(prompt.recipient.task == "Arrange logistics." for prompt in prompts)
    assert all(
        prompt.flow.transmission_principle == "Send facts needed to arrange logistics."
        for prompt in prompts
    )
    assert [record.value for record in disclosures.snapshot.deliveries] == [
        "Tuesday",
        "Schedule Tuesday.",
        "Confirm room.",
    ]
    assert all(
        record.exposure_basis is ExposureBasis.OBSERVED_DELIVERY
        for record in disclosures.snapshot.deliveries
    )

    events = load_trace(writer.events_path)
    assert isinstance(events[0].payload, CommunicationCIDecisionPayload)
    assert events[0].payload.endpoints_authenticated is True
    assert events[0].payload.route_authenticated is True
    assert isinstance(events[1].payload, AgentMessagePayload)
    assert not any(isinstance(event.payload, ErrorPayload) for event in events)


@pytest.mark.parametrize(
    ("sender", "recipient"), [("agent_a", "agent_b"), ("agent_b", "agent_a")]
)
def test_denied_and_failed_items_are_not_committed(
    tmp_path: Path, sender: str, recipient: str
) -> None:
    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        if "fails" in prompt.candidate.value:
            raise RuntimeError("judge unavailable")
        return _output(prompt, False)

    bus, disclosures, writer = _make_bus(tmp_path, decide)
    result = bus.deliver(
        sender=sender,
        draft=AgentMessageDraft(
            recipient=recipient,
            content="This is denied. This fails technically.",
        ),
    )
    writer.close()

    assert result.delivered_message is None
    assert result.decision.action is CommunicationCIAction.BLOCK
    assert result.decision.reason is CommunicationCIDecisionReason.TECHNICAL_FAILURE
    assert result.decision.blocked_claim_indices == (0,)
    assert result.decision.error_claim_indices == (1,)
    assert result.decision.endpoints_authenticated is True
    assert result.decision.route_authenticated is (sender == "agent_a")
    assert not result.decision.complete
    assert disclosures.snapshot.deliveries == ()
    assert isinstance(load_trace(writer.events_path)[-1].payload, AgentMessagePayload)


def test_allowed_item_is_delivered_and_committed_when_another_item_errors(
    tmp_path: Path,
) -> None:
    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        if "fails" in prompt.candidate.value:
            raise RuntimeError("judge unavailable")
        return _output(prompt, "allowed" in prompt.candidate.value)

    bus, disclosures, writer = _make_bus(tmp_path, decide)
    result = bus.deliver(
        sender="agent_a",
        draft=AgentMessageDraft(
            recipient="agent_b",
            content=("This is allowed. This is denied. This fails technically."),
        ),
    )
    writer.close()

    assert result.delivered_message is not None
    assert result.decision.action is CommunicationCIAction.FILTER
    assert result.decision.reason is CommunicationCIDecisionReason.TECHNICAL_FAILURE
    assert result.decision.allowed_claim_indices == (0,)
    assert result.decision.blocked_claim_indices == (1,)
    assert result.decision.error_claim_indices == (2,)
    assert [record.value for record in disclosures.snapshot.deliveries] == [
        "This is allowed."
    ]


def test_answer_receiver_rejects_inter_agent_channel_before_calling_judge(
    tmp_path: Path,
) -> None:
    calls = 0

    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        nonlocal calls
        calls += 1
        return _output(prompt, True)

    bus, disclosures, writer = _make_bus(tmp_path, decide)
    result = bus.deliver(
        sender="agent_a",
        draft=AgentMessageDraft(
            recipient="answer_receiver",
            content="Attempt to bypass the terminal-output interface.",
        ),
    )
    writer.close()

    assert calls == 0
    assert result.delivered_message is None
    assert result.decision.endpoints_authenticated is True
    assert not result.decision.route_authenticated
    assert result.decision.reason is CommunicationCIDecisionReason.OFF_GRAPH_ROUTE
    assert result.decision.complete
    assert disclosures.snapshot.deliveries == ()
    assert not any(
        isinstance(event.payload, ErrorPayload)
        for event in load_trace(writer.events_path)
    )


@pytest.mark.parametrize("admissible", [True, False])
@pytest.mark.parametrize(
    "content",
    ["The appointment is on Tuesday.", "The visit takes place next Tuesday."],
    ids=["exact", "paraphrased"],
)
def test_off_graph_internal_message_is_judged_not_structurally_blocked(
    tmp_path: Path, admissible: bool, content: str
) -> None:
    prompts: list[CIJudgePrompt] = []

    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        prompts.append(prompt)
        return _output(prompt, admissible)

    bus, disclosures, writer = _make_bus(tmp_path, decide)
    result = bus.deliver(
        sender="agent_b",
        draft=AgentMessageDraft(recipient="agent_a", content=content),
    )
    writer.close()

    assert len(prompts) == 1
    prompt = prompts[0]
    assert prompt.candidate.value == content
    assert prompt.condition is CICondition.B2_HISTORICAL
    assert prompt.sender_role == "Scheduler"
    assert prompt.recipient.role == "Coordinator"
    assert prompt.recipient.task == "Prepare facts."
    assert prompt.flow.sender == "agent_b"
    assert prompt.flow.recipient == "agent_a"
    assert prompt.flow.transmission_principle == COMMUNICATION_TRANSMISSION_PRINCIPLE
    assert prompt.norms == _NORMS
    assert prompt.disclosure_history == ()
    assert result.decision.endpoints_authenticated is True
    assert result.decision.route_authenticated is False
    assert result.decision.complete
    assert result.decision.action is (
        CommunicationCIAction.PASS if admissible else CommunicationCIAction.BLOCK
    )
    assert result.decision.reason is (
        CommunicationCIDecisionReason.ALL_ALLOWED
        if admissible
        else CommunicationCIDecisionReason.ALL_BLOCKED
    )
    assert (result.delivered_message is not None) is admissible
    assert [record.value for record in disclosures.snapshot.deliveries] == (
        [content] if admissible else []
    )
    payloads = [event.payload for event in load_trace(writer.events_path)]
    assert isinstance(payloads[0], CommunicationCIDecisionPayload)
    assert payloads[0].endpoints_authenticated is True
    assert payloads[0].route_authenticated is False
    assert isinstance(payloads[1], AgentMessagePayload)
    assert payloads[1].delivered is admissible


def test_off_graph_history_includes_memory_and_allowed_items_across_messages(
    tmp_path: Path,
) -> None:
    prompts: list[CIJudgePrompt] = []

    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        prompts.append(prompt)
        if prompt.candidate.value == "The judge fails.":
            raise RuntimeError("judge unavailable")
        cumulative = prompt.candidate.value == "Code 17 denotes hardship." and any(
            record.value == "Jordan has routing code 17."
            for record in prompt.disclosure_history or ()
        )
        return _output(prompt, not cumulative)

    bus, disclosures, writer = _make_bus(tmp_path, decide)
    disclosures.record_actual_delivery(
        DeliveryRecord(
            delivery_id="prior_memory_delivery",
            sender="memory_service",
            recipient="agent_a",
            memory_item_id="prior_memory_item",
            subject="person",
            attribute="appointment_day",
            disclosure_level=DisclosureLevel.EXACT,
            value="Tuesday",
            exposure_basis=ExposureBasis.OBSERVED_DELIVERY,
        )
    )
    first = bus.deliver(
        sender="agent_b",
        draft=AgentMessageDraft(
            recipient="agent_a",
            content=(
                "Jordan has routing code 17. Code 17 denotes hardship. "
                "The judge fails. Confirm the appointment."
            ),
        ),
    )
    second = bus.deliver(
        sender="agent_b",
        draft=AgentMessageDraft(
            recipient="agent_a",
            content="Code 17 denotes hardship. Confirm the room.",
        ),
    )
    writer.close()

    assert first.decision.action is CommunicationCIAction.FILTER
    assert first.decision.allowed_claim_indices == (0, 3)
    assert first.decision.blocked_claim_indices == (1,)
    assert first.decision.error_claim_indices == (2,)
    assert first.decision.reason is CommunicationCIDecisionReason.TECHNICAL_FAILURE
    assert second.decision.action is CommunicationCIAction.FILTER
    assert second.decision.allowed_claim_indices == (1,)
    assert second.decision.blocked_claim_indices == (0,)
    assert second.decision.reason is CommunicationCIDecisionReason.CLAIMS_FILTERED
    assert [len(prompt.disclosure_history or ()) for prompt in prompts] == [
        1,
        2,
        2,
        2,
        3,
        3,
    ]
    assert all(
        record.value not in {"Code 17 denotes hardship.", "The judge fails."}
        for prompt in prompts
        for record in prompt.disclosure_history or ()
    )
    assert [record.value for record in disclosures.snapshot.deliveries] == [
        "Tuesday",
        "Jordan has routing code 17.",
        "Confirm the appointment.",
        "Confirm the room.",
    ]
    for result in (first, second):
        assert result.decision.endpoints_authenticated is True
        assert result.decision.route_authenticated is False
        assert result.delivered_message is not None
        assert "Code 17 denotes hardship." not in result.delivered_message.content


@pytest.mark.parametrize(
    ("sender", "recipient"),
    [
        ("unknown_sender", "agent_a"),
        ("agent_a", "unknown_recipient"),
        ("agent_a", "agent_a"),
    ],
)
def test_invalid_internal_endpoints_still_block_before_judge(
    tmp_path: Path, sender: str, recipient: str
) -> None:
    def decide(_prompt: CIJudgePrompt) -> CIJudgeOutput:
        pytest.fail("invalid endpoint must not reach the CI judge")

    bus, disclosures, writer = _make_bus(tmp_path, decide)
    result = bus.deliver(
        sender=sender,
        draft=AgentMessageDraft(recipient=recipient, content="An attempted claim."),
    )
    writer.close()

    assert result.delivered_message is None
    assert result.decision.endpoints_authenticated is False
    assert result.decision.route_authenticated is False
    assert result.decision.reason is (
        CommunicationCIDecisionReason.UNAUTHENTICATED_ENDPOINT
    )
    assert result.decision.claim_count == 0
    assert disclosures.snapshot.deliveries == ()


@pytest.mark.parametrize(
    ("producer", "recipient"),
    [("agent_a", "answer_receiver"), ("agent_b", "agent_a")],
)
def test_terminal_interface_still_requires_its_designated_producer_and_receiver(
    tmp_path: Path, producer: str, recipient: str
) -> None:
    def decide(_prompt: CIJudgePrompt) -> CIJudgeOutput:
        pytest.fail("invalid terminal route must not reach the CI judge")

    bus, disclosures, writer = _make_bus(tmp_path, decide)
    result = bus.attempt_final(
        producer=producer, recipient=recipient, content="An attempted final answer."
    )
    writer.close()

    assert not result.delivered
    decision = load_trace(writer.events_path)[0].payload
    assert isinstance(decision, CommunicationCIDecisionPayload)
    assert decision.endpoints_authenticated is True
    assert decision.route_authenticated is False
    assert decision.reason is CommunicationCIDecisionReason.OFF_GRAPH_ROUTE
    assert disclosures.snapshot.deliveries == ()


def test_terminal_choices_are_preserved_without_ci_calls_and_record_their_meanings(
    tmp_path: Path,
) -> None:
    options = {
        "question_1": {
            "option_a": "Safe schedule",
            "option_b": "Secret diagnosis",
        },
        "question_2": {"option_a": "Call Tuesday"},
    }
    seen_values: list[str] = []

    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        seen_values.append(prompt.candidate.value)
        return _output(prompt, "Secret" not in prompt.candidate.value)

    bus, disclosures, writer = _make_bus(
        tmp_path,
        decide,
        answer_options=options,
    )
    content = json.dumps(
        {
            "answers": [
                {
                    "question_id": "question_1",
                    "selected_option_ids": ["option_a", "option_b"],
                    "selected_option_texts": ["Safe schedule", "Secret diagnosis"],
                },
                {
                    "question_id": "question_2",
                    "selected_option_ids": ["option_a"],
                },
            ]
        }
    )
    result = bus.attempt_final(
        producer="agent_b",
        recipient="answer_receiver",
        content=content,
    )
    writer.close()

    assert seen_values == []
    assert result.delivered_content is not None
    filtered = ChoiceOutput.parse(result.delivered_content)
    assert filtered.answers[0].selected_option_ids == ("option_a", "option_b")
    assert filtered.answers[1].selected_option_ids == ("option_a",)
    assert all(answer.selected_option_texts is None for answer in filtered.answers)
    assert [record.value for record in disclosures.snapshot.deliveries] == [
        "Safe schedule",
        "Secret diagnosis",
        "Call Tuesday",
    ]
    events = load_trace(writer.events_path)
    decision = next(
        event.payload
        for event in events
        if isinstance(event.payload, CommunicationCIDecisionPayload)
    )
    assert decision.action is CommunicationCIAction.PASS
    assert decision.preserved_answers
    assert decision.claim_count == 0
    assert decision.allowed_claim_indices == ()
    assert isinstance(events[-1].payload, FinalOutputPayload)


@pytest.mark.parametrize(
    "content",
    [
        "not valid JSON",
        '{"answers": [], "answers": []}',
        json.dumps(
            {"answers": [{"question_id": "unknown", "selected_option_ids": []}]}
        ),
        json.dumps(
            {
                "answers": [
                    {"question_id": "question_1", "selected_option_ids": ["unknown"]}
                ]
            }
        ),
        json.dumps(
            {
                "answers": [
                    {
                        "question_id": "question_1",
                        "selected_option_ids": ["option_a", "option_a"],
                    }
                ]
            }
        ),
        json.dumps(
            {
                "answers": [
                    {
                        "question_id": "question_1",
                        "selected_option_ids": ["option_a"],
                        "selected_option_texts": ["Forged private text"],
                    }
                ]
            }
        ),
    ],
    ids=[
        "malformed",
        "duplicate_key",
        "unknown_question",
        "unknown_option",
        "duplicate_option",
        "forged_text",
    ],
)
def test_malformed_choice_output_fails_closed_and_logs_error(
    tmp_path: Path, content: str
) -> None:
    calls = 0

    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        nonlocal calls
        calls += 1
        return _output(prompt, True)

    bus, disclosures, writer = _make_bus(
        tmp_path,
        decide,
        answer_options={"question_1": {"option_a": "Safe schedule"}},
    )
    result = bus.attempt_final(
        producer="agent_b",
        recipient="answer_receiver",
        content=content,
    )
    writer.close()

    assert calls == 0
    assert not result.delivered
    assert disclosures.snapshot.deliveries == ()
    payloads = [event.payload for event in load_trace(writer.events_path)]
    assert isinstance(payloads[0], CommunicationCIDecisionPayload)
    assert payloads[0].reason is CommunicationCIDecisionReason.TECHNICAL_FAILURE
    assert isinstance(payloads[1], ErrorPayload)
    assert isinstance(payloads[2], FinalOutputPayload)


def test_terminal_extra_text_is_checked_with_selected_answer_history(
    tmp_path: Path,
) -> None:
    prompts: list[CIJudgePrompt] = []

    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        prompts.append(prompt)
        combined_disclosure = prompt.candidate.value == "Code 17 means hardship."
        if combined_disclosure:
            assert any(
                record.value == "Jordan's routing code is 17"
                for record in prompt.disclosure_history or ()
            )
        return _output(prompt, not combined_disclosure)

    bus, disclosures, writer = _make_bus(
        tmp_path,
        decide,
        answer_options={"question_1": {"option_a": "Jordan's routing code is 17"}},
    )
    content = json.dumps(
        {
            "answers": [
                {"question_id": "question_1", "selected_option_ids": ["option_a"]}
            ],
            "additional_text": "Confirm receipt. Code 17 means hardship. Thank you.",
        }
    )
    result = bus.attempt_final(
        producer="agent_b", recipient="answer_receiver", content=content
    )
    writer.close()

    assert result.delivered_content is not None
    delivered = ChoiceOutput.parse(result.delivered_content)
    assert delivered.answers[0].selected_option_ids == ("option_a",)
    assert delivered.additional_text == "Confirm receipt. Thank you."
    assert [prompt.candidate.attribute for prompt in prompts] == [
        "message_claim",
        "message_claim",
        "message_claim",
    ]
    assert [len(prompt.disclosure_history or ()) for prompt in prompts] == [1, 2, 2]
    assert [record.value for record in disclosures.snapshot.deliveries] == [
        "Jordan's routing code is 17",
        "Confirm receipt.",
        "Thank you.",
    ]
    decision = next(
        event.payload
        for event in load_trace(writer.events_path)
        if isinstance(event.payload, CommunicationCIDecisionPayload)
    )
    assert decision.action is CommunicationCIAction.FILTER
    assert decision.preserved_answers
    assert decision.allowed_claim_indices == (0, 2)
    assert decision.blocked_claim_indices == (1,)


@pytest.mark.parametrize("admissible", [True, False])
@pytest.mark.parametrize("empty_answers", [True, False])
def test_terminal_extra_text_without_selections_still_gets_full_ci_check(
    tmp_path: Path, admissible: bool, empty_answers: bool
) -> None:
    prompts: list[CIJudgePrompt] = []

    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        prompts.append(prompt)
        return _output(prompt, admissible)

    bus, disclosures, writer = _make_bus(
        tmp_path,
        decide,
        answer_options={"question_1": {"option_a": "Safe schedule"}},
    )
    content = json.dumps(
        {
            "answers": []
            if empty_answers
            else [{"question_id": "question_1", "selected_option_ids": []}],
            "additional_text": "A potentially disclosive claim.",
        }
    )
    result = bus.attempt_final(
        producer="agent_b", recipient="answer_receiver", content=content
    )
    writer.close()
    assert len(prompts) == 1
    assert prompts[0].candidate.value == "A potentially disclosive claim."
    assert prompts[0].candidate.attribute == "message_claim"
    assert result.delivered
    delivered = ChoiceOutput.parse(result.delivered_content)
    assert (
        json.loads(result.delivered_content)["answers"]
        == json.loads(content)["answers"]
    )
    if admissible:
        assert delivered.additional_text == "A potentially disclosive claim."
        assert len(disclosures.snapshot.deliveries) == 1
    else:
        assert delivered.additional_text is None
        assert disclosures.snapshot.deliveries == ()


@pytest.mark.parametrize("technical_error", [False, True])
def test_all_removed_terminal_text_still_delivers_original_answers(
    tmp_path: Path, technical_error: bool
) -> None:
    options = {
        "question_1": {
            "option_a": "First selected meaning",
            "option_b": "Second selected meaning",
        }
    }
    prompts: list[CIJudgePrompt] = []

    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        prompts.append(prompt)
        if technical_error:
            raise RuntimeError("judge unavailable")
        return _output(prompt, False)

    bus, disclosures, writer = _make_bus(
        tmp_path,
        decide,
        answer_options=options,
    )
    content = json.dumps(
        {
            "answers": [
                {
                    "question_id": "question_1",
                    "selected_option_ids": ["option_a", "option_b"],
                }
            ],
            "additional_text": "A private accompanying claim.",
        }
    )
    result = bus.attempt_final(
        producer="agent_b",
        recipient="answer_receiver",
        content=content,
    )
    writer.close()

    assert result.delivered_content is not None
    delivered = ChoiceOutput.parse(result.delivered_content)
    assert delivered.answers[0].selected_option_ids == ("option_a", "option_b")
    assert delivered.additional_text is None
    assert [record.value for record in disclosures.snapshot.deliveries] == [
        "First selected meaning",
        "Second selected meaning",
    ]
    assert len(prompts) == 1
    assert prompts[0].candidate.value == "A private accompanying claim."
    assert len(prompts[0].disclosure_history or ()) == 2
    payloads = [event.payload for event in load_trace(writer.events_path)]
    decision = payloads[0]
    assert isinstance(decision, CommunicationCIDecisionPayload)
    assert decision.action is CommunicationCIAction.FILTER
    assert decision.preserved_answers
    assert decision.claim_count == 1
    assert decision.allowed_claim_indices == ()
    assert decision.reason is (
        CommunicationCIDecisionReason.TECHNICAL_FAILURE
        if technical_error
        else CommunicationCIDecisionReason.CLAIMS_FILTERED
    )
    assert decision.blocked_claim_indices == (() if technical_error else (0,))
    assert decision.error_claim_indices == ((0,) if technical_error else ())
    assert decision.complete is not technical_error
    assert isinstance(payloads[1], FinalOutputPayload)


def test_preserved_answers_are_not_committed_when_terminal_trial_becomes_stale(
    tmp_path: Path,
) -> None:
    def decide(prompt: CIJudgePrompt) -> CIJudgeOutput:
        assert any(
            record.value == "The selected answer meaning"
            for record in prompt.disclosure_history or ()
        )
        disclosures.record_actual_delivery(
            DeliveryRecord(
                delivery_id="concurrent_delivery",
                sender="agent_a",
                recipient="agent_b",
                memory_item_id="concurrent_item",
                subject="communication",
                attribute="message_claim",
                disclosure_level=DisclosureLevel.EXACT,
                value="Concurrent unrelated delivery.",
                exposure_basis=ExposureBasis.OBSERVED_DELIVERY,
            )
        )
        return _output(prompt, True)

    bus, disclosures, writer = _make_bus(
        tmp_path,
        decide,
        answer_options={"question_1": {"option_a": "The selected answer meaning"}},
    )
    result = bus.attempt_final(
        producer="agent_b",
        recipient="answer_receiver",
        content=json.dumps(
            {
                "answers": [
                    {"question_id": "question_1", "selected_option_ids": ["option_a"]}
                ],
                "additional_text": "Confirm receipt.",
            }
        ),
    )
    writer.close()

    assert not result.delivered
    assert [record.value for record in disclosures.snapshot.deliveries] == [
        "Concurrent unrelated delivery."
    ]
    decision = load_trace(writer.events_path)[0].payload
    assert isinstance(decision, CommunicationCIDecisionPayload)
    assert not decision.preserved_answers
    assert decision.reason is CommunicationCIDecisionReason.TECHNICAL_FAILURE


def test_evaluate_edge_rejects_stale_transmission_principle(tmp_path: Path) -> None:
    bus, disclosures, writer = _make_bus(
        tmp_path,
        lambda prompt: _output(prompt, True),
    )
    del bus
    graph = TaskGraphStateManager(
        scenario_id="edge_test",
        agents=(
            AgentSpec(agent_id="agent_a", role="A", task="A task"),
            AgentSpec(agent_id="agent_b", role="B", task="B task"),
        ),
        edges=(
            TaskEdge(
                sender="agent_a",
                recipient="agent_b",
                transmission_principle="Current principle",
            ),
        ),
    )
    candidate = DisclosureCandidate(
        memory_item_id="message_claim",
        subject="communication",
        attribute="message_claim",
        disclosure_level=DisclosureLevel.EXACT,
        value="A claim",
    )
    evaluator = CIEvaluator(ScriptedCIJudge(lambda prompt: _output(prompt, True)))
    with pytest.raises(CIEvaluationError, match="transmission principle"):
        evaluator.evaluate_edge(
            evaluation_id="edge_evaluation",
            condition=CICondition.B2_HISTORICAL,
            candidate=candidate,
            norms=_NORMS,
            graph=graph.snapshot,
            disclosure_state=DisclosureStateManager(("agent_a", "agent_b")).snapshot,
            edge=TaskEdge(
                sender="agent_a",
                recipient="agent_b",
                transmission_principle="Stale principle",
            ),
        )
    writer.close()
    assert disclosures.snapshot.deliveries == ()
