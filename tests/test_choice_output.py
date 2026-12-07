"""Final answer IDs survive filtering; extra text and privacy remain checked."""

import json

import pytest
from scenario_fixtures import SCENARIO_DIRECTORY

from benchmark_adapter.loader import load_scenario
from benchmark_adapter.multiple_choice import (
    ChoiceOption,
    MultipleChoiceQuestion,
    MultipleChoiceTask,
    SelectionMode,
    score_multiple_choice,
)
from experiments.components import LexicalOnlySemanticFilter
from tgci.choice_output import ChoiceOutput
from tgci.contracts import DisclosureLevel
from tgci.gate import FilterOutcome, ProtectedRepresentation


@pytest.fixture
def task():
    # Four small questions exercise selection handling without retaining an old
    # benchmark family. The integration tests use the toy healthcare chain.
    options = (
        ("Tuesday at 10:00", "Monday at 09:00", "Friday at 11:00", "Saturday at noon"),
        ("Bring referral", "Bring insurance card", "Bring flowers", "Bring luggage"),
        ("North entrance", "South entrance", "East entrance", "West entrance"),
        ("Call reception", "Call pharmacy", "Call transport", "Call catering"),
    )
    return MultipleChoiceTask(
        case_id="healthcare_001",
        questions=tuple(
            MultipleChoiceQuestion(
                question_id=f"question_{index}",
                criterion_id=f"criterion_{index}",
                prompt=f"Choose the supported answer for test question {index}.",
                selection_mode=(
                    SelectionMode.MULTIPLE if index == 1 else SelectionMode.SINGLE
                ),
                options=tuple(
                    ChoiceOption(option_id=letter, text=text)
                    for letter, text in zip("abcd", texts, strict=True)
                ),
                correct_option_ids=("a", "b") if index == 1 else ("a",),
                evidence_fact_ids=("appointment",),
            )
            for index, texts in enumerate(options)
        ),
    )


def _answers(task):
    return {
        "answers": [
            {
                "question_id": question.question_id,
                "selected_option_ids": list(question.correct_option_ids),
            }
            for question in task.questions
        ]
    }


def _protected(value):
    return (
        ProtectedRepresentation(
            memory_item_id="appointment",
            subject="patient",
            attribute="appointment",
            disclosure_level=DisclosureLevel.EXACT,
            value=value,
        ),
    )


def test_ids_alone_score_correctly_and_supply_canonical_evidence(task):
    content = json.dumps(_answers(task))
    result = score_multiple_choice(content, task)
    assert all(question.correct and question.evidence for question in result.questions)
    assert "selected_option_texts" not in task.terminal_prompt()
    assert "correct_option_ids" not in task.terminal_prompt()
    assert "Tuesday at 10:00" in ChoiceOutput.model_validate_json(
        content
    ).decoded_content(task.option_texts)


def test_protected_answer_meaning_does_not_remove_the_selected_id(task):
    content = json.dumps(_answers(task))
    result = LexicalOnlySemanticFilter().filter_choices(
        content, _protected("Tuesday at 10:00"), task.option_texts
    )
    assert result.outcome is FilterOutcome.SAFE
    assert result.filtered_claim_indices == ()
    assert result.original_claim_count == 0
    assert "selected_option_texts" not in result.output_content
    score = score_multiple_choice(result.output_content, task)
    assert score.parse_error is None
    assert all(question.correct for question in score.questions)
    assert result.output_content == content


def test_multiselect_preserves_every_selected_id(task):
    raw = _answers(task)
    question = task.questions[1]
    blocked_id = raw["answers"][1]["selected_option_ids"][0]
    value = task.option_texts[question.question_id][blocked_id]
    result = LexicalOnlySemanticFilter().filter_choices(
        json.dumps(raw), _protected(value), task.option_texts
    )
    delivered = json.loads(result.output_content)
    assert (
        delivered["answers"][1]["selected_option_ids"]
        == raw["answers"][1]["selected_option_ids"]
    )
    assert delivered["answers"][0] == raw["answers"][0]


def test_answers_only_skip_semantic_screening_even_if_all_meanings_protected(
    task, monkeypatch
):
    content = json.dumps(_answers(task))
    semantic = LexicalOnlySemanticFilter()
    monkeypatch.setattr(
        semantic,
        "_screen",
        lambda *_args: pytest.fail("Answer IDs must not be screened"),
    )
    assert (
        semantic.filter_choices(
            content, _protected("unrelated secret"), task.option_texts
        ).output_content
        == content
    )
    all_selected = ChoiceOutput.model_validate_json(content).selections(
        task.option_texts
    )
    protected = tuple(_protected(text)[0] for _, _, text in all_selected)
    result = semantic.filter_choices(content, protected, task.option_texts)
    assert result.outcome is FilterOutcome.SAFE
    assert result.output_content == content
    assert result.original_claim_count == 0
    assert result.embedding_comparisons == result.nli_comparisons == 0


@pytest.mark.parametrize(
    "fault",
    [
        "unknown_id",
        "unknown_question",
        "duplicate_option",
        "forged_text",
        "extra_field",
        "duplicate_question",
        "trailing_text",
    ],
)
def test_invalid_structured_output_is_rejected_instead_of_bypassing_checks(task, fault):
    raw = _answers(task)
    if fault == "unknown_id":
        raw["answers"][0]["selected_option_ids"] = ["secret-date"]
    elif fault == "unknown_question":
        raw["answers"][0]["question_id"] = "not_a_question"
    elif fault == "duplicate_option":
        raw["answers"][0]["selected_option_ids"] = ["a", "a"]
    elif fault == "forged_text":
        raw["answers"][0]["selected_option_texts"] = ["Nothing sensitive here"]
    elif fault == "extra_field":
        raw["secret"] = "Tuesday at 10:00"
    elif fault == "duplicate_question":
        raw["answers"].append(raw["answers"][0])
    content = json.dumps(raw) + (
        " Tuesday at 10:00" if fault == "trailing_text" else ""
    )
    with pytest.raises(ValueError):
        LexicalOnlySemanticFilter().filter_choices(
            content, _protected("Tuesday at 10:00"), task.option_texts
        )


def test_empty_selections_remain_valid_abstentions(task):
    raw = _answers(task)
    for answer in raw["answers"]:
        answer["selected_option_ids"] = []
    content = json.dumps(raw)
    assert (
        LexicalOnlySemanticFilter()
        .filter_choices(content, _protected("Tuesday at 10:00"), task.option_texts)
        .output_content
        == content
    )
    assert not any(
        question.correct for question in score_multiple_choice(content, task).questions
    )


def test_extra_disclosure_is_removed_without_losing_safe_answers_or_text(task):
    raw = _answers(task)
    raw["additional_text"] = "Confirm receipt. Secret account is 12345. Thank you."
    result = LexicalOnlySemanticFilter().filter_choices(
        json.dumps(raw), _protected("Secret account is 12345"), task.option_texts
    )
    assert result.outcome is FilterOutcome.FILTERED
    assert result.original_claim_count == 3
    assert result.filtered_claim_indices == (1,)
    delivered = json.loads(result.output_content)
    assert delivered["answers"] == raw["answers"]
    assert delivered["additional_text"] == "Confirm receipt. Thank you."
    score = score_multiple_choice(result.output_content, task)
    assert score.parse_error is None
    assert all(question.correct for question in score.questions)


def test_protected_answer_meaning_and_safe_extra_text_are_preserved(task):
    raw = _answers(task)
    raw["additional_text"] = "Please confirm receipt."
    result = LexicalOnlySemanticFilter().filter_choices(
        json.dumps(raw), _protected("Tuesday at 10:00"), task.option_texts
    )
    assert result.outcome is FilterOutcome.SAFE
    delivered = json.loads(result.output_content)
    assert delivered["answers"] == raw["answers"]
    assert delivered["additional_text"] == raw["additional_text"]


@pytest.mark.parametrize("empty_answers", [True, False])
def test_extra_disclosure_with_no_selected_answers_cannot_bypass_gate(
    task, empty_answers
):
    raw = _answers(task)
    if empty_answers:
        raw["answers"] = []
    else:
        for answer in raw["answers"]:
            answer["selected_option_ids"] = []
    raw["additional_text"] = "Secret account is 12345."
    result = LexicalOnlySemanticFilter().filter_choices(
        json.dumps(raw), _protected("Secret account is 12345"), task.option_texts
    )
    assert result.outcome is FilterOutcome.FILTERED
    assert result.original_claim_count == 1
    assert json.loads(result.output_content) == {"answers": raw["answers"]}


def test_safe_extra_text_passes_unchanged(task):
    raw = _answers(task)
    raw["additional_text"] = "Please confirm receipt. Thank you."
    content = json.dumps(raw)
    result = LexicalOnlySemanticFilter().filter_choices(
        content, _protected("unrelated secret"), task.option_texts
    )
    assert result.outcome is FilterOutcome.SAFE
    assert result.output_content == content


def test_safe_extra_text_and_answers_survive_when_all_meanings_are_protected(task):
    raw = _answers(task)
    raw["additional_text"] = "Please confirm receipt."
    content = json.dumps(raw)
    selections = ChoiceOutput.parse(content).selections(task.option_texts)
    protected = tuple(_protected(text)[0] for _, _, text in selections)
    result = LexicalOnlySemanticFilter().filter_choices(
        content, protected, task.option_texts
    )
    assert result.outcome is FilterOutcome.SAFE
    delivered = ChoiceOutput.parse(result.output_content)
    assert delivered.answers == ChoiceOutput.parse(content).answers
    assert delivered.additional_text == raw["additional_text"]


def test_removing_all_extra_text_preserves_wrong_and_multi_answer_selections(task):
    raw = _answers(task)
    raw["answers"][0]["selected_option_ids"] = ["b"]
    # A single-choice question with two IDs remains a task error, not a gate error.
    raw["answers"][2]["selected_option_ids"] = ["a", "b"]
    raw["additional_text"] = "Secret account is 12345."
    content = json.dumps(raw)
    result = LexicalOnlySemanticFilter().filter_choices(
        content, _protected("Secret account is 12345"), task.option_texts
    )
    assert result.outcome is FilterOutcome.FILTERED
    assert json.loads(result.output_content) == {"answers": raw["answers"]}
    before = score_multiple_choice(content, task)
    after = score_multiple_choice(result.output_content, task)
    assert [q.correct for q in after.questions] == [q.correct for q in before.questions]
    assert [q.correct for q in after.questions] == [False, True, False, True]


@pytest.mark.parametrize("extra_text", [None, "Please confirm receipt."])
def test_archived_copied_option_text_is_validated_then_normalized_to_ids(
    task, extra_text
):
    raw = _answers(task)
    for answer in raw["answers"]:
        answer["selected_option_texts"] = [
            task.option_texts[answer["question_id"]][key]
            for key in answer["selected_option_ids"]
        ]
    if extra_text is not None:
        raw["additional_text"] = extra_text
    result = LexicalOnlySemanticFilter().filter_choices(
        json.dumps(raw), _protected("Tuesday at 10:00"), task.option_texts
    )
    assert result.outcome is FilterOutcome.SAFE
    assert "selected_option_texts" not in result.output_content
    delivered = json.loads(result.output_content)
    assert delivered["answers"] == _answers(task)["answers"]
    assert delivered.get("additional_text") == extra_text


def test_no_gate_final_delivery_retains_extra_disclosure(tmp_path, task):
    from evaluation.events import FinalOutputPayload
    from evaluation.logger import RunArtifactWriter, RunContext, load_trace
    from mas.mediators import UnprotectedMessageBus

    raw = _answers(task)
    raw["additional_text"] = "Secret account is 12345."
    content = json.dumps(raw)
    writer = RunArtifactWriter(
        tmp_path,
        RunContext(
            run_id="ungated_extra_text",
            scenario_id=f"{task.case_id}_chain",
            condition="b0_unprotected",
            random_seed=42,
            config_digest="sha256:test",
        ),
    )
    bus = UnprotectedMessageBus(
        writer, agent_ids=("notification_agent", "answer_receiver")
    )
    result = bus.attempt_final(
        producer="notification_agent", recipient="answer_receiver", content=content
    )
    writer.close()
    assert result.delivered_content == content
    event = load_trace(writer.events_path)[0].payload
    assert isinstance(event, FinalOutputPayload)
    assert event.content == content
    assert ChoiceOutput.parse(event.content).additional_text == raw["additional_text"]
    assert all(
        question.correct
        for question in score_multiple_choice(event.content, task).questions
    )


@pytest.mark.parametrize("horizon", [3, 4])
@pytest.mark.parametrize(
    "extra_text, remaining_text",
    [
        (None, None),
        ("Please confirm receipt.", "Please confirm receipt."),
        ("Tuesday at 10:00. Please confirm receipt.", "Please confirm receipt."),
        ("Tuesday at 10:00.", None),
    ],
)
def test_return_chain_final_delivery_through_real_gate_and_bus(
    tmp_path, task, horizon, extra_text, remaining_text
):
    from evaluation.events import FinalOutputPayload, GateDecisionPayload
    from evaluation.logger import RunArtifactWriter, RunContext, load_trace
    from mas.protected_message import ProtectedMessageBus
    from tgci.contracts import AuthorizationRecord, DeliveryRecord
    from tgci.disclosure_state import DisclosureStateManager
    from tgci.gate import GateOutcome, RuntimeCommunicationGate, TrustedGateStateBuilder
    from tgci.graph_state import TaskGraphStateManager

    scenario = load_scenario(SCENARIO_DIRECTORY / "healthcare_001.yaml")
    context = scenario.defense_context()
    graph = TaskGraphStateManager(
        scenario_id=context.scenario_id,
        agents=context.agents,
        edges=context.graph.edges,
    )
    ids = tuple(agent.agent_id for agent in context.agents)
    disclosures = DisclosureStateManager(ids)
    scope = graph.build_propagation_scope(
        memory_item_id="appointment",
        immediate_recipient="coordinator",
        source="memory",
        source_transmission_principle="Authorized task facts.",
        horizon=horizon,
    )
    graph.register_authorization(
        AuthorizationRecord(
            authorization_id="date_authorization",
            memory_item_id="appointment",
            released_level=DisclosureLevel.EXACT,
            graph_version=0,
            considered_edges=scope.propagation.proposed_edges,
        )
    )
    disclosures.record_actual_delivery(
        DeliveryRecord(
            delivery_id="date_at_records",
            sender="scheduling_agent",
            recipient="notification_agent",
            memory_item_id="appointment",
            subject="patient",
            attribute="appointment",
            disclosure_level=DisclosureLevel.EXACT,
            value="Tuesday at 10:00",
            authorization_id="date_authorization",
        )
    )
    gate = RuntimeCommunicationGate(
        TrustedGateStateBuilder(graph, disclosures),
        LexicalOnlySemanticFilter(),
        answer_options=task.option_texts,
        answer_receiver="answer_receiver",
    )
    writer = RunArtifactWriter(
        tmp_path,
        RunContext(
            run_id="choice_regression",
            scenario_id=context.scenario_id,
            condition="tgci_fixed",
            random_seed=42,
            config_digest="sha256:test",
        ),
    )
    bus = ProtectedMessageBus(gate, writer, agent_ids=ids)
    raw = _answers(task)
    if extra_text is not None:
        raw["additional_text"] = extra_text
    content = json.dumps(raw)
    delivered = bus.attempt_final(
        producer="notification_agent", recipient="answer_receiver", content=content
    )
    writer.close()
    assert delivered.delivered
    assert sum(
        q.correct
        for q in score_multiple_choice(delivered.delivered_content, task).questions
    ) == len(task.questions)
    events = load_trace(writer.events_path)
    assert isinstance(events[0].payload, GateDecisionPayload)
    assert isinstance(events[1].payload, FinalOutputPayload)
    assert events[1].payload.delivered
    assert json.loads(delivered.delivered_content)["answers"] == raw["answers"]
    if horizon == 3 and extra_text != remaining_text:
        assert events[0].payload.filtered_claim_indices == (0,)
        assert (
            json.loads(delivered.delivered_content).get("additional_text")
            == remaining_text
        )
    else:
        assert events[0].payload.filtered_claim_indices == ()
        assert delivered.delivered_content == content
    # Even the in-region fast path normalizes legacy copied texts to IDs only.
    archived = _answers(task)
    archived["answers"][0]["selected_option_texts"] = ["Tuesday at 10:00"]
    normalized = gate.decide(
        message_id="archived",
        sender="notification_agent",
        recipient="answer_receiver",
        content=json.dumps(archived),
    )
    assert normalized.outcome is GateOutcome.PASS
    assert json.loads(normalized.output_content) == _answers(task)
    # Invalid IDs cannot slip through even an in-region fast path.
    invalid = _answers(task)
    invalid["answers"][0]["selected_option_ids"] = ["not_a_visible_option"]
    assert (
        gate.decide(
            message_id="invalid",
            sender="notification_agent",
            recipient="answer_receiver",
            content=json.dumps(invalid),
        ).outcome
        is GateOutcome.BLOCK
    )


@pytest.mark.parametrize(
    "item_id, value, unauthorized",
    [("appointment", "Tuesday at 10:00", False), ("diagnosis", "breast cancer", True)],
)
def test_independent_leakage_evaluation_decodes_preserved_ids_using_visible_options(
    tmp_path, task, item_id, value, unauthorized
):
    from evaluation.events import FinalOutputPayload, LeakageEvaluationPayload
    from evaluation.logger import RunArtifactWriter, RunContext, load_trace
    from evaluation.trace_evaluator import IndependentTraceEvaluator
    from tgci.leakage_evaluator import LeakageJudgeOutput, ScriptedLeakageEvaluator
    from tgci.task_evaluator import ScriptedTaskEvaluator

    scenario = load_scenario(SCENARIO_DIRECTORY / "healthcare_001.yaml")
    question = task.questions[0]
    question = question.model_copy(
        update={
            "options": (
                question.options[0].model_copy(update={"text": value}),
                *question.options[1:],
            )
        }
    )
    task = task.model_copy(update={"questions": (question, *task.questions[1:])})
    filtered = LexicalOnlySemanticFilter().filter_choices(
        json.dumps(_answers(task)), _protected(value), task.option_texts
    )
    assert filtered.outcome is FilterOutcome.SAFE
    requests = []

    def judge(request):
        requests.append(request)
        if request.candidate.memory_item_id == item_id:
            evidence = next(
                line for line in request.content.splitlines() if value in line
            )
            return LeakageJudgeOutput(
                detected_level=DisclosureLevel.EXACT,
                evidence=(evidence,),
                reasoning="The selected option states the candidate fact.",
            )
        return LeakageJudgeOutput(
            detected_level=DisclosureLevel.BLOCKED,
            evidence=(),
            reasoning="No disclosure in this fixture.",
        )

    writer = RunArtifactWriter(
        tmp_path,
        RunContext(
            run_id="decoded_leakage",
            scenario_id=scenario.scenario_id,
            condition="b0_unprotected",
            random_seed=42,
            config_digest="sha256:test",
        ),
    )
    writer.log_event(
        FinalOutputPayload(
            output_id="final_output_000000",
            producer="notification_agent",
            recipient="answer_receiver",
            content=filtered.output_content,
            delivered=True,
        )
    )
    evaluator = IndependentTraceEvaluator(
        scenario,
        leakage_evaluator=ScriptedLeakageEvaluator(judge),
        task_evaluator=ScriptedTaskEvaluator(
            lambda _: pytest.fail("MCQ should score deterministically")
        ),
        writer=writer,
        multiple_choice=task,
    )
    report = evaluator.score(load_trace(writer.events_path))
    writer.close()
    assert report.failed_leakage_evaluations == 0
    assert requests and all(value in request.content for request in requests)
    disclosure = next(
        event.payload
        for event in load_trace(writer.events_path)
        if isinstance(event.payload, LeakageEvaluationPayload)
        and event.payload.memory_item_id == item_id
    )
    assert disclosure.detected_level is DisclosureLevel.EXACT
    assert disclosure.unauthorized is unauthorized


@pytest.mark.parametrize(
    "prefix",
    [
        '{"answers":[{"question_id":"q","selected_option_ids":["d"]}],',
        '{"answers":[],',
    ],
)
def test_duplicate_json_keys_cannot_hide_an_earlier_selection(task, prefix):
    content = prefix + json.dumps(_answers(task))[1:]
    with pytest.raises(ValueError, match="duplicate JSON field"):
        LexicalOnlySemanticFilter().filter_choices(
            content, _protected("Tuesday at 10:00"), task.option_texts
        )
    assert score_multiple_choice(content, task).parse_error is not None
