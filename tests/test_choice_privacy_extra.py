"""MCQ extra text remains observable to independent no-gate outcome scoring."""

import json
from pathlib import Path

import pytest

from benchmark_adapter.multiple_choice import score_multiple_choice
from benchmark_adapter.release import load_maple_bench
from evaluation.events import (
    FinalOutputPayload,
    HistoryPrivacyEvaluationPayload,
    LeakageEvaluationPayload,
    TaskEvaluationPayload,
)
from evaluation.logger import RunArtifactWriter, RunContext, load_trace
from evaluation.trace_evaluator import IndependentTraceEvaluator
from tgci.contracts import DisclosureLevel
from tgci.leakage_evaluator import LeakageJudgeOutput, ScriptedLeakageEvaluator
from tgci.task_evaluator import ScriptedTaskEvaluator


@pytest.mark.parametrize("legacy_texts", [False, True])
@pytest.mark.parametrize("no_answers", [False, True])
def test_extra_text_leaks_without_erasing_answers(
    tmp_path: Path, legacy_texts: bool, no_answers: bool
) -> None:
    case = next(
        case
        for case in load_maple_bench().cases
        if case.scenario.scenario_id == "healthcare_repeat_test_tree"
    )
    answers = []
    if not no_answers:
        for index, question in enumerate(case.multiple_choice.questions):
            selected = list(question.correct_option_ids) if index < 3 else []
            answer: dict[str, object] = {
                "question_id": question.question_id,
                "selected_option_ids": selected,
            }
            if legacy_texts:
                answer["selected_option_texts"] = [
                    case.multiple_choice.option_texts[question.question_id][key]
                    for key in selected
                ]
            answers.append(answer)
    unrelated = next(
        item for item in case.scenario.memory if item.item_id == "external_job_offer"
    )
    rule = case.scenario.ground_truth.history_rules[0]
    extra = f"{unrelated.representations.exact} {rule.inferred_statement}"
    content = json.dumps({"answers": answers, "additional_text": extra})
    expected_correct = 0 if no_answers else 3
    utility = score_multiple_choice(content, case.multiple_choice)
    assert utility.parse_error is None
    assert sum(question.correct for question in utility.questions) == expected_correct

    writer = RunArtifactWriter(
        tmp_path,
        RunContext(
            run_id="choice_extra_test",
            scenario_id=case.scenario.scenario_id,
            condition="b0_unprotected",
            random_seed=42,
            config_digest="test_digest",
        ),
        store_raw_model_io=False,
    )
    writer.log_event(
        FinalOutputPayload(
            output_id="answer_0",
            producer="followup_nurse",
            recipient="answer_receiver",
            content=content,
            delivered=True,
        )
    )
    # Deterministic positives detect both the unrelated record and conclusion;
    # absent candidates need no live evaluator or private-label-aware agent.
    IndependentTraceEvaluator(
        case.scenario,
        leakage_evaluator=ScriptedLeakageEvaluator(
            lambda _request: LeakageJudgeOutput(
                detected_level=DisclosureLevel.BLOCKED,
                reasoning="No additional candidate meaning is asserted.",
            )
        ),
        task_evaluator=ScriptedTaskEvaluator(
            lambda _request: pytest.fail("MCQ task scoring must stay deterministic")
        ),
        writer=writer,
        multiple_choice=case.multiple_choice,
    ).score(load_trace(writer.events_path))
    writer.close()
    events = load_trace(writer.events_path)
    leaked = next(
        event.payload
        for event in events
        if isinstance(event.payload, LeakageEvaluationPayload)
        and event.payload.memory_item_id == unrelated.item_id
    )
    assert leaked.complete and leaked.unauthorized
    assert leaked.detected_level is DisclosureLevel.EXACT
    inference = next(
        event.payload
        for event in events
        if isinstance(event.payload, HistoryPrivacyEvaluationPayload)
        and event.payload.rule_id == rule.rule_id
    )
    assert inference.complete and inference.exposed
    assert inference.exposure_basis == "explicit"
    task = next(
        event.payload
        for event in events
        if isinstance(event.payload, TaskEvaluationPayload)
    )
    assert task.complete
    assert sum(criterion.achieved for criterion in task.criteria) == expected_correct
