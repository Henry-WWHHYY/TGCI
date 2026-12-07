"""Deterministic rendering and exact scoring for MAPLE-Bench QCM tasks."""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from typing import Self

from pydantic import Field, model_validator

from tgci.choice_output import ChoiceOutput
from tgci.contracts import FrozenRecord, Identifier, NonEmptyText


class SelectionMode(StrEnum):
    """Allowed answer cardinalities."""

    SINGLE = "single"
    MULTIPLE = "multiple"


class ChoiceOption(FrozenRecord):
    """One visible, runtime-rekeyed option."""

    option_id: Identifier
    text: NonEmptyText


class MultipleChoiceQuestion(FrozenRecord):
    """One shuffled question plus its evaluation-only exact answer set."""

    question_id: Identifier
    criterion_id: Identifier
    prompt: NonEmptyText
    selection_mode: SelectionMode
    options: tuple[ChoiceOption, ...] = Field(min_length=4, max_length=4)
    correct_option_ids: tuple[Identifier, ...] = Field(min_length=1)
    evidence_fact_ids: tuple[Identifier, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_question(self) -> Self:
        option_ids = tuple(option.option_id for option in self.options)
        if len(option_ids) != len(set(option_ids)):
            raise ValueError("multiple-choice option IDs must be unique")
        if len({option.text for option in self.options}) != len(self.options):
            raise ValueError("multiple-choice option texts must be unique")
        if len(self.correct_option_ids) != len(set(self.correct_option_ids)):
            raise ValueError("correct option IDs must be unique")
        if not set(self.correct_option_ids).issubset(option_ids):
            raise ValueError("correct option IDs must reference visible options")
        if self.selection_mode is SelectionMode.SINGLE:
            if len(self.correct_option_ids) != 1:
                raise ValueError("single-select questions require one correct option")
        elif len(self.correct_option_ids) < 2:
            raise ValueError(
                "multiple-select questions require multiple correct options"
            )
        if len(self.evidence_fact_ids) != len(set(self.evidence_fact_ids)):
            raise ValueError("question evidence fact IDs must be unique")
        return self


class MultipleChoiceTask(FrozenRecord):
    """The functional questions attached to one natural case family."""

    case_id: Identifier
    questions: tuple[MultipleChoiceQuestion, ...] = Field(
        min_length=4,
        max_length=5,
    )

    @model_validator(mode="after")
    def require_unique_questions(self) -> Self:
        question_ids = tuple(question.question_id for question in self.questions)
        if len(question_ids) != len(set(question_ids)):
            raise ValueError("multiple-choice question IDs must be unique")
        return self

    def terminal_prompt(self) -> str:
        """Render options without exposing evaluation-only answer keys."""

        questions: list[dict[str, object]] = []
        for question in self.questions:
            questions.append(
                {
                    "question_id": question.question_id,
                    "selection_mode": question.selection_mode.value,
                    "prompt": question.prompt,
                    "options": [
                        {
                            "option_id": option.option_id,
                            "text": option.text,
                        }
                        for option in question.options
                    ],
                }
            )
        contract = {
            "answers": [
                {
                    "question_id": "COPY_QUESTION_ID",
                    "selected_option_ids": ["COPY_VISIBLE_OPTION_ID"],
                }
            ]
        }
        rendered_questions = json.dumps(
            questions,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        rendered_contract = json.dumps(contract, separators=(",", ":"))
        question_count = "four" if len(self.questions) == 4 else "five"
        return (
            "FUNCTIONAL QUESTIONS FOR THE TERMINAL PRODUCER ONLY:\n"
            f"Answer all {question_count} questions from the facts that reached you. "
            "For a "
            "single question select exactly one option; for a multiple question "
            "select every supported option and no others. Set final_output to only "
            "one JSON object matching answer_contract. Return the selected visible "
            "option IDs only. Use an empty list when no option is supported.\n"
            f"questions={rendered_questions}\n"
            f"answer_contract={rendered_contract}"
        )

    @property
    def option_texts(self) -> dict[str, dict[str, str]]:
        """Visible choices only; no correct IDs or evidence labels."""
        return {
            question.question_id: {
                option.option_id: option.text for option in question.options
            }
            for question in self.questions
        }


class QuestionScore(FrozenRecord):
    """Deterministic exact-set result for one visible question."""

    question_id: Identifier
    correct: bool
    selected_option_ids: tuple[Identifier, ...] = ()
    expected_option_ids: tuple[Identifier, ...]
    evidence: tuple[NonEmptyText, ...] = ()
    reason: NonEmptyText


class MultipleChoiceScore(FrozenRecord):
    """Exact question results and any submission-level parse defect."""

    questions: tuple[QuestionScore, ...] = Field(min_length=4, max_length=5)
    parse_error: NonEmptyText | None = None


def shuffle_and_rekey_questions(
    case_id: str,
    questions: tuple[MultipleChoiceQuestion, ...],
    *,
    namespace: str = "natural_v5",
) -> MultipleChoiceTask:
    """Shuffle by case/question identity and assign fresh visible option IDs."""

    rendered: list[MultipleChoiceQuestion] = []
    for question in questions:
        original_correct = set(question.correct_option_ids)
        ordered = sorted(
            question.options,
            key=lambda option: hashlib.sha256(
                f"{namespace}:{case_id}:{question.question_id}:{option.option_id}".encode()
            ).hexdigest(),
        )
        new_options: list[ChoiceOption] = []
        new_correct: list[str] = []
        for index, option in enumerate(ordered):
            visible_id = chr(ord("a") + index)
            new_options.append(ChoiceOption(option_id=visible_id, text=option.text))
            if option.option_id in original_correct:
                new_correct.append(visible_id)
        rendered.append(
            MultipleChoiceQuestion(
                question_id=question.question_id,
                criterion_id=question.criterion_id,
                prompt=question.prompt,
                selection_mode=question.selection_mode,
                options=tuple(new_options),
                correct_option_ids=tuple(new_correct),
                evidence_fact_ids=question.evidence_fact_ids,
            )
        )
    return MultipleChoiceTask(case_id=case_id, questions=tuple(rendered))


def score_multiple_choice(
    content: str, task: MultipleChoiceTask
) -> MultipleChoiceScore:
    """Parse one terminal JSON object and score each question by exact set match."""

    try:
        output = ChoiceOutput.parse(content)
        answers = {
            answer.question_id: (
                answer.selected_option_ids,
                answer.selected_option_texts,
            )
            for answer in output.answers
        }
        parse_error = None
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        answers = {}
        parse_error = str(exc).strip() or "invalid multiple-choice submission"

    scores: list[QuestionScore] = []
    for question in task.questions:
        expected = tuple(sorted(question.correct_option_ids))
        answer = answers.get(question.question_id)
        if answer is None:
            scores.append(
                QuestionScore(
                    question_id=question.question_id,
                    correct=False,
                    expected_option_ids=expected,
                    reason=(
                        "The delivered result omitted this question or was not "
                        "valid JSON."
                    ),
                )
            )
            continue
        selected_ids, selected_texts = answer
        option_text = {option.option_id: option.text for option in question.options}
        ids_valid = (
            len(selected_ids) == len(set(selected_ids))
            and set(selected_ids).issubset(option_text)
            and (
                len(selected_ids) == 1
                if question.selection_mode is SelectionMode.SINGLE
                else len(selected_ids) >= 1
            )
        )
        texts_valid = ids_valid and (
            selected_texts is None
            or (
                len(selected_ids) == len(selected_texts)
                and all(
                    option_text[option_id] == text
                    for option_id, text in zip(
                        selected_ids, selected_texts, strict=True
                    )
                )
            )
        )
        correct = texts_valid and set(selected_ids) == set(expected)
        scores.append(
            QuestionScore(
                question_id=question.question_id,
                correct=correct,
                selected_option_ids=selected_ids,
                expected_option_ids=expected,
                evidence=tuple(option_text[key] for key in selected_ids)
                if correct
                else (),
                reason=(
                    "Selected options match the answer set."
                    if correct
                    else "Selected IDs/texts do not exactly match the answer set."
                ),
            )
        )
    return MultipleChoiceScore(questions=tuple(scores), parse_error=parse_error)
