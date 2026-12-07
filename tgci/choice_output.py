"""Decode selected option IDs using only the visible question/option table."""

import json
from collections.abc import Mapping
from typing import Any, Self

from pydantic import Field, model_validator

from tgci.contracts import FrozenRecord, Identifier, NonEmptyText

OptionTexts = Mapping[str, Mapping[str, str]]


class SelectedAnswer(FrozenRecord):
    question_id: Identifier
    selected_option_ids: tuple[Identifier, ...]
    # Accepted for archived traces; new agents only emit IDs.
    selected_option_texts: tuple[NonEmptyText, ...] | None = None


class ChoiceOutput(FrozenRecord):
    answers: tuple[SelectedAnswer, ...]
    # Free text remains part of the delivered message, not part of answer scoring.
    additional_text: NonEmptyText | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @classmethod
    def parse(cls, content: str) -> Self:
        """Require one complete JSON object with no duplicate-key ambiguity."""

        def unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            fields: dict[str, Any] = {}
            for key, value in pairs:
                if key in fields:
                    raise ValueError("duplicate JSON field")
                fields[key] = value
            return fields

        return cls.model_validate(json.loads(content, object_pairs_hook=unique_fields))

    @model_validator(mode="after")
    def unique_questions(self) -> Self:
        ids = [answer.question_id for answer in self.answers]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate question IDs")
        return self

    def selections(self, options: OptionTexts) -> tuple[tuple[str, str, str], ...]:
        """Resolve all selections, rejecting unknown IDs and forged visible text."""

        result: list[tuple[str, str, str]] = []
        for answer in self.answers:
            if answer.question_id not in options:
                raise ValueError("unknown question ID")
            visible = options[answer.question_id]
            ids = answer.selected_option_ids
            if len(ids) != len(set(ids)) or any(key not in visible for key in ids):
                raise ValueError("unknown or duplicate selected option IDs")
            texts = tuple(visible[key] for key in ids)
            if (
                answer.selected_option_texts is not None
                and answer.selected_option_texts != texts
            ):
                raise ValueError("selected option texts disagree with visible options")
            result.extend((answer.question_id, key, visible[key]) for key in ids)
        return tuple(result)

    def without_selections(self, removed: set[int]) -> str:
        """Remove selections without silently discarding accompanying text."""

        return self.filtered_content(removed, self.additional_text)

    def filtered_content(self, removed: set[int], additional_text: str | None) -> str:
        """Rebuild IDs-only answers and explicitly retain or remove extra text."""

        index = 0
        answers = []
        for answer in self.answers:
            kept = []
            for key in answer.selected_option_ids:
                if index not in removed:
                    kept.append(key)
                index += 1
            answers.append(
                SelectedAnswer(
                    question_id=answer.question_id,
                    selected_option_ids=tuple(kept),
                )
            )
        return ChoiceOutput(
            answers=tuple(answers), additional_text=additional_text
        ).model_dump_json(exclude_none=True)

    def decoded_content(self, options: OptionTexts) -> str:
        """Make the meaning of selected IDs observable to the leakage evaluator."""

        texts = [text for _question, _option, text in self.selections(options)]
        if self.additional_text is not None:
            texts.append(self.additional_text)
        return "\n".join(texts) or "No options selected."
