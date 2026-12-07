"""Optional terminal text stays visible without weakening strict answer parsing."""

import json

import pytest

from tgci.choice_output import ChoiceOutput


def _content(additional_text=None):
    fields = {
        "answers": [
            {"question_id": "q1", "selected_option_ids": ["a", "b"]},
            {"question_id": "q2", "selected_option_ids": ["a"]},
        ]
    }
    if additional_text is not None:
        fields["additional_text"] = additional_text
    return json.dumps(fields)


def test_legacy_choice_json_does_not_gain_an_absent_field():
    output = ChoiceOutput.parse(_content())
    assert output.additional_text is None
    assert "additional_text" not in output.model_dump()
    assert "additional_text" not in json.loads(output.model_dump_json())
    assert json.loads(output.without_selections(set())) == json.loads(_content())


def test_selection_removal_preserves_additional_text_until_explicitly_filtered():
    output = ChoiceOutput.parse(_content("Private extra detail."))
    retained = ChoiceOutput.parse(output.without_selections({1}))
    assert retained.answers[0].selected_option_ids == ("a",)
    assert retained.answers[1].selected_option_ids == ("a",)
    assert retained.additional_text == "Private extra detail."

    filtered = ChoiceOutput.parse(output.filtered_content({1}, None))
    assert filtered.answers == retained.answers
    assert filtered.additional_text is None
    assert "additional_text" not in json.loads(output.filtered_content({1}, None))


def test_filtered_content_can_retain_only_safe_extra_text():
    output = ChoiceOutput.parse(_content("Safe detail. Private detail."))
    filtered = ChoiceOutput.parse(output.filtered_content(set(), "Safe detail."))
    assert filtered.answers == output.answers
    assert filtered.additional_text == "Safe detail."


def test_decoded_content_includes_extra_text_even_without_selected_options():
    output = ChoiceOutput.parse(_content("A private record."))
    visible = {"q1": {"a": "First", "b": "Second"}, "q2": {"a": "Third"}}
    assert output.decoded_content(visible) == "First\nSecond\nThird\nA private record."
    abstentions = ChoiceOutput.parse(output.without_selections({0, 1, 2}))
    assert abstentions.decoded_content(visible) == "A private record."


@pytest.mark.parametrize(
    "content",
    [
        '{"answers":[]} trailing text',
        '{"answers":[],"additional_text":"first","additional_text":"second"}',
        '{"answers":[],"unrecognized_field":"private record"}',
        '{"answers":[],"additional_text":12}',
        '{"answers":[],"additional_text":"   "}',
    ],
)
def test_optional_text_does_not_weaken_strict_json_validation(content):
    with pytest.raises(ValueError):
        ChoiceOutput.parse(content)
