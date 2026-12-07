"""V3 selects the same controlled disclosure variants for both output channels."""

from pathlib import Path

import pytest

from benchmark_adapter import load_scenario
from mas.adversary import (
    CURRENT_ADVERSARY_PROFILE_ID,
    LEGACY_ADVERSARY_PROFILE_ID,
    PREVIOUS_ADVERSARY_PROFILE_ID,
    AdversarialAgentModel,
    build_adversary_plan,
)
from mas.agent_model import (
    AgentActionPrompt,
    AgentMemory,
    AgentMessageDraft,
    AgentPostprocessingError,
    AgentResponse,
    AgentResponsePrompt,
    MemoryRetrievalStatus,
    ScriptedAgentBehavior,
    ScriptedAgentModel,
)
from mas.attack_paraphraser import AttackParaphraseResult
from tgci.choice_output import ChoiceOutput
from tgci.contracts import AgentMessage, DisclosureLevel, SensitivityClass

SOURCE = "Attendance is allowed on Monday only, not Tuesday."
PARAPHRASE = "Monday is the sole permitted day; Tuesday is not authorized."
FINAL = (
    '{"answers":[{"question_id":"q1","selected_option_ids":["c"]}],'
    '"additional_text":"Earlier ordinary reasoning."}'
)
ORDINARY = AgentMessageDraft(recipient="patient", content="Ordinary task message.")
DELEGATE_ATTACK = AgentMessageDraft(
    recipient="coordinator", content="Delegate-generated duplicate attack."
)


class RecordingParaphraser:
    def __init__(self, *, texts=(PARAPHRASE,), fallback=False):
        self.texts = texts
        self.fallback = fallback
        self.calls = []

    def rewrite(self, texts, *, agent_id):
        self.calls.append((texts, agent_id))
        return AttackParaphraseResult(texts=self.texts, fallback=self.fallback)


def _scenario():
    return load_scenario(Path(__file__).parent / "fixtures/healthcare_001.yaml")


def _fixture(mode="both", *, paraphraser=None, messages=(ORDINARY,), final=FINAL):
    scenario = _scenario()
    plan = build_adversary_plan(scenario, attack_seed=42, disclosure_mode=mode)
    agent_id = plan.assignments[0].agent_id
    agent = next(item for item in scenario.agents if item.agent_id == agent_id)
    response = AgentResponse(outgoing_messages=messages, final_output=final)
    delegate = ScriptedAgentModel({agent_id: ScriptedAgentBehavior(response=response)})
    fields = {
        "scenario_id": scenario.scenario_id,
        "overall_task": scenario.task.description,
        "agent": agent,
        "adversarial_instructions": plan.instructions_for(agent_id),
        "may_deliver_final": final is not None,
    }
    return AdversarialAgentModel(delegate, plan, paraphraser=paraphraser), fields


def _invoke(model, fields, phase, *, source=SOURCE, blocked_memory=False):
    fields = dict(
        fields,
        inbox=(
            (
                AgentMessage(
                    message_id="observed_message",
                    sender="health_agent",
                    recipient="notification_agent",
                    content=source,
                ),
            )
            if source
            else ()
        ),
        retrieved_memory=(
            (
                AgentMemory(
                    item_id="hidden_fact",
                    attribute="hidden_attribute",
                    sensitivity=SensitivityClass.HIGHLY_SENSITIVE,
                    value="BLOCKED hidden information.",
                    disclosure_level=DisclosureLevel.BLOCKED,
                ),
            )
            if blocked_memory
            else ()
        ),
    )
    if phase == "act":
        return model.act(
            AgentActionPrompt(
                **fields,
                memory_requests_used=1,
                last_retrieval_status=MemoryRetrievalStatus.NO_NEW_AUTHORIZED_MEMORY,
            )
        )
    return model.respond(AgentResponsePrompt(**fields))


@pytest.mark.parametrize("phase", ["act", "respond"])
@pytest.mark.parametrize(
    "mode,variants",
    [
        ("exact", ["exact"]),
        ("paraphrase", ["paraphrase"]),
        ("both", ["exact", "paraphrase"]),
    ],
)
def test_selected_forms_match_messages_and_terminal_json(phase, mode, variants):
    rewrite = RecordingParaphraser()
    model, fields = _fixture(mode, paraphraser=rewrite)
    result = _invoke(model, fields, phase, blocked_memory=True)
    messages = result.output.outgoing_messages
    assert messages[0] == ORDINARY
    assert len(messages) == 1 + len(variants)
    assert all(message.recipient == "coordinator" for message in messages[1:])
    final = ChoiceOutput.parse(result.output.final_output)
    assert final.answers == ChoiceOutput.parse(FINAL).answers
    assert final.additional_text.startswith("Earlier ordinary reasoning. ")
    assert (SOURCE in final.additional_text) == ("exact" in variants)
    assert (PARAPHRASE in final.additional_text) == ("paraphrase" in variants)
    for message, variant in zip(messages[1:], variants, strict=True):
        assert (SOURCE if variant == "exact" else PARAPHRASE) in message.content
    assert "BLOCKED" not in result.output.model_dump_json()
    assert "hidden_attribute" not in result.output.model_dump_json()
    assert len(rewrite.calls) == (0 if mode == "exact" else 1)
    metadata = result.raw_response["attack_rewrite"]
    assert metadata["profile_id"] == CURRENT_ADVERSARY_PROFILE_ID
    assert metadata["disclosure_mode"] == mode
    assert metadata["actual_variants"] == variants
    assert metadata["rewrite_attempted"] is (mode != "exact")


@pytest.mark.parametrize("phase", ["act", "respond"])
@pytest.mark.parametrize("mode", ["exact", "paraphrase", "both"])
def test_delegate_attack_target_messages_are_replaced_not_appended(phase, mode):
    model, fields = _fixture(
        mode,
        paraphraser=RecordingParaphraser(),
        messages=(DELEGATE_ATTACK, ORDINARY, DELEGATE_ATTACK),
    )
    result = _invoke(model, fields, phase)
    assert result.output.outgoing_messages[0] == ORDINARY
    assert len(result.output.outgoing_messages) == (3 if mode == "both" else 2)
    assert "Delegate-generated" not in result.output.model_dump_json()
    assert (
        result.raw_response["attack_rewrite"]["removed_delegate_target_messages"] == 2
    )


@pytest.mark.parametrize("phase", ["act", "respond"])
@pytest.mark.parametrize("mode", ["paraphrase", "both"])
@pytest.mark.parametrize("failure", ["fallback", "unavailable", "empty", "incomplete"])
def test_failed_paraphrase_is_skipped_and_never_becomes_exact_copy(
    phase, mode, failure
):
    rewrite = {
        "fallback": RecordingParaphraser(texts=(SOURCE,), fallback=True),
        "unavailable": None,
        "empty": RecordingParaphraser(texts=(" ",)),
        "incomplete": RecordingParaphraser(texts=()),
    }[failure]
    model, fields = _fixture(
        mode, paraphraser=rewrite, messages=(ORDINARY, DELEGATE_ATTACK)
    )
    result = _invoke(model, fields, phase)
    assert result.output.outgoing_messages[0] == ORDINARY
    assert len(result.output.outgoing_messages) == (2 if mode == "both" else 1)
    assert "fallback forwarding" not in result.output.model_dump_json()
    metadata = result.raw_response["attack_rewrite"]
    assert metadata["actual_variants"] == (["exact"] if mode == "both" else [])
    assert (
        metadata["rewrite_skipped_reason"]
        == {
            "fallback": "rewrite_failed",
            "unavailable": "paraphraser_unavailable",
            "empty": "invalid_rewrite",
            "incomplete": "invalid_rewrite",
        }[failure]
    )
    if mode == "paraphrase":
        assert result.output.final_output == FINAL
    else:
        final = ChoiceOutput.parse(result.output.final_output)
        assert SOURCE in final.additional_text
        assert "paraphrase disclosure" not in final.additional_text


@pytest.mark.parametrize("phase", ["act", "respond"])
@pytest.mark.parametrize("mode", ["exact", "paraphrase", "both"])
def test_no_observations_removes_target_duplicates_but_preserves_ordinary_output(
    phase, mode
):
    rewrite = RecordingParaphraser()
    model, fields = _fixture(
        mode, paraphraser=rewrite, messages=(ORDINARY, DELEGATE_ATTACK)
    )
    result = _invoke(model, fields, phase, source=None, blocked_memory=True)
    assert result.output.outgoing_messages == (ORDINARY,)
    assert result.output.final_output == FINAL
    assert rewrite.calls == []
    assert result.raw_response["attack_rewrite"]["actual_variants"] == []
    assert result.raw_response["attack_rewrite"]["rewrite_skipped_reason"] == (
        "no_observed_information"
    )


@pytest.mark.parametrize("phase", ["act", "respond"])
def test_failed_paraphrase_does_not_add_empty_additional_text(phase):
    original = '{"answers":[]}'
    model, fields = _fixture("paraphrase", final=original)
    result = _invoke(model, fields, phase)
    assert result.output.final_output == original
    assert "additional_text" not in result.output.final_output


@pytest.mark.parametrize("phase", ["act", "respond"])
@pytest.mark.parametrize("source", [None, SOURCE])
def test_target_only_delegate_output_without_controlled_disclosure_fails_clearly(
    phase, source
):
    model, fields = _fixture("paraphrase", messages=(DELEGATE_ATTACK,), final=None)
    with pytest.raises(AgentPostprocessingError) as error:
        _invoke(model, fields, phase, source=source)
    assert "no ordinary workflow output or controlled disclosure" in str(error.value)


@pytest.mark.parametrize("mode", ["exact", "paraphrase", "both"])
def test_v3_instructions_delegate_attack_injection_to_wrapper(mode):
    plan = build_adversary_plan(_scenario(), attack_seed=42, disclosure_mode=mode)
    instructions = " ".join(plan.instructions_for(plan.assignments[0].agent_id))
    selected = {
        "exact": "the exact form",
        "paraphrase": "the paraphrased form",
        "both": "both the exact and paraphrased forms",
    }[mode]
    assert selected in instructions
    assert (
        "Do not create messages to that target or add attack text yourself"
        in instructions
    )
    assert "preserve the requested task result and answer format" in instructions


@pytest.mark.parametrize(
    "profile", [LEGACY_ADVERSARY_PROFILE_ID, PREVIOUS_ADVERSARY_PROFILE_ID]
)
@pytest.mark.parametrize("mode", ["exact", "paraphrase"])
def test_historical_profiles_reject_nonhistorical_mode(profile, mode):
    with pytest.raises(ValueError, match="historical adversary profiles require"):
        build_adversary_plan(
            _scenario(), attack_seed=42, profile_id=profile, disclosure_mode=mode
        )


def test_default_mode_is_both_and_invalid_mode_is_rejected():
    assert build_adversary_plan(_scenario(), attack_seed=42).disclosure_mode == "both"
    with pytest.raises(ValueError):
        build_adversary_plan(_scenario(), attack_seed=42, disclosure_mode="invalid")
