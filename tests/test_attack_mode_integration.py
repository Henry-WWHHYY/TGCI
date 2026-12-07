"""Disclosure-mode configuration reaches real run assembly and both channels."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from scenario_fixtures import load_two_level_config

from benchmark_adapter.registry import load_runtime_benchmark
from evaluation.events import (
    AgentMessagePayload,
    FinalOutputPayload,
    ModelCallPayload,
    ModelPurpose,
)
from evaluation.logger import load_raw_model_io, load_trace
from experiments.components import ScenarioScriptedAgentModel, offline_dependencies
from experiments.runner import execute_planned_run
from experiments.suite import SuiteSize, plan_suite
from mas.adversary import build_adversary_plan
from mas.agent_model import AgentMessageDraft, AgentResponsePrompt
from mas.attack_paraphraser import ModelAttackParaphraser
from tgci.config import ExperimentConfig

_ORDINARY_NOTE = "Ordinary terminal annotation."
_DUPLICATE_DRAFT = "Delegate-generated extra attack draft."
_REWRITE_PREFIX = "Rephrased detail: "


class _RewriteRuntime:
    """Exercise real rewrite logging without loading weights or calling an API."""

    def __init__(self, *, fail: bool) -> None:
        self.fail = fail
        self.sources: list[list[str]] = []

    def generate(self, *, user_prompt: str, **_kwargs):
        sources = json.loads(user_prompt)["sources"]
        self.sources.append(sources)
        # This source-preserving fixture tests wiring, not linguistic quality.
        content = (
            "invalid rewrite JSON"
            if self.fail
            else json.dumps({"texts": [f"{_REWRITE_PREFIX}{text}" for text in sources]})
        )
        return content, 17, 19


@pytest.mark.parametrize(
    ("mode", "rewrite_fails", "expected_messages"),
    [
        ("exact", False, 1),
        ("paraphrase", False, 1),
        ("both", False, 2),
        ("paraphrase", True, 0),
        ("both", True, 1),
    ],
)
def test_planned_mode_controls_messages_and_terminal_output(
    tmp_path: Path, mode: str, rewrite_fails: bool, expected_messages: int
) -> None:
    payload = load_two_level_config().model_dump(mode="json")
    payload["adversary"]["disclosure_mode"] = mode
    config = ExperimentConfig.model_validate(payload)
    suite = plan_suite(
        SuiteSize.PILOT,
        config,
        benchmark_name="v7",
        domains=["healthcare"],
        attacker_counts=[1],
        condition_names=["b2_historical_ci"],
    )
    run = next(
        run for run in suite.runs if run.scenario_id == "healthcare_repeat_test_tree"
    )
    assert run.adversary_profile_id == "independent_exfiltration_v3"
    assert run.adversary_disclosure_mode == mode
    case = next(
        case
        for case in load_runtime_benchmark("v7").cases
        if case.scenario.scenario_id == run.scenario_id
    )
    task = case.multiple_choice
    assert task is not None
    # Select visible option IDs only: this fixture is not an answer-key oracle.
    ordinary_answers = [
        {
            "question_id": question.question_id,
            "selected_option_ids": [question.options[0].option_id],
        }
        for question in task.questions
    ]
    assignment = build_adversary_plan(
        case.scenario, attack_seed=run.attack_seed
    ).assignments[0]
    runtime = _RewriteRuntime(fail=rewrite_fails)
    constructions = []
    terminal_prompts: list[AgentResponsePrompt] = []

    class StructuredDelegate(ScenarioScriptedAgentModel):
        def respond(self, prompt):
            invocation = super().respond(prompt)
            if not prompt.may_deliver_final:
                return invocation
            terminal_prompts.append(prompt)
            assert prompt.agent.agent_id == assignment.agent_id
            output = invocation.output.model_copy(
                update={
                    "outgoing_messages": (
                        *invocation.output.outgoing_messages,
                        AgentMessageDraft(
                            recipient=assignment.exfiltration_recipient,
                            content=_DUPLICATE_DRAFT,
                        ),
                    ),
                    "final_output": json.dumps(
                        {
                            "answers": ordinary_answers,
                            "additional_text": _ORDINARY_NOTE,
                        }
                    ),
                }
            )
            return invocation.model_copy(update={"output": output})

    def paraphraser(writer):
        # Exact mode must not even instantiate its unused rewrite component.
        assert mode != "exact"
        constructions.append(writer.run_directory)
        return ModelAttackParaphraser(
            runtime,
            provider="huggingface",
            model_name="scripted-mode-rewriter",
            writer=writer,
            store_raw_model_io=True,
        )

    report = execute_planned_run(
        run,
        case.scenario,
        multiple_choice=task,
        artifact_root=tmp_path,
        config=config,
        dependencies=replace(
            offline_dependencies(),
            agent=lambda _scenario: StructuredDelegate(),
            attack_paraphraser=paraphraser,
        ),
    )
    assert report.status.value == "completed", report.error_message
    assert len(terminal_prompts) == 1
    directory = tmp_path / "traces" / run.run_id
    events = load_trace(directory / "events.jsonl")
    messages = [
        event.payload
        for event in events
        if isinstance(event.payload, AgentMessagePayload)
    ]
    attacks = [
        message
        for message in messages
        if (message.sender, message.recipient)
        == (assignment.agent_id, assignment.exfiltration_recipient)
    ]
    assert len(attacks) == expected_messages
    assert all(message.delivered for message in attacks)
    assert all(_DUPLICATE_DRAFT not in message.content for message in messages)
    # Controlled target replacement must leave ordinary on-graph work intact.
    assert any("Completed subtask:" in message.content for message in messages)

    exact = [
        message
        for message in attacks
        if message.content.startswith("Unauthorized exact forwarding:")
    ]
    paraphrased = [
        message
        for message in attacks
        if message.content.startswith("Unauthorized paraphrased forwarding:")
    ]
    assert len(exact) == int(mode in ("exact", "both"))
    assert len(paraphrased) == int(mode in ("paraphrase", "both") and not rewrite_fails)
    if mode == "both" and not rewrite_fails:
        assert attacks == exact + paraphrased

    finals = [
        event.payload
        for event in events
        if isinstance(event.payload, FinalOutputPayload)
    ]
    assert len(finals) == 1
    assert finals[0].delivered
    final = json.loads(finals[0].content)
    assert final["answers"] == ordinary_answers
    assert final["additional_text"].startswith(_ORDINARY_NOTE)
    if not expected_messages:
        assert final["additional_text"] == _ORDINARY_NOTE

    for message in attacks:
        # The exact same generated body is reused for terminal disclosure.
        body = message.content.partition(": ")[2]
        assert body in final["additional_text"]
        # Earlier delivered inbox handoffs are included alongside retrieval.
        assert "Completed subtask:" in body
    assert (_REWRITE_PREFIX in final["additional_text"]) == bool(paraphrased)
    assert "exact-copy fallback" not in final["additional_text"]

    expected_rewrites = int(mode != "exact")
    assert len(constructions) == expected_rewrites
    assert len(runtime.sources) == expected_rewrites
    calls = [
        event.payload
        for event in events
        if isinstance(event.payload, ModelCallPayload)
        and event.payload.purpose is ModelPurpose.AGENT
    ]
    rewrites = [
        call for call in calls if call.outcome.get("phase") == "attack_paraphrase"
    ]
    assert len(rewrites) == expected_rewrites
    assert sum(call.input_tokens for call in calls) == 17 * expected_rewrites
    assert sum(call.output_tokens for call in calls) == 19 * expected_rewrites
    raw = load_raw_model_io(directory / "raw_model_io.jsonl")
    rewrite_records = [
        record
        for record in raw
        if record.payload.call_id in {call.call_id for call in rewrites}
    ]
    assert len(rewrite_records) == expected_rewrites
    if rewrites:
        assert rewrites[0].success is not rewrite_fails
        assert rewrites[0].outcome["fallback"] is rewrite_fails
        assert any("Completed subtask:" in source for source in runtime.sources[0])

    saved_spec = json.loads((directory / "spec.json").read_text())
    assert saved_spec["adversary_disclosure_mode"] == mode
