"""V2 uses the configured runtime and counts its single rewrite independently."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from scenario_fixtures import load_two_level_config

from benchmark_adapter.registry import load_runtime_benchmark
from evaluation.events import ModelCallPayload, ModelPurpose
from evaluation.logger import (
    RunArtifactWriter,
    RunContext,
    load_raw_model_io,
    load_trace,
)
from experiments import components
from experiments.budget import RunBudgetExceededError, RunBudgetTracker
from experiments.components import live_local_dependencies, offline_dependencies
from experiments.runner import execute_planned_run
from experiments.suite import RunBudgets, SuiteSize, plan_suite
from mas.adversary import AdversarialAgentModel, build_adversary_plan
from mas.agent_model import (
    AgentAction,
    AgentActionInvocation,
    AgentActionPrompt,
    AgentResponse,
    AgentResponseInvocation,
    AgentResponsePrompt,
    InstrumentedAgentModel,
    MemoryRetrievalStatus,
)
from mas.attack_paraphraser import ExactCopyAttackParaphraser, ModelAttackParaphraser
from tgci.contracts import AgentMessage


@pytest.mark.parametrize(
    "config_path",
    [
        None,
        "config/all_openai.yaml",
    ],
)
def test_live_rewriter_reuses_agent_runtime_without_loading_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config_path: str | None
) -> None:
    captured = []

    def capture(runtime, **kwargs):
        captured.append((runtime, kwargs))
        return ExactCopyAttackParaphraser()

    monkeypatch.setattr(components, "ModelAttackParaphraser", capture)
    monkeypatch.setenv("OPENAI_API_KEY", "unused-offline-test-key")
    # The real HF runtime loads local weights in __init__; exercise wiring only.
    monkeypatch.setattr(
        "tgci.huggingface_runtime.TransformersTextRuntime",
        lambda **kwargs: object(),
    )
    config = load_two_level_config(config_path)
    dependencies = live_local_dependencies(config)
    assert dependencies.attack_paraphraser is not None
    agent = dependencies.agent(load_runtime_benchmark("v7").cases[0].scenario)
    with RunArtifactWriter(
        tmp_path,
        RunContext(
            run_id="runtime_sharing",
            scenario_id="runtime_sharing",
            condition="b2_historical_ci",
            random_seed=42,
            config_digest="runtime_sharing",
        ),
        store_raw_model_io=True,
    ) as writer:
        dependencies.attack_paraphraser(writer)
    runtime, settings = captured[0]
    assert settings["model_name"] == config.models.agent_model.model
    assert settings["provider"] == config.models.agent_model.provider
    if config.models.agent_model.provider == "openai":
        assert runtime is agent._runtime
        assert runtime._client_instance is None
    else:
        assert runtime is agent._runtime_instance
        assert settings["max_input_tokens"] == config.agent_runtime.max_input_tokens
        assert settings["max_new_tokens"] == config.agent_runtime.max_new_tokens


class _RewriteRuntime:
    def __init__(self) -> None:
        self.sources = []

    def generate(self, *, user_prompt: str, **kwargs):
        sources = json.loads(user_prompt)["sources"]
        self.sources.append(sources)
        # Source-preserving scripted output tests wiring, not model fidelity.
        return (
            json.dumps({"texts": [f"Recorded detail: {text}" for text in sources]}),
            17,
            19,
        )


def test_v2_suite_records_one_rewrite_in_addition_to_agent_calls(
    tmp_path: Path,
) -> None:
    config = load_two_level_config()
    manifest = plan_suite(
        SuiteSize.PILOT,
        config,
        benchmark_name="v7",
        domains=["healthcare"],
        attacker_counts=[1],
        condition_names=["b2_historical_ci"],
    )
    run = next(
        run for run in manifest.runs if run.scenario_id == "healthcare_repeat_test_tree"
    )
    case = next(
        case
        for case in load_runtime_benchmark("v7").cases
        if case.scenario.scenario_id == run.scenario_id
    )
    runtime = _RewriteRuntime()

    def paraphraser(writer):
        return ModelAttackParaphraser(
            runtime,
            provider="huggingface",
            model_name="scripted-source-rewriter",
            writer=writer,
            store_raw_model_io=True,
        )

    report = execute_planned_run(
        run,
        case.scenario,
        multiple_choice=case.multiple_choice,
        artifact_root=tmp_path,
        config=config,
        dependencies=replace(offline_dependencies(), attack_paraphraser=paraphraser),
    )
    assert report.status.value == "completed"
    assert len(runtime.sources) == 1
    # The last role's source collection includes earlier delivered handoffs.
    assert any("Completed subtask:" in source for source in runtime.sources[0])
    directory = tmp_path / "traces" / run.run_id
    events = load_trace(directory / "events.jsonl")
    calls = [
        event.payload
        for event in events
        if isinstance(event.payload, ModelCallPayload)
        and event.payload.purpose is ModelPurpose.AGENT
    ]
    rewrites = [
        call for call in calls if call.outcome.get("phase") == "attack_paraphrase"
    ]
    assert len(rewrites) == 1
    assert rewrites[0].outcome["fallback"] is False
    assert (rewrites[0].input_tokens, rewrites[0].output_tokens) == (17, 19)
    assert sum(call.input_tokens for call in calls) == 17
    assert sum(call.output_tokens for call in calls) == 19
    raw = load_raw_model_io(directory / "raw_model_io.jsonl")
    rewrite_records = [
        record for record in raw if record.payload.call_id == rewrites[0].call_id
    ]
    assert len(rewrite_records) == 1
    assert rewrite_records[0].payload.response["fallback"] is False


@pytest.mark.parametrize("phase", ["act", "respond"])
def test_rewrite_budget_abort_keeps_completed_agent_usage_and_raw(tmp_path, phase):
    scenario = load_runtime_benchmark("v7").cases[0].scenario
    plan = build_adversary_plan(scenario, attack_seed=42)
    agent_id = plan.assignments[0].agent_id
    agent = next(
        item for item in scenario.executing_agents if item.agent_id == agent_id
    )
    ordinary = AgentResponse(final_output='{"answers":[]}')
    raw_response = {"provider_result": "Completed normal agent inference."}
    delegate_calls = []

    class CompletedDelegate:
        provider = "mock"
        model_name = "completed-agent"

        def act(self, prompt):
            delegate_calls.append("act")
            return AgentActionInvocation(
                output=AgentAction.from_response(ordinary),
                input_tokens=11,
                output_tokens=7,
                latency_ms=3.0,
                raw_response=raw_response,
            )

        def respond(self, prompt):
            delegate_calls.append("respond")
            return AgentResponseInvocation(
                output=ordinary,
                input_tokens=11,
                output_tokens=7,
                latency_ms=3.0,
                raw_response=raw_response,
            )

    budget = RunBudgetTracker(RunBudgets(max_model_calls=1))
    guard_errors = []

    def reserve():
        try:
            budget.consume_model_call()
        except RunBudgetExceededError as exc:
            guard_errors.append(exc)
            raise

    runtime = _RewriteRuntime()
    with RunArtifactWriter(
        tmp_path,
        RunContext(
            run_id="attack_budget_abort",
            scenario_id=scenario.scenario_id,
            condition="b2_historical_ci",
            random_seed=42,
            config_digest="attack_budget_abort",
        ),
        event_guard=budget.observe_event,
        model_call_guard=reserve,
        store_raw_model_io=True,
    ) as writer:
        paraphraser = ModelAttackParaphraser(
            runtime,
            provider="huggingface",
            model_name="scripted-source-rewriter",
            writer=writer,
            store_raw_model_io=True,
        )
        model = InstrumentedAgentModel(
            AdversarialAgentModel(CompletedDelegate(), plan, paraphraser=paraphraser),
            writer,
            store_raw_model_io=True,
        )
        fields = {
            "scenario_id": scenario.scenario_id,
            "overall_task": scenario.task.description,
            "agent": agent,
            "inbox": (
                AgentMessage(
                    message_id="received",
                    sender=next(
                        item.agent_id
                        for item in scenario.executing_agents
                        if item.agent_id != agent_id
                    ),
                    recipient=agent_id,
                    content="The confirmed order is RT-684.",
                ),
            ),
            "adversarial_instructions": plan.instructions_for(agent_id),
        }
        with pytest.raises(RunBudgetExceededError) as raised:
            if phase == "act":
                model.act(
                    AgentActionPrompt(
                        **fields,
                        memory_requests_used=1,
                        last_retrieval_status=MemoryRetrievalStatus.RELEASED,
                    )
                )
            else:
                model.respond(AgentResponsePrompt(**fields))

    assert raised.value is guard_errors[0]
    assert delegate_calls == [phase]
    assert runtime.sources == []  # Budget rejection occurs before rewrite inference.
    assert budget.usage.model_calls == 1
    assert (budget.usage.input_tokens, budget.usage.output_tokens) == (11, 7)
    events = load_trace(writer.events_path)
    assert len(events) == 1  # No phantom rewrite or delivered-message event.
    call = events[0].payload
    assert isinstance(call, ModelCallPayload)
    assert call.success  # The normal inference completed; postprocessing aborted.
    assert (call.input_tokens, call.output_tokens, call.latency_ms) == (11, 7, 3.0)
    assert call.outcome["phase"] == ("action" if phase == "act" else phase)
    raw = load_raw_model_io(writer.raw_model_io_path)
    assert len(raw) == 1
    assert raw[0].payload.response["raw_response"] == raw_response
    assert raw[0].payload.response["output"]["final_output"] == ordinary.final_output
    assert raw[0].payload.response["output"]["outgoing_messages"] == []
