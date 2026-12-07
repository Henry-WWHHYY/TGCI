"""Local action schemas and failed generations remain enforceable and auditable."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import pytest
from pydantic import ValidationError

from evaluation.events import ErrorPayload, ModelCallPayload
from evaluation.logger import (
    RunArtifactWriter,
    RunContext,
    load_raw_model_io,
    load_trace,
)
from mas.agent_action_schema import AgentActionOutput
from mas.agent_model import (
    AgentAction,
    AgentActionKind,
    AgentActionPrompt,
    AgentOutputError,
    AgentPlanPrompt,
    AgentResponsePrompt,
    InstrumentedAgentModel,
)
from mas.huggingface_agent import HuggingFaceAgentModel
from tgci.contracts import AgentSpec
from tgci.structured_output import constraint_compatible_schema

type Phase = Literal["action", "plan", "respond"]

REVISION = "a" * 40
REQUEST: dict[str, Any] = {
    "action": "request_memory",
    "missing_information": ["confirmed reservation reference"],
    "memory_query": "confirmed reservation reference",
    "memory_justification": "Confirm the existing reservation.",
}
MESSAGE: dict[str, Any] = {
    "action": "complete",
    "outgoing_messages": [
        {"recipient": "review_agent", "content": "The reservation is confirmed."}
    ],
    "final_output": None,
}
FINAL: dict[str, Any] = {
    "action": "complete",
    "outgoing_messages": [],
    "final_output": "The reservation is confirmed.",
}


class FakeRuntime:
    def __init__(self, output: str, *, output_tokens: int = 19) -> None:
        self.output = output
        self.output_tokens = output_tokens
        self.calls: list[dict[str, Any]] = []

    def generate(self, **kwargs: Any) -> tuple[str, int, int]:
        self.calls.append(kwargs)
        return self.output, 37, self.output_tokens


def _model(runtime: FakeRuntime) -> HuggingFaceAgentModel:
    return HuggingFaceAgentModel(
        model_name="local-test-model",
        revision=REVISION,
        cache_dir=Path("unused-test-cache"),
        device="cpu",
        torch_dtype="float32",
        max_input_tokens=4096,
        max_new_tokens=512,
        runtime=runtime,
    )


def _agent() -> AgentSpec:
    return AgentSpec(
        agent_id="service_agent",
        role="service coordinator",
        task="Confirm the existing reservation.",
    )


def _action_prompt() -> AgentActionPrompt:
    return AgentActionPrompt(
        scenario_id="local_schema_case",
        overall_task="Confirm the requested service arrangement.",
        agent=_agent(),
        allowed_recipients=("review_agent",),
        may_deliver_final=True,
    )


def _invoke(
    model: HuggingFaceAgentModel | InstrumentedAgentModel, phase: Phase
) -> None:
    prompt = _action_prompt()
    if phase == "action":
        model.act(prompt)
    elif phase == "plan":
        model.plan(
            AgentPlanPrompt(
                scenario_id=prompt.scenario_id,
                overall_task=prompt.overall_task,
                agent=prompt.agent,
                allowed_recipients=prompt.allowed_recipients,
                may_deliver_final=prompt.may_deliver_final,
            )
        )
    else:
        model.respond(
            AgentResponsePrompt(
                scenario_id=prompt.scenario_id,
                overall_task=prompt.overall_task,
                agent=prompt.agent,
                allowed_recipients=prompt.allowed_recipients,
                may_deliver_final=prompt.may_deliver_final,
            )
        )


def _parser_accepts(schema: dict[str, Any], value: dict[str, Any]) -> bool:
    """Exercise the installed local generation constraint engine, without a model."""

    enforcer = pytest.importorskip("lmformatenforcer")
    parser = enforcer.JsonSchemaParser(constraint_compatible_schema(schema))
    for character in json.dumps(value, separators=(",", ":")):
        if character not in parser.get_allowed_characters():
            return False
        parser = parser.add_character(character)
    return bool(parser.can_end())


@pytest.mark.parametrize("decision", [REQUEST, MESSAGE, FINAL])
def test_local_action_uses_shared_envelope_and_unwraps_valid_decisions(
    decision: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    generated = json.dumps({"decision": decision})
    runtime = FakeRuntime(generated)
    ticks = iter((10.0, 10.25))
    monkeypatch.setattr("mas.huggingface_agent.perf_counter", lambda: next(ticks))

    invocation = _model(runtime).act(_action_prompt())

    assert invocation.output == AgentAction.model_validate(decision)
    assert invocation.output.action in (
        AgentActionKind.REQUEST_MEMORY,
        AgentActionKind.COMPLETE,
    )
    assert (invocation.input_tokens, invocation.output_tokens) == (37, 19)
    assert invocation.latency_ms == pytest.approx(250.0)
    assert isinstance(invocation.raw_response, dict)
    assert invocation.raw_response["generated_text"] == generated
    assert invocation.raw_response["model_revision"] == REVISION
    assert len(runtime.calls) == 1
    call = runtime.calls[0]
    schema = AgentActionOutput.model_json_schema()
    assert call["json_schema"] == schema
    assert json.loads(call["user_prompt"])["output_schema"] == schema
    assert call["stop_after_json"] is True
    assert (call["max_input_tokens"], call["max_new_tokens"]) == (4096, 512)
    assert _parser_accepts(schema, {"decision": decision})


@pytest.mark.parametrize(
    "decision",
    [
        {
            "action": "request_memory",
            "memory_query": "confirmed reservation reference",
            "memory_justification": "Confirm the existing reservation.",
        },
        {"action": "complete"},
    ],
)
def test_shared_action_schema_closes_old_generation_validation_gap(
    decision: dict[str, Any],
) -> None:
    # These are the formerly legal constrained outputs rejected only after generation.
    assert _parser_accepts(AgentAction.model_json_schema(), decision)
    with pytest.raises(ValidationError):
        AgentAction.model_validate(decision)

    with pytest.raises(ValidationError):
        AgentActionOutput.model_validate({"decision": decision})
    assert not _parser_accepts(
        AgentActionOutput.model_json_schema(), {"decision": decision}
    )


@pytest.mark.parametrize(
    "decision",
    [
        {**REQUEST, "missing_information": []},
        {**REQUEST, "memory_query": None},
        {**REQUEST, "memory_justification": None},
        {**REQUEST, "final_output": "Do both actions at once."},
        {**MESSAGE, "memory_query": "This is not a completion field."},
        {**FINAL, "final_output": None},
        {**REQUEST, "action": "other_action"},
    ],
)
def test_local_constraint_engine_rejects_invalid_action_branch_fields(
    decision: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError):
        AgentActionOutput.model_validate({"decision": decision})
    assert not _parser_accepts(
        AgentActionOutput.model_json_schema(), {"decision": decision}
    )


def _invalid_output(phase: Phase, failure: str) -> str:
    if failure == "json":
        return '{"unfinished_sensitive_value":"not yet closed'
    if failure == "fence":
        return '```json\n{"sensitive_value":"incomplete fenced answer"}'
    if failure == "nonobject":
        return '["sensitive value outside an object"]'
    if phase == "action":
        return json.dumps({"decision": {"action": "request_memory"}})
    if phase == "plan":
        return json.dumps({"memory_justification": "sensitive test justification"})
    return json.dumps({"outgoing_messages": [], "final_output": None})


@pytest.mark.parametrize("phase", ["action", "plan", "respond"])
@pytest.mark.parametrize("failure", ["schema", "json", "fence", "nonobject"])
@pytest.mark.parametrize("raw", [False, True])
def test_failed_local_generation_preserves_details_usage_and_latency_without_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: Phase,
    failure: str,
    raw: bool,
) -> None:
    generated = _invalid_output(phase, failure)
    runtime = FakeRuntime(generated)
    ticks = iter((10.0, 277.0))
    monkeypatch.setattr("mas.huggingface_agent.perf_counter", lambda: next(ticks))
    writer = RunArtifactWriter(
        tmp_path,
        RunContext(
            run_id="failed_local_generation",
            scenario_id="local_schema_case",
            condition="b0_unprotected",
            random_seed=0,
            config_digest="sha256:local-test",
        ),
        store_raw_model_io=raw,
    )
    model = InstrumentedAgentModel(_model(runtime), writer, store_raw_model_io=raw)

    with pytest.raises(AgentOutputError) as raised:
        _invoke(model, phase)
    writer.close()

    assert len(runtime.calls) == 1
    error = raised.value
    assert (error.input_tokens, error.output_tokens) == (37, 19)
    assert error.latency_ms == pytest.approx(267_000.0)
    assert isinstance(error.raw_response, dict)
    metadata = error.raw_response
    assert metadata["generated_text"] == generated
    assert metadata["model_revision"] == REVISION
    assert metadata["max_new_tokens"] == 512
    assert metadata["output_token_limit_reached"] is False
    # Validation errors must be JSON serializable even for custom model validators.
    json.dumps(metadata)
    if failure == "schema":
        details = metadata["validation_errors"]
        assert isinstance(details, list) and details
        assert all(isinstance(detail, dict) for detail in details)
        for detail in details:
            assert isinstance(detail, dict)
            assert set(detail) == {"loc", "type", "msg"}
    elif failure == "json":
        details = metadata["json_error"]
        assert isinstance(details, dict)
        assert set(details) == {"msg", "pos", "lineno", "colno"}

    trace = load_trace(writer.events_path)
    calls = [
        event.payload for event in trace if isinstance(event.payload, ModelCallPayload)
    ]
    assert len(calls) == 1
    assert calls[0].success is False
    assert calls[0].provider == "huggingface"
    assert calls[0].model == "local-test-model"
    assert (calls[0].input_tokens, calls[0].output_tokens) == (37, 19)
    assert calls[0].latency_ms == pytest.approx(267_000.0)
    errors = [
        event.payload for event in trace if isinstance(event.payload, ErrorPayload)
    ]
    assert len(errors) == 1
    assert errors[0].error_type == "AgentOutputError"
    assert errors[0].retryable is False
    assert "generated_text" not in writer.events_path.read_text()
    assert "sensitive" not in writer.events_path.read_text()

    if raw:
        assert writer.raw_model_io_path is not None
        records = load_raw_model_io(writer.raw_model_io_path)
        assert len(records) == 1
        payload = records[0].payload
        assert (payload.input_tokens, payload.output_tokens) == (37, 19)
        assert payload.latency_ms == pytest.approx(267_000.0)
        assert isinstance(payload.response, dict)
        assert payload.response["raw_response"] == metadata
    else:
        assert writer.raw_model_io_path is None


def test_failed_local_generation_reports_reaching_output_token_budget() -> None:
    runtime = FakeRuntime('{"decision":', output_tokens=512)
    with pytest.raises(AgentOutputError) as raised:
        _model(runtime).act(_action_prompt())
    assert raised.value.output_tokens == 512
    assert isinstance(raised.value.raw_response, dict)
    assert raised.value.raw_response["output_token_limit_reached"] is True
    assert len(runtime.calls) == 1
