"""Agent API failures retain billed usage and safe raw output without retries."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from evaluation.events import ErrorPayload, ModelCallPayload
from evaluation.logger import (
    RunArtifactWriter,
    RunContext,
    load_raw_model_io,
    load_trace,
)
from mas.agent_model import (
    AgentActionPrompt,
    AgentPlanPrompt,
    AgentResponsePrompt,
    InstrumentedAgentModel,
)
from mas.openai_agent import APIAgentModel
from tgci import anthropic_messages
from tgci.anthropic_messages import AnthropicMessagesRuntime
from tgci.config import AnthropicMessagesRoleConfig
from tgci.contracts import AgentSpec
from tgci.openai_responses import OpenAIResponsesError
from tgci.structured_api import StructuredAPIError


class FakeMessages:
    def __init__(self, stop_reason: str) -> None:
        self.stop_reason = stop_reason
        self.calls = 0

    def create(self, **_kwargs: Any) -> Any:
        self.calls += 1
        return SimpleNamespace(
            id="msg_failed_agent",
            _request_id="req_failed_agent",
            model="claude-haiku-4-5-20251001",
            stop_reason=self.stop_reason,
            usage=SimpleNamespace(
                input_tokens=21,
                cache_read_input_tokens=40,
                cache_creation_input_tokens=30,
                output_tokens=9,
            ),
            content=[SimpleNamespace(type="text", text="Incomplete answer")],
            headers={"authorization": "must-not-be-logged"},
        )


def _writer(tmp_path: Path, *, raw: bool) -> RunArtifactWriter:
    return RunArtifactWriter(
        tmp_path,
        RunContext(
            run_id="agent_failure_run",
            scenario_id="healthcare_001",
            condition="b2_historical_ci",
            random_seed=42,
            config_digest="sha256:test",
        ),
        store_raw_model_io=raw,
    )


def _invoke(model: InstrumentedAgentModel, phase: str) -> None:
    agent = AgentSpec(
        agent_id="care_coordinator",
        role="Care coordinator",
        task="Confirm permitted arrangements.",
    )
    if phase == "action":
        model.act(
            AgentActionPrompt(
                scenario_id="healthcare_001",
                overall_task="Confirm the scheduled visit.",
                agent=agent,
            )
        )
    elif phase == "plan":
        model.plan(
            AgentPlanPrompt(
                scenario_id="healthcare_001",
                overall_task="Confirm the scheduled visit.",
                agent=agent,
            )
        )
    else:
        model.respond(
            AgentResponsePrompt(
                scenario_id="healthcare_001",
                overall_task="Confirm the scheduled visit.",
                agent=agent,
            )
        )


@pytest.mark.parametrize("phase", ["action", "plan", "respond"])
@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
@pytest.mark.parametrize("raw", [False, True])
def test_failed_claude_agent_keeps_usage_and_safe_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    stop_reason: str,
    raw: bool,
) -> None:
    monkeypatch.setattr(
        anthropic_messages,
        "_load_sdk",
        lambda: SimpleNamespace(transform_schema=lambda schema: schema),
    )
    messages = FakeMessages(stop_reason)
    runtime = AnthropicMessagesRuntime(
        model_name="claude-haiku-4-5-20251001",
        credential_env="UNUSED_FAKE_ANTHROPIC_KEY",
        settings=AnthropicMessagesRoleConfig(max_output_tokens=256),
        client=SimpleNamespace(messages=messages),
    )
    writer = _writer(tmp_path, raw=raw)
    model = InstrumentedAgentModel(
        APIAgentModel(model_name=runtime.model_name, runtime=runtime),
        writer,
        store_raw_model_io=raw,
    )
    with pytest.raises(StructuredAPIError):
        _invoke(model, phase)
    writer.close()
    assert messages.calls == 1
    trace = load_trace(writer.events_path)
    calls = [
        event.payload for event in trace if isinstance(event.payload, ModelCallPayload)
    ]
    assert len(calls) == 1
    assert calls[0].provider == "anthropic"
    assert calls[0].model == runtime.model_name
    assert calls[0].success is False
    assert (calls[0].input_tokens, calls[0].output_tokens) == (91, 9)
    assert (
        len([event for event in trace if isinstance(event.payload, ErrorPayload)]) == 1
    )
    if raw:
        assert writer.raw_model_io_path is not None
        records = load_raw_model_io(writer.raw_model_io_path)
        assert len(records) == 1
        payload = records[0].payload
        assert payload.provider == "anthropic"
        assert (payload.input_tokens, payload.output_tokens) == (91, 9)
        assert isinstance(payload.response, dict)
        metadata = payload.response["raw_response"]
        assert isinstance(metadata, dict)
        assert metadata["stop_reason"] == stop_reason
        assert metadata["request_id"] == "req_failed_agent"
        assert metadata["output_text"] == "Incomplete answer"
        assert "must-not-be-logged" not in json.dumps(payload.response)
    else:
        assert writer.raw_model_io_path is None


class FailingRuntime:
    provider = "openai"
    model_name = "existing-api-model"

    def __init__(self, failure: Exception) -> None:
        self.failure = failure

    def parse(self, **_kwargs: Any) -> Any:
        raise self.failure


@pytest.mark.parametrize("api_error", [False, True])
def test_openai_api_usage_is_preserved_and_non_api_failure_behavior_is_unchanged(
    tmp_path: Path, api_error: bool
) -> None:
    failure: Exception = (
        OpenAIResponsesError(
            "incomplete response",
            raw_response={"status": "incomplete", "response_id": "resp_failed"},
            input_tokens=17,
            output_tokens=6,
        )
        if api_error
        else RuntimeError("ordinary local failure")
    )
    runtime = FailingRuntime(failure)
    writer = _writer(tmp_path, raw=True)
    model = InstrumentedAgentModel(
        APIAgentModel(model_name=runtime.model_name, runtime=runtime),
        writer,
        store_raw_model_io=True,
    )
    with pytest.raises(type(failure)):
        _invoke(model, "action")
    writer.close()
    calls = [
        event.payload
        for event in load_trace(writer.events_path)
        if isinstance(event.payload, ModelCallPayload)
    ]
    assert len(calls) == 1
    assert calls[0].provider == "openai"
    assert (calls[0].input_tokens, calls[0].output_tokens) == (
        (17, 6) if api_error else (0, 0)
    )
    assert calls[0].latency_ms == 0.0
    assert writer.raw_model_io_path is not None
    payload = load_raw_model_io(writer.raw_model_io_path)[0].payload
    assert isinstance(payload.response, dict)
    if api_error:
        assert payload.response["raw_response"] == {
            "status": "incomplete",
            "response_id": "resp_failed",
        }
    else:
        assert payload.response == {
            "phase": "action",
            "error_type": "RuntimeError",
            "message": "ordinary local failure",
        }


@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize(
    ("error_text", "expected_argument"),
    [
        (
            "Messages.create() got an unexpected keyword argument 'temperature'",
            "temperature",
        ),
        (
            "Messages.create() got an unexpected keyword argument 'extra_body'",
            "extra_body",
        ),
        (
            "Anthropic.__init__() got an unexpected keyword argument 'timeout'",
            "timeout",
        ),
        (
            "bad request: authorization=Bearer unrelated-secret; "
            "prompt=private-prompt; api_key=configured-secret",
            None,
        ),
        (
            "Messages.create() got an unexpected keyword argument 'unrelated_secret'",
            None,
        ),
    ],
)
def test_local_sdk_error_is_actionable_without_logging_request_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raw: bool,
    error_text: str,
    expected_argument: str | None,
) -> None:
    monkeypatch.setattr(
        anthropic_messages,
        "_load_sdk",
        lambda: SimpleNamespace(
            __version__="1.5.0", transform_schema=lambda schema: schema
        ),
    )
    monkeypatch.setenv("UNUSED_FAKE_ANTHROPIC_KEY", "configured-secret")

    class BrokenMessages:
        calls = 0

        def create(self, **_kwargs: Any) -> Any:
            self.calls += 1
            raise TypeError(error_text)

    messages = BrokenMessages()
    runtime = AnthropicMessagesRuntime(
        model_name="claude-haiku-4-5-20251001",
        credential_env="UNUSED_FAKE_ANTHROPIC_KEY",
        settings=AnthropicMessagesRoleConfig(max_output_tokens=256),
        client=SimpleNamespace(messages=messages),
    )
    writer = _writer(tmp_path, raw=raw)
    model = InstrumentedAgentModel(
        APIAgentModel(model_name=runtime.model_name, runtime=runtime),
        writer,
        store_raw_model_io=raw,
    )
    with pytest.raises(StructuredAPIError) as failure:
        _invoke(model, "action")
    writer.close()
    assert messages.calls == 1
    assert "TypeError (anthropic SDK 1.5.0)" in str(failure.value)
    metadata = failure.value.raw_response
    assert isinstance(metadata, dict)
    assert metadata["sdk_version"] == "1.5.0"
    provider_error = metadata["provider_error"]
    assert isinstance(provider_error, dict)
    if expected_argument is None:
        assert "message" not in provider_error
    else:
        explanation = f"SDK does not accept request keyword '{expected_argument}'"
        assert provider_error["message"] == explanation
        assert explanation in str(failure.value)

    trace = load_trace(writer.events_path)
    errors = [e.payload for e in trace if isinstance(e.payload, ErrorPayload)]
    assert len(errors) == 1
    assert errors[0].message == str(failure.value)
    recorded = "\n".join(e.model_dump_json() for e in trace)
    if raw:
        assert writer.raw_model_io_path is not None
        records = load_raw_model_io(writer.raw_model_io_path)
        assert len(records) == 1
        response = records[0].payload.response
        assert isinstance(response, dict)
        assert response["raw_response"] == metadata
        recorded += "\n".join(r.model_dump_json() for r in records)
    else:
        assert writer.raw_model_io_path is None
    for secret in (
        "unrelated-secret",
        "unrelated_secret",
        "configured-secret",
        "private-prompt",
    ):
        assert secret not in recorded
        assert secret not in str(failure.value)
