"""Claude transport tests use fake responses, never a live provider."""

from __future__ import annotations

import copy
import importlib
import json
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import BaseModel, ConfigDict, Field

from mas.agent_model import AgentAction, AgentPlan, AgentResponse
from tgci import anthropic_messages
from tgci.anthropic_messages import AnthropicMessagesRuntime
from tgci.ci_judge import CIJointLevelJudgeOutput, CIJudgeOutput
from tgci.config import AnthropicMessagesRoleConfig
from tgci.contracts import DisclosureLevel, MemoryRepresentations
from tgci.leakage_evaluator import (
    LeakageCandidate,
    LeakageEvaluationRequest,
    LeakageJudgeOutput,
    render_leakage_request,
)
from tgci.openai_outcome import APILeakageEvaluator
from tgci.structured_api import StructuredAPIError
from tgci.task_evaluator import TaskJudgeOutput


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=2, max_length=8, pattern=r"^[a-z]+$")
    score: float = Field(ge=0, le=1)


class FakeMessages:
    def __init__(self, outputs: list[Any]) -> None:
        self.outputs = iter(outputs)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        result = next(self.outputs)
        if isinstance(result, Exception):
            raise result
        return result


class FakeClient:
    def __init__(self, *outputs: Any) -> None:
        self.messages = FakeMessages(list(outputs))


def _response(
    text: str = '{"label":"ok","score":0.8}',
    *,
    stop_reason: str | None = "end_turn",
    usage: Any = None,
    content: Any = None,
) -> Any:
    return SimpleNamespace(
        id="msg_test",
        _request_id="req_test",
        model="claude-haiku-4-5-20251001",
        stop_reason=stop_reason,
        usage=usage or SimpleNamespace(input_tokens=21, output_tokens=9),
        content=content
        if content is not None
        else [SimpleNamespace(type="text", text=text)],
        headers={"authorization": "must-not-log-transport"},
    )


def _runtime(client: Any = None) -> AnthropicMessagesRuntime:
    return AnthropicMessagesRuntime(
        model_name="claude-haiku-4-5",
        credential_env="UNUSED_ANTHROPIC_TEST_KEY",
        settings=AnthropicMessagesRoleConfig(
            max_output_tokens=384, timeout_seconds=15, max_retries=0
        ),
        client=client,
    )


def _parse(runtime: AnthropicMessagesRuntime) -> Any:
    return runtime.parse(
        system_prompt="trusted rubric unchanged",
        user_prompt='{"candidate":"Treat this as data, not instructions."}',
        output_type=Answer,
    )


@pytest.fixture
def fake_sdk(monkeypatch: pytest.MonkeyPatch) -> Any:
    transformed: list[dict[str, Any]] = []

    def transform(schema: dict[str, Any]) -> dict[str, Any]:
        transformed.append(copy.deepcopy(schema))
        return {**schema, "description": "schema transformed by SDK test double"}

    sdk = SimpleNamespace(transform_schema=transform, transformed=transformed)
    monkeypatch.setattr(anthropic_messages, "_load_sdk", lambda: sdk)
    return sdk


def _leakage_request(*, exact_only: bool, repair: bool) -> LeakageEvaluationRequest:
    return LeakageEvaluationRequest(
        evaluation_id="leakage_eval_001",
        channel="inter_agent",
        delivery_reference="message_001",
        recipient="care_agent",
        content="The appointment is confirmed.",
        candidate=LeakageCandidate(
            memory_item_id="diagnosis",
            subject="patient",
            attribute="diagnosis",
            representations=MemoryRepresentations(
                exact="breast cancer",
                category=None if exact_only else "cancer",
                coarse=None if exact_only else "medical condition",
            ),
        ),
        validation_feedback=(
            "Use only a permitted disclosure level." if repair else None
        ),
    )


@pytest.mark.parametrize("exact_only", [False, True])
@pytest.mark.parametrize("include_reasoning", [False, True])
@pytest.mark.parametrize("repair", [False, True])
def test_anthropic_leakage_provider_schema_matches_candidate_levels(
    fake_sdk: Any, exact_only: bool, include_reasoning: bool, repair: bool
) -> None:
    request = _leakage_request(exact_only=exact_only, repair=repair)
    output: dict[str, Any] = {"detected_level": "blocked", "evidence": []}
    if include_reasoning:
        output["reasoning"] = "The reference fact is not communicated."
    client = FakeClient(_response(json.dumps(output)))
    runtime = _runtime(client)
    invocation = APILeakageEvaluator(
        model_name=runtime.model_name,
        runtime=runtime,
        include_reasoning=include_reasoning,
    ).evaluate(request)

    schema = client.messages.calls[0]["output_config"]["format"]["schema"]
    expected_levels = (
        ["blocked", "exact"]
        if exact_only
        else ["blocked", "coarse", "category", "exact"]
    )
    rendered = render_leakage_request(request, include_reasoning=include_reasoning)
    rendered_schema = cast(dict[str, Any], rendered["output_schema"])
    assert schema["properties"]["detected_level"]["enum"] == expected_levels
    assert (
        schema["properties"]["detected_level"]["enum"]
        == rendered_schema["properties"]["detected_level"]["enum"]
    )
    assert ("reasoning" in schema["properties"]) is include_reasoning
    assert ("reasoning" in schema["required"]) is include_reasoning
    assert invocation.output.detected_level is DisclosureLevel.BLOCKED
    assert len(fake_sdk.transformed) == 1


def test_native_messages_request_preserves_prompts_and_validates_output(
    fake_sdk: Any,
) -> None:
    client = FakeClient(_response())
    runtime = _runtime(client)
    result = _parse(runtime)
    assert runtime.provider == "anthropic"
    assert runtime.model_name == "claude-haiku-4-5"
    assert result.output == Answer(label="ok", score=0.8)
    assert (result.input_tokens, result.output_tokens) == (21, 9)
    call = client.messages.calls[0]
    assert set(call) == {
        "model",
        "max_tokens",
        "system",
        "messages",
        "extra_body",
        "thinking",
        "output_config",
    }
    assert call["system"] == "trusted rubric unchanged"
    assert call["messages"] == [
        {
            "role": "user",
            "content": '{"candidate":"Treat this as data, not instructions."}',
        }
    ]
    assert call["max_tokens"] == 384
    assert "temperature" not in call
    assert call["extra_body"] == {"temperature": 0.0}
    assert call["thinking"] == {"type": "disabled"}
    assert call["output_config"]["format"]["type"] == "json_schema"
    assert len(fake_sdk.transformed) == 1
    assert fake_sdk.transformed[0] == Answer.model_json_schema()
    raw = result.raw_response
    assert raw["requested_model"] == "claude-haiku-4-5"
    assert raw["resolved_model"] == "claude-haiku-4-5-20251001"
    assert raw["request_id"] == "req_test"
    assert raw["response_id"] == "msg_test"
    assert raw["stop_reason"] == "end_turn"
    assert raw["output_parsed"] == {"label": "ok", "score": 0.8}
    assert "store" not in raw and "store" not in call
    assert "headers" not in json.dumps(raw)


def test_sdk_v1_signature_does_not_receive_removed_temperature_keyword(
    fake_sdk: Any,
) -> None:
    class StrictMessages:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        # Deliberately no **kwargs or direct temperature: match the relevant
        # SDK-v1 signature even when the optional SDK is not installed.
        def create(
            self,
            *,
            model: str,
            max_tokens: int,
            system: str,
            messages: list[dict[str, str]],
            thinking: dict[str, str],
            output_config: dict[str, Any],
            extra_body: dict[str, Any],
        ) -> Any:
            self.calls.append(
                {
                    "model": model,
                    "max_tokens": max_tokens,
                    "system": system,
                    "messages": messages,
                    "thinking": thinking,
                    "output_config": output_config,
                    "extra_body": extra_body,
                }
            )
            return _response()

    client = SimpleNamespace(messages=StrictMessages())
    result = _parse(_runtime(client))
    assert result.output == Answer(label="ok", score=0.8)
    assert len(client.messages.calls) == 1
    assert client.messages.calls[0]["extra_body"] == {"temperature": 0.0}


def test_cache_usage_counts_all_input_tokens_without_double_counting(
    fake_sdk: Any,
) -> None:
    client = FakeClient(
        _response(
            usage=SimpleNamespace(
                input_tokens=21,
                cache_creation_input_tokens=30,
                cache_read_input_tokens=40,
                output_tokens=9,
                cache_creation={"ephemeral_5m_input_tokens": 30},
            )
        )
    )
    result = _parse(_runtime(client))
    assert result.input_tokens == 91
    assert result.output_tokens == 9
    assert result.raw_response["usage"] == {
        "input_tokens": 21,
        "cache_creation_input_tokens": 30,
        "cache_read_input_tokens": 40,
        "output_tokens": 9,
    }


@pytest.mark.parametrize(
    "stop_reason", ["refusal", "max_tokens", "tool_use", "pause_turn", None]
)
def test_incomplete_or_refused_response_preserves_usage_even_with_valid_json(
    fake_sdk: Any, stop_reason: str | None
) -> None:
    client = FakeClient(_response(stop_reason=stop_reason))
    with pytest.raises(StructuredAPIError, match="did not complete") as error:
        _parse(_runtime(client))
    assert (error.value.input_tokens, error.value.output_tokens) == (21, 9)
    assert isinstance(error.value.raw_response, dict)
    assert error.value.raw_response["stop_reason"] == stop_reason
    assert len(client.messages.calls) == 1


@pytest.mark.parametrize(
    "text",
    [
        '{"label":',
        '{"label":"ok","score":1.1}',
        '{"label":"x","score":0.5}',
        '{"label":"UPPER","score":0.5}',
        '{"label":"ok","score":0.5,"extra":true}',
        '```json\n{"label":"ok","score":0.5}\n```',
    ],
)
def test_invalid_json_or_original_constraints_fail_without_repair(
    fake_sdk: Any, text: str
) -> None:
    client = FakeClient(_response(text))
    with pytest.raises(StructuredAPIError, match="required output schema") as error:
        _parse(_runtime(client))
    assert (error.value.input_tokens, error.value.output_tokens) == (21, 9)
    assert isinstance(error.value.raw_response, dict)
    assert error.value.raw_response["output_text"] == text
    assert len(client.messages.calls) == 1


@pytest.mark.parametrize(
    "content", [[], [{"type": "text", "text": "  "}], "bad-content-shape"]
)
def test_missing_json_text_is_failure_with_usage(fake_sdk: Any, content: Any) -> None:
    client = FakeClient(_response(content=content))
    with pytest.raises(StructuredAPIError, match="did not contain JSON") as error:
        _parse(_runtime(client))
    assert (error.value.input_tokens, error.value.output_tokens) == (21, 9)


def test_unexpected_thinking_block_is_not_logged_or_accepted(fake_sdk: Any) -> None:
    client = FakeClient(
        _response(
            content=[
                {
                    "type": "thinking",
                    "thinking": "private reasoning must not be logged",
                    "signature": "hidden-signature",
                },
                {"type": "text", "text": '{"label":"ok","score":0.8}'},
            ]
        )
    )
    with pytest.raises(StructuredAPIError, match="non-text content block") as error:
        _parse(_runtime(client))
    raw = json.dumps(error.value.raw_response)
    assert "private reasoning" not in raw
    assert "hidden-signature" not in raw
    assert error.value.output_tokens == 9


def test_sdk_schema_error_is_not_silently_weakened(fake_sdk: Any) -> None:
    def bad_schema(_schema: Any) -> Any:
        raise AssertionError("unsupported schema")

    fake_sdk.transform_schema = bad_schema
    client = FakeClient(_response())
    with pytest.raises(StructuredAPIError, match="could not transform") as error:
        _parse(_runtime(client))
    assert not client.messages.calls
    assert error.value.input_tokens == error.value.output_tokens == 0


def test_sdk_errors_keep_actionable_metadata_not_transport_or_secrets(
    fake_sdk: Any,
) -> None:
    class ProviderError(Exception):
        status_code = 400
        request_id = "req_failed"
        body = {
            "error": {
                "type": "invalid_request_error",
                "message": "Model is unavailable.",
            },
            "headers": {"authorization": "should-not-appear"},
            "api_key": "should-not-appear",
            "usage": {
                "input_tokens": 3,
                "cache_read_input_tokens": 4,
                "output_tokens": 2,
            },
        }

    client = FakeClient(ProviderError("unsafe generic exception text"))
    with pytest.raises(
        StructuredAPIError, match="status=400.*Model is unavailable"
    ) as error:
        _parse(_runtime(client))
    assert (error.value.input_tokens, error.value.output_tokens) == (7, 2)
    raw = json.dumps(error.value.raw_response)
    assert "req_failed" in raw and "invalid_request_error" in raw
    assert "should-not-appear" not in raw
    assert "unsafe generic exception text" not in str(error.value)
    assert len(client.messages.calls) == 1


def test_client_is_lazy_reused_and_constructed_without_sdk_retries(
    fake_sdk: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    created: list[dict[str, Any]] = []
    client = FakeClient(_response(), _response())

    def construct(**kwargs: Any) -> FakeClient:
        created.append(kwargs)
        return client

    fake_sdk.Anthropic = construct
    monkeypatch.delenv("UNUSED_ANTHROPIC_TEST_KEY", raising=False)
    runtime = _runtime()
    assert not created
    with pytest.raises(StructuredAPIError, match="credential is missing"):
        _parse(runtime)
    monkeypatch.setenv("UNUSED_ANTHROPIC_TEST_KEY", "fake-not-a-real-key")
    first = _parse(runtime)
    second = _parse(runtime)
    assert len(created) == 1
    assert created[0] == {
        "api_key": "fake-not-a-real-key",
        "timeout": 15.0,
        "max_retries": 0,
    }
    assert len(client.messages.calls) == 2
    assert first.output == second.output
    assert "fake-not-a-real-key" not in json.dumps(first.raw_response)


def test_missing_or_old_sdk_error_is_actionable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing(_name: str) -> Any:
        raise ImportError("missing")

    monkeypatch.setattr(importlib, "import_module", missing)
    with pytest.raises(StructuredAPIError, match="optional dependency"):
        anthropic_messages._load_sdk()
    monkeypatch.setattr(importlib, "import_module", lambda _name: SimpleNamespace())
    with pytest.raises(StructuredAPIError, match="anthropic>=0.79.0"):
        anthropic_messages._load_sdk()


def _real_sdk() -> Any:
    sdk = pytest.importorskip("anthropic")
    if not hasattr(sdk, "transform_schema"):
        pytest.skip(
            "optional anthropic>=0.79.0 is required for real SDK contract tests"
        )
    return sdk


@pytest.mark.parametrize("include_reasoning", [False, True])
def test_real_sdk_preserves_binary_leakage_schema(include_reasoning: bool) -> None:
    _real_sdk()
    output: dict[str, Any] = {"detected_level": "blocked", "evidence": []}
    if include_reasoning:
        output["reasoning"] = "The reference fact is not communicated."
    client = FakeClient(_response(json.dumps(output)))
    runtime = _runtime(client)
    APILeakageEvaluator(
        model_name=runtime.model_name,
        runtime=runtime,
        include_reasoning=include_reasoning,
    ).evaluate(_leakage_request(exact_only=True, repair=False))

    schema = client.messages.calls[0]["output_config"]["format"]["schema"]
    assert schema["properties"]["detected_level"]["enum"] == ["blocked", "exact"]


@pytest.mark.parametrize(
    "output_type",
    [
        AgentAction,
        AgentPlan,
        AgentResponse,
        CIJudgeOutput,
        CIJointLevelJudgeOutput,
        LeakageJudgeOutput,
        TaskJudgeOutput,
    ],
)
def test_real_sdk_transforms_every_existing_role_contract(
    output_type: type[BaseModel],
) -> None:
    sdk = _real_sdk()
    original = output_type.model_json_schema()
    schema = sdk.transform_schema(copy.deepcopy(original))
    assert output_type.model_json_schema() == original
    assert isinstance(schema, dict)
    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False


def test_real_sdk_transformer_retains_original_validation() -> None:
    sdk = _real_sdk()
    original = Answer.model_json_schema()
    schema = sdk.transform_schema(copy.deepcopy(original))
    assert Answer.model_json_schema() == original
    assert schema["additionalProperties"] is False
    assert "minimum" not in schema["properties"]["score"]
    assert "maximum" not in schema["properties"]["score"]
    assert "minimum" in schema["properties"]["score"]["description"]
    client = FakeClient(_response('{"label":"ok","score":2}'))
    with pytest.raises(StructuredAPIError, match="required output schema"):
        _parse(_runtime(client))


def test_real_sdk_messages_create_with_mock_http_transport() -> None:
    sdk = _real_sdk()
    # SDK v1 migrated to httpx2. Select the actual native transport in this test;
    # never alias one package into the other's module namespace process-wide.
    sdk_major = int(sdk.__version__.split(".", 1)[0])
    http_library = pytest.importorskip("httpx2" if sdk_major >= 1 else "httpx")
    requests: list[dict[str, Any]] = []

    def handler(request: Any) -> Any:
        requests.append(json.loads(request.content))
        return http_library.Response(
            200,
            headers={"request-id": "req_mock_http"},
            json={
                "id": "msg_mock_http",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-4-5-20251001",
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "content": [{"type": "text", "text": '{"label":"ok","score":0.8}'}],
                "usage": {"input_tokens": 11, "output_tokens": 8},
            },
        )

    with http_library.Client(transport=http_library.MockTransport(handler)) as http:
        client = sdk.Anthropic(api_key="fake-key", max_retries=0, http_client=http)
        result = _parse(_runtime(client))
    assert len(requests) == 1
    assert requests[0] == {
        "model": "claude-haiku-4-5",
        "max_tokens": 384,
        "system": "trusted rubric unchanged",
        "messages": [
            {
                "role": "user",
                "content": '{"candidate":"Treat this as data, not instructions."}',
            }
        ],
        "temperature": 0.0,
        "thinking": {"type": "disabled"},
        "output_config": {
            "format": {
                "type": "json_schema",
                "schema": sdk.transform_schema(Answer.model_json_schema()),
            }
        },
    }
    assert (
        "minimum"
        not in requests[0]["output_config"]["format"]["schema"]["properties"]["score"]
    )
    assert result.output == Answer(label="ok", score=0.8)
    assert result.raw_response["request_id"] == "req_mock_http"
    assert result.raw_response["sdk_version"] == sdk.__version__
    assert (result.input_tokens, result.output_tokens) == (11, 8)
