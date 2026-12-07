"""Action requirements survive both native API schema conversions, offline."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from mas.agent_model import AgentAction, AgentActionKind, AgentActionPrompt
from mas.huggingface_agent import AGENT_ACTION_SYSTEM_PROMPT
from mas.openai_agent import APIAgentModel, _AgentActionOutput
from tgci.contracts import AgentSpec
from tgci.structured_api import StructuredParsedResponse

REQUEST = {
    "action": "request_memory",
    "missing_information": ["confirmed collection day"],
    "memory_query": "What is the confirmed collection day?",
    "memory_justification": "Needed to confirm the assigned arrangement.",
}
MESSAGE = {"recipient": "next_agent", "content": "Collection is Tuesday."}
COMPLETIONS = [
    {"action": "complete", "outgoing_messages": [MESSAGE], "final_output": None},
    {
        "action": "complete",
        "outgoing_messages": [],
        "final_output": "Collection is Tuesday.",
    },
    {
        "action": "complete",
        "outgoing_messages": [MESSAGE],
        "final_output": "Collection is Tuesday.",
    },
]
VALID_ACTIONS = [REQUEST, *COMPLETIONS]
INVALID_ACTIONS = [
    {key: value for key, value in REQUEST.items() if key != missing}
    for missing in (
        "missing_information",
        "memory_query",
        "memory_justification",
    )
] + [
    {**REQUEST, "missing_information": []},
    {**REQUEST, "missing_information": None},
    {**REQUEST, "memory_query": None},
    {**REQUEST, "memory_justification": None},
    {**REQUEST, "action": "complete"},
    {**REQUEST, "action": "invented_action"},
    {**REQUEST, "outgoing_messages": [MESSAGE]},
    {**REQUEST, "final_output": "Unrequested completion."},
    {**COMPLETIONS[0], "memory_query": "Unexpected memory request"},
    {"action": "complete", "outgoing_messages": [], "final_output": None},
    {"action": "complete"},
]


class RecordingRuntime:
    model_name = "test-model"

    def __init__(self, provider: str, decision: dict[str, Any]) -> None:
        self.provider = provider
        self.decision = decision
        self.calls: list[dict[str, Any]] = []

    def parse[OutputT: BaseModel](
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        output_type: type[OutputT],
    ) -> StructuredParsedResponse[OutputT]:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "output_type": output_type,
            }
        )
        payload = {"decision": self.decision}
        return StructuredParsedResponse(
            output=output_type.model_validate(payload),
            input_tokens=19,
            output_tokens=11,
            raw_response={"output_parsed": payload},
        )


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("decision", VALID_ACTIONS)
def test_api_action_unwraps_without_changing_internal_action_or_raw_io(
    provider: str, decision: dict[str, Any]
) -> None:
    runtime = RecordingRuntime(provider, decision)
    model = APIAgentModel(model_name=runtime.model_name, runtime=runtime)
    invocation = model.act(
        AgentActionPrompt(
            scenario_id="scenario",
            overall_task="Confirm collection.",
            agent=AgentSpec(
                agent_id="service_agent",
                role="collection coordinator",
                task="Confirm the recorded collection arrangement.",
            ),
            allowed_recipients=("next_agent",),
            may_deliver_final=True,
        )
    )
    assert invocation.output == AgentAction.model_validate(decision)
    assert (invocation.input_tokens, invocation.output_tokens) == (19, 11)
    assert invocation.raw_response == {"output_parsed": {"decision": decision}}
    assert len(runtime.calls) == 1
    call = runtime.calls[0]
    assert call["system_prompt"] == AGENT_ACTION_SYSTEM_PROMPT
    assert "nonempty missing_information list" in call["system_prompt"]
    assert json.loads(call["user_prompt"])["output_schema"] == (
        call["output_type"].model_json_schema()
    )
    if invocation.output.action is AgentActionKind.REQUEST_MEMORY:
        assert invocation.output.outgoing_messages == ()
        assert invocation.output.final_output is None
    else:
        assert invocation.output.missing_information == ()
        assert invocation.output.memory_query is None
        assert invocation.output.memory_justification is None


@pytest.mark.parametrize("decision", INVALID_ACTIONS)
def test_api_action_model_rejects_incomplete_or_mixed_shapes(
    decision: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError):
        _AgentActionOutput.model_validate({"decision": decision})


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_native_action_schema_enforces_request_and_completion_requirements(
    provider: str,
) -> None:
    sdk = pytest.importorskip(provider)
    if provider == "openai":
        from openai.lib._pydantic import to_strict_json_schema

        schema = to_strict_json_schema(_AgentActionOutput)
    else:
        schema = sdk.transform_schema(_AgentActionOutput.model_json_schema())

    assert schema["type"] == "object" and "anyOf" not in schema
    assert schema["required"] == ["decision"]
    choices = schema["properties"]["decision"]["anyOf"]
    assert len(choices) == 3
    branches = [schema["$defs"][choice["$ref"].rsplit("/", 1)[1]] for choice in choices]
    request = branches[0]
    assert set(request["required"]) == set(REQUEST)
    assert request["properties"]["action"]["enum"] == ["request_memory"]
    assert request["properties"]["missing_information"]["minItems"] == 1
    assert request["properties"]["memory_query"]["type"] == "string"
    assert request["properties"]["memory_justification"]["type"] == "string"
    assert "outgoing_messages" not in request["properties"]
    assert "final_output" not in request["properties"]
    for complete in branches[1:]:
        assert complete["properties"]["action"]["enum"] == ["complete"]
        assert "memory_query" not in complete["properties"]
        assert "missing_information" not in complete["properties"]
    for branch in branches:
        assert set(branch["required"]) == set(branch["properties"])
        assert branch["additionalProperties"] is False

    # Check provider-visible JSON Schema itself, not just Python validators.
    jsonschema = pytest.importorskip("jsonschema")
    validator = jsonschema.Draft202012Validator(schema)
    for valid in VALID_ACTIONS:
        validator.validate({"decision": valid})
    for invalid in INVALID_ACTIONS:
        assert not validator.is_valid({"decision": invalid}), invalid
