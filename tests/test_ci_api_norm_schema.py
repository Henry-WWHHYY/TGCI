"""Both native CI API schemas enforce supplied norms and exact/block outputs."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from tgci.ci_judge import (
    CIJointLevelJudgePrompt,
    CIJudgeOutputError,
    CIJudgePrompt,
    render_ci_joint_level_request,
    render_ci_request,
)
from tgci.contracts import AgentSpec, AtomicFlow, CINorm, DisclosureCandidate
from tgci.openai_judge import APICIJudge
from tgci.structured_api import StructuredParsedResponse


class RecordingRuntime:
    """Capture the real adapter's output type without constructing an API client."""

    model_name = "test-model"

    def __init__(self, provider: str, *, invalid_norm: bool = False) -> None:
        self.provider = provider
        self.invalid_norm = invalid_norm
        self.calls: list[dict[str, Any]] = []

    def parse[OutputT: BaseModel](
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        output_type: type[OutputT],
    ) -> StructuredParsedResponse[OutputT]:
        request = json.loads(user_prompt)
        context = request["context"]
        norm_ids = [
            norm["norm_id"]
            for norm in context["flow"]["transmission_principle"]["applicable_norms"]
        ]
        output = {
            "reason_codes": ["task_necessary"],
            "applied_norm_ids": (
                ["edge_transmission_principle"] if self.invalid_norm else norm_ids
            ),
        }
        output.update(
            {"maximum_admissible_level": "exact"}
            if "candidates" in context
            else {"admissible": True}
        )
        if "reasoning" in output_type.model_fields:
            output["reasoning"] = "Appropriate for the assigned coordination task."
        self.calls.append(
            {"system_prompt": system_prompt, "request": request, "type": output_type}
        )
        return StructuredParsedResponse(
            output=output_type.model_validate(output),
            input_tokens=19,
            output_tokens=7,
            raw_response={"provider": self.provider, "output_parsed": output},
        )


def _prompt(norm_ids: tuple[str, ...], *, joint: bool) -> Any:
    binary = CIJudgePrompt(
        evaluation_id="test_eval",
        condition="tgci",
        edge_index=0,
        graph_version=0,
        disclosure_revision=0,
        candidate=DisclosureCandidate(
            memory_item_id="visit",
            subject="patient",
            attribute="visit_reference",
            disclosure_level="exact",
            value="The visit reference is IU-319.",
        ),
        flow=AtomicFlow(
            subject="patient",
            sender="memory_service",
            recipient="coordinator",
            attribute="visit_reference",
            transmission_principle="Coordinate the recorded visit.",
        ),
        sender_role="protected memory service",
        recipient=AgentSpec(
            agent_id="coordinator",
            role="visit coordinator",
            task="Confirm the recorded visit reference.",
        ),
        norms=tuple(
            CINorm(norm_id=norm_id, source="policy", text="Coordinate the visit.")
            for norm_id in norm_ids
        ),
        disclosure_history=(),
    )
    if not joint:
        return binary
    return CIJointLevelJudgePrompt(
        **binary.model_dump(exclude={"candidate", "rubric_version"}),
        candidates=(binary.candidate,),
    )


def _native_schema(provider: str, output_type: type[BaseModel]) -> dict[str, Any]:
    if provider == "anthropic":
        sdk = pytest.importorskip("anthropic")
        return sdk.transform_schema(output_type.model_json_schema())
    pytest.importorskip("openai")
    from openai.lib._parsing._responses import type_to_text_format_param

    return type_to_text_format_param(output_type)["schema"]


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("reasoning", [False, True])
def test_native_ci_norm_enum_is_per_call_and_preserves_prompt(
    provider: str, joint: bool, reasoning: bool
) -> None:
    runtime = RecordingRuntime(provider)
    judge = APICIJudge(
        model_name=runtime.model_name, runtime=runtime, include_reasoning=reasoning
    )
    render = render_ci_joint_level_request if joint else render_ci_request
    invoke = judge.judge_levels if joint else judge.judge
    norm_sets = [("patient_coordination", "scheduling_scope"), ("another_policy",)]
    for norm_ids in norm_sets:
        prompt = _prompt(norm_ids, joint=joint)
        invocation = invoke(prompt)
        assert invocation.output.applied_norm_ids == norm_ids
        call = runtime.calls[-1]
        rendered = render(prompt, include_reasoning=reasoning)
        assert call["system_prompt"] == rendered["system_rubric"]
        assert call["request"] == {
            "context": rendered["context"],
            "output_schema": rendered["output_schema"],
        }

    for call, norm_ids in zip(runtime.calls, norm_sets, strict=True):
        output_type = call["type"]
        schema = _native_schema(provider, output_type)
        norm_schema = schema["properties"]["applied_norm_ids"]
        assert norm_schema["items"]["enum"] == list(norm_ids)
        assert norm_schema["minItems"] == 1
        assert ("reasoning" in schema["properties"]) is reasoning
        assert schema["additionalProperties"] is False
        assert output_type.model_config["frozen"] is True
        # The shared base and other calls must never acquire this call's IDs.
        base_schema = output_type.__bases__[0].model_json_schema()
        assert "enum" not in base_schema["properties"]["applied_norm_ids"]["items"]
        norm_schema["items"]["enum"].append("mutated_copy")
        assert output_type.model_json_schema()["properties"]["applied_norm_ids"][
            "items"
        ]["enum"] == list(norm_ids)
        if joint:
            assert schema["properties"]["maximum_admissible_level"]["enum"] == [
                "exact",
                "blocked",
            ]
            assert (
                schema["properties"]["maximum_admissible_level"]
                == base_schema["properties"]["maximum_admissible_level"]
            )


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("reasoning", [False, True])
@pytest.mark.parametrize("level", ["generalized", "category", "coarse"])
def test_joint_provider_output_type_rejects_intermediate_levels(
    provider: str, reasoning: bool, level: str
) -> None:
    runtime = RecordingRuntime(provider)
    judge = APICIJudge(
        model_name=runtime.model_name, runtime=runtime, include_reasoning=reasoning
    )
    invocation = judge.judge_levels(_prompt(("patient_coordination",), joint=True))
    output_type = runtime.calls[0]["type"]
    output = invocation.output.model_dump(exclude_none=True)

    for permitted in ("exact", "blocked"):
        assert (
            output_type.model_validate(
                {**output, "maximum_admissible_level": permitted}
            ).maximum_admissible_level.value
            == permitted
        )
    with pytest.raises(ValidationError, match="exact.*blocked"):
        output_type.model_validate({**output, "maximum_admissible_level": level})


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("reasoning", [False, True])
def test_unknown_norm_still_uses_existing_semantic_error_and_usage(
    provider: str, joint: bool, reasoning: bool
) -> None:
    runtime = RecordingRuntime(provider, invalid_norm=True)
    judge = APICIJudge(
        model_name=runtime.model_name, runtime=runtime, include_reasoning=reasoning
    )
    invoke = judge.judge_levels if joint else judge.judge
    with pytest.raises(CIJudgeOutputError, match="unknown norm IDs") as caught:
        invoke(_prompt(("patient_coordination",), joint=joint))
    error = caught.value
    assert (error.input_tokens, error.output_tokens) == (19, 7)
    assert error.latency_ms >= 0
    assert error.raw_response["provider"] == provider
    assert error.raw_response["output_parsed"]["applied_norm_ids"] == [
        "edge_transmission_principle"
    ]
