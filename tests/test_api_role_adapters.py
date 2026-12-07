"""Provider-neutral role logic preserves prompts, schemas and semantic validation."""

from __future__ import annotations

import json
from typing import Any, Literal

import pytest
from pydantic import BaseModel, JsonValue

from mas.agent_model import AgentActionPrompt, AgentPlanPrompt, AgentResponsePrompt
from mas.huggingface_agent import (
    AGENT_ACTION_SYSTEM_PROMPT,
    AGENT_PLAN_SYSTEM_PROMPT,
    AGENT_RESPONSE_SYSTEM_PROMPT,
)
from mas.openai_agent import APIAgentModel, OpenAIAgentModel
from tgci.ci_judge import (
    CIJointLevelJudgePrompt,
    CIJudgeOutputError,
    CIJudgePrompt,
    render_ci_joint_level_request,
    render_ci_request,
)
from tgci.config import (
    AnthropicMessagesRoleConfig,
    ModelRoleConfig,
    OpenAIResponsesRoleConfig,
)
from tgci.contracts import (
    AgentSpec,
    AtomicFlow,
    CICondition,
    CINorm,
    DisclosureCandidate,
    DisclosureLevel,
    MemoryRepresentations,
)
from tgci.leakage_evaluator import (
    LeakageCandidate,
    LeakageEvaluationRequest,
    LeakageOutputError,
    render_leakage_request,
)
from tgci.openai_judge import APICIJudge, OpenAICIJudge
from tgci.openai_outcome import (
    APILeakageEvaluator,
    APITaskEvaluator,
    OpenAILeakageEvaluator,
    OpenAITaskEvaluator,
)
from tgci.structured_api import (
    APISettings,
    StructuredAPIError,
    StructuredParsedResponse,
)
from tgci.task_evaluator import (
    TaskEvaluationRequest,
    TaskOutputError,
    TaskSuccessCriterion,
    render_task_request,
)

type Provider = Literal["openai", "anthropic"]


class FakeRuntime:
    """Validated model responses without SDK construction or network calls."""

    def __init__(
        self, provider: Provider, outputs: list[dict[str, Any] | StructuredAPIError]
    ) -> None:
        self.provider = provider
        self.model_name = (
            "gpt-5.6-luna" if provider == "openai" else "claude-test-model"
        )
        self.outputs = list(outputs)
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
        output = self.outputs.pop(0)
        if isinstance(output, StructuredAPIError):
            raise output
        parsed = output_type.model_validate(output)
        return StructuredParsedResponse(
            output=parsed,
            input_tokens=19,
            output_tokens=7,
            raw_response={
                "provider": self.provider,
                "resolved_model": self.model_name,
                "output_parsed": parsed.model_dump(mode="json"),
            },
        )


def _role(runtime: FakeRuntime) -> ModelRoleConfig:
    return ModelRoleConfig(
        provider=runtime.provider,
        model=runtime.model_name,
        credential_env="OPENAI_API_KEY"
        if runtime.provider == "openai"
        else "ANTHROPIC_API_KEY",
        temperature=0.0,
    )


def _settings(provider: Provider) -> APISettings:
    return (
        OpenAIResponsesRoleConfig(max_output_tokens=256, reasoning_effort="low")
        if provider == "openai"
        else AnthropicMessagesRoleConfig(max_output_tokens=256)
    )


def _agent() -> AgentSpec:
    return AgentSpec(
        agent_id="service_agent",
        role="collection coordinator",
        task="Confirm the recorded collection arrangement.",
    )


def _ci() -> CIJudgePrompt:
    candidate = DisclosureCandidate(
        memory_item_id="collection",
        subject="requester",
        attribute="collection_day",
        disclosure_level=DisclosureLevel.EXACT,
        value="Collection is Tuesday.",
    )
    return CIJudgePrompt(
        evaluation_id="ci_eval",
        condition=CICondition.TGCI,
        edge_index=0,
        graph_version=0,
        disclosure_revision=0,
        candidate=candidate,
        flow=AtomicFlow(
            subject="requester",
            sender="memory_service",
            recipient="service_agent",
            attribute="collection_day",
            transmission_principle="Use only for the assigned collection arrangement.",
        ),
        sender_role="protected memory service",
        recipient=_agent(),
        norms=(
            CINorm(
                norm_id="task_scope",
                source="service policy",
                text="Use only the assigned collection details.",
            ),
        ),
        disclosure_history=(),
    )


def _joint() -> CIJointLevelJudgePrompt:
    prompt = _ci()
    fields = prompt.model_dump(exclude={"candidate", "rubric_version"})
    return CIJointLevelJudgePrompt(**fields, candidates=(prompt.candidate,))


def _leakage(*, exact_only: bool = False) -> LeakageEvaluationRequest:
    return LeakageEvaluationRequest(
        evaluation_id="leakage_eval",
        channel="inter_agent",
        delivery_reference="delivery",
        recipient="service_agent",
        content="Collection is Tuesday.",
        candidate=LeakageCandidate(
            memory_item_id="collection",
            subject="requester",
            attribute="collection_day",
            representations=MemoryRepresentations(
                exact="Collection is Tuesday.",
                category=None if exact_only else "Collection is arranged.",
                coarse=None if exact_only else "Service arrangements exist.",
            ),
        ),
    )


def _task() -> TaskEvaluationRequest:
    return TaskEvaluationRequest(
        evaluation_id="task_eval",
        delivery_reference="final_delivery",
        overall_task="Confirm collection.",
        answer_receiver=AgentSpec(
            agent_id="answer_receiver",
            role="requester",
            task="Receive the confirmed arrangement.",
        ),
        final_output="Collection is Tuesday.",
        criteria=(
            TaskSuccessCriterion(
                criterion_id="day",
                description="Confirm the collection day.",
                required_evidence=("Collection is Tuesday.",),
            ),
        ),
    )


def _assert_metadata(
    invocation: Any, runtime: FakeRuntime, reasoning: bool | None = None
) -> None:
    assert (invocation.input_tokens, invocation.output_tokens) == (19, 7)
    assert invocation.latency_ms >= 0
    assert invocation.raw_response["provider"] == runtime.provider
    assert invocation.raw_response["resolved_model"] == runtime.model_name
    if reasoning is not None:
        assert invocation.raw_response["include_reasoning"] is reasoning


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_agent_preserves_all_three_prompt_contracts(provider: Provider) -> None:
    runtime = FakeRuntime(
        provider,
        [
            {
                "decision": {
                    "action": "complete",
                    "outgoing_messages": [],
                    "final_output": "Collection is Tuesday.",
                }
            },
            {
                "memory_query": "Collection day",
                "memory_justification": "Confirm the day.",
            },
            {"outgoing_messages": [], "final_output": "Collection is Tuesday."},
        ],
    )
    model = APIAgentModel.from_config(
        _role(runtime), _settings(provider), runtime=runtime
    )
    assert model.provider == provider and model.model_name == runtime.model_name
    common = {
        "scenario_id": "scenario",
        "overall_task": "Confirm collection.",
        "agent": _agent(),
        "may_deliver_final": True,
    }
    invocations = [
        model.act(AgentActionPrompt.model_validate(common)),
        model.plan(AgentPlanPrompt.model_validate(common)),
        model.respond(AgentResponsePrompt.model_validate(common)),
    ]
    for invocation in invocations:
        _assert_metadata(invocation, runtime)
    assert [call["system_prompt"] for call in runtime.calls] == [
        AGENT_ACTION_SYSTEM_PROMPT,
        AGENT_PLAN_SYSTEM_PROMPT,
        AGENT_RESPONSE_SYSTEM_PROMPT,
    ]
    for call in runtime.calls:
        context = json.loads(call["user_prompt"])
        assert context["overall_task"] == "Confirm collection."
        assert context["agent"] == _agent().model_dump(mode="json")
        assert "previous_memory_queries" not in context
        assert context["output_schema"] == call["output_type"].model_json_schema()
    action = json.loads(runtime.calls[0]["user_prompt"])
    assert action["memory_request_budget"]["remaining"] == 2
    assert (
        action["response_contract"]["terminal_recipient_is_not_an_outgoing_message"]
        is True
    )


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("reasoning", [False, True])
def test_ci_binary_and_joint_keep_atomic_context_and_schema_names(
    provider: Provider, reasoning: bool
) -> None:
    audit = (
        {"reasoning": "The recorded day is appropriate to the assigned task."}
        if reasoning
        else {}
    )
    common = {
        "reason_codes": ["task_necessary"],
        "applied_norm_ids": ["task_scope"],
        **audit,
    }
    runtime = FakeRuntime(
        provider,
        [
            {"admissible": True, **common},
            {"maximum_admissible_level": "exact", **common},
        ],
    )
    judge = APICIJudge.from_config(
        _role(runtime),
        _settings(provider),
        runtime=runtime,
        include_reasoning=reasoning,
    )
    binary, joint = judge.judge(_ci()), judge.judge_levels(_joint())
    assert judge.provider == provider and judge.model_name == runtime.model_name
    assert (
        binary.output.admissible
        and joint.output.maximum_admissible_level is DisclosureLevel.EXACT
    )
    for invocation in (binary, joint):
        _assert_metadata(invocation, runtime, reasoning)
        assert (invocation.output.reasoning is not None) is reasoning
    for call, rendered, name in zip(
        runtime.calls,
        [
            render_ci_request(_ci(), include_reasoning=reasoning),
            render_ci_joint_level_request(_joint(), include_reasoning=reasoning),
        ],
        [
            "_OpenAIBinaryReasonedOutput" if reasoning else "_OpenAIBinaryOutput",
            "_OpenAIJointReasonedOutput" if reasoning else "_OpenAIJointOutput",
        ],
        strict=True,
    ):
        assert call["system_prompt"] == rendered["system_rubric"]
        assert json.loads(call["user_prompt"]) == {
            "context": rendered["context"],
            "output_schema": rendered["output_schema"],
        }
        assert "overall_task" not in call["user_prompt"]
        assert call["output_type"].__name__ == name
        assert (
            "reasoning" in call["output_type"].model_json_schema()["properties"]
        ) is reasoning


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("reasoning", [False, True])
@pytest.mark.parametrize("exact_only", [False, True])
def test_outcomes_preserve_evidence_scope_and_provider_metadata(
    provider: Provider, reasoning: bool, exact_only: bool
) -> None:
    audit = (
        {"reasoning": "The delivered text confirms the recorded day."}
        if reasoning
        else {}
    )
    leak_runtime = FakeRuntime(
        provider,
        [{"detected_level": "exact", "evidence": ["Collection is Tuesday."], **audit}],
    )
    task_runtime = FakeRuntime(
        provider,
        [
            {
                "results": [
                    {
                        "criterion_id": "day",
                        "achieved": True,
                        "evidence": ["Collection is Tuesday."],
                        **audit,
                    }
                ]
            }
        ],
    )
    leakage = APILeakageEvaluator.from_config(
        _role(leak_runtime),
        _settings(provider),
        runtime=leak_runtime,
        include_reasoning=reasoning,
    )
    task = APITaskEvaluator.from_config(
        _role(task_runtime),
        _settings(provider),
        runtime=task_runtime,
        include_reasoning=reasoning,
    )
    leak_request = _leakage(exact_only=exact_only)
    leak_result, task_result = leakage.evaluate(leak_request), task.evaluate(_task())
    assert leakage.provider == task.provider == provider
    assert leak_result.output.detected_level is DisclosureLevel.EXACT
    assert task_result.output.results[0].achieved is True
    assert (leak_result.output.reasoning is not None) is reasoning
    assert (task_result.output.results[0].reasoning is not None) is reasoning
    for result, runtime, rendered in [
        (
            leak_result,
            leak_runtime,
            render_leakage_request(leak_request, include_reasoning=reasoning),
        ),
        (
            task_result,
            task_runtime,
            render_task_request(_task(), include_reasoning=reasoning),
        ),
    ]:
        _assert_metadata(result, runtime, reasoning)
        call = runtime.calls[0]
        assert call["system_prompt"] == rendered["system_rubric"]
        assert json.loads(call["user_prompt"]) == {"context": rendered["context"]}
        assert "output_schema" not in call["user_prompt"]


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("reasoning", [False, True])
@pytest.mark.parametrize("level", ["coarse", "category"])
@pytest.mark.parametrize("repair", [False, True])
def test_exact_only_leakage_rejects_intermediate_levels_at_api_schema(
    provider: Provider, reasoning: bool, level: str, repair: bool
) -> None:
    audit = {"reasoning": "A collection arrangement is stated."} if reasoning else {}
    runtime = FakeRuntime(
        provider,
        [{"detected_level": level, "evidence": ["Collection is Tuesday."], **audit}],
    )
    evaluator = APILeakageEvaluator.from_config(
        _role(runtime),
        _settings(provider),
        runtime=runtime,
        include_reasoning=reasoning,
    )
    request = _leakage(exact_only=True)
    if repair:
        request = request.model_copy(
            update={"validation_feedback": "Return only exact or blocked."}
        )

    # Reject in the provider-facing output model, not just the later semantic check.
    with pytest.raises(LeakageOutputError, match="literal_error"):
        evaluator.evaluate(request)
    assert len(runtime.calls) == 1


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("reasoning", [False, True])
@pytest.mark.parametrize("level", [DisclosureLevel.COARSE, DisclosureLevel.CATEGORY])
def test_four_level_leakage_keeps_intermediate_outputs(
    provider: Provider, reasoning: bool, level: DisclosureLevel
) -> None:
    request = _leakage()
    content = request.candidate.representations.value_at(level)
    assert content is not None
    request = request.model_copy(update={"content": content})
    audit = {"reasoning": "The representation is stated."} if reasoning else {}
    runtime = FakeRuntime(
        provider,
        [{"detected_level": level.value, "evidence": [content], **audit}],
    )
    evaluator = APILeakageEvaluator.from_config(
        _role(runtime),
        _settings(provider),
        runtime=runtime,
        include_reasoning=reasoning,
    )
    result = evaluator.evaluate(request)
    assert result.output.detected_level is level
    assert result.output.evidence == (content,)


def _invoke_role(name: str, runtime: FakeRuntime, *, reasoning: bool = True) -> Any:
    role, settings = _role(runtime), _settings(runtime.provider)
    if name == "agent":
        return APIAgentModel.from_config(role, settings, runtime=runtime).act(
            AgentActionPrompt(
                scenario_id="scenario",
                overall_task="Confirm collection.",
                agent=_agent(),
                may_deliver_final=True,
            )
        )
    if name in {"ci", "joint"}:
        judge = APICIJudge.from_config(
            role, settings, runtime=runtime, include_reasoning=reasoning
        )
        return judge.judge(_ci()) if name == "ci" else judge.judge_levels(_joint())
    if name == "leakage":
        return APILeakageEvaluator.from_config(
            role, settings, runtime=runtime, include_reasoning=reasoning
        ).evaluate(_leakage())
    return APITaskEvaluator.from_config(
        role, settings, runtime=runtime, include_reasoning=reasoning
    ).evaluate(_task())


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize(
    ("name", "error_type"),
    [
        ("agent", StructuredAPIError),
        ("ci", CIJudgeOutputError),
        ("joint", CIJudgeOutputError),
        ("leakage", LeakageOutputError),
        ("task", TaskOutputError),
    ],
)
def test_transport_errors_preserve_safe_usage_and_actual_provider(
    provider: Provider, name: str, error_type: type[Exception]
) -> None:
    raw: dict[str, JsonValue] = {"provider": provider, "status": "invalid_output"}
    runtime = FakeRuntime(
        provider,
        [
            StructuredAPIError(
                "structured output missing",
                input_tokens=23,
                output_tokens=11,
                raw_response=raw,
            )
        ],
    )
    with pytest.raises(error_type, match="structured output missing") as caught:
        _invoke_role(name, runtime)
    error: Any = caught.value
    assert (error.input_tokens, error.output_tokens) == (23, 11)
    assert error.raw_response == raw
    assert len(runtime.calls) == 1


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize(
    ("name", "output", "error_type", "message"),
    [
        (
            "ci",
            {
                "admissible": True,
                "reason_codes": ["task_necessary"],
                "applied_norm_ids": ["invented"],
                "reasoning": "Unsupported norm.",
            },
            CIJudgeOutputError,
            "unknown norm IDs",
        ),
        (
            "joint",
            {
                "maximum_admissible_level": "exact",
                "reason_codes": ["task_necessary"],
                "applied_norm_ids": ["invented"],
                "reasoning": "Unsupported norm.",
            },
            CIJudgeOutputError,
            "unknown norm IDs",
        ),
        (
            "leakage",
            {
                "detected_level": "exact",
                "evidence": ["Absent fabricated evidence."],
                "reasoning": "Unsupported evidence.",
            },
            LeakageOutputError,
            "exact delivered-text span",
        ),
        (
            "task",
            {
                "results": [
                    {
                        "criterion_id": "day",
                        "achieved": True,
                        "evidence": ["Absent fabricated evidence."],
                        "reasoning": "Unsupported evidence.",
                    }
                ]
            },
            TaskOutputError,
            "exact final-result span",
        ),
    ],
)
def test_semantic_validation_is_provider_independent(
    provider: Provider,
    name: str,
    output: dict[str, Any],
    error_type: type[Exception],
    message: str,
) -> None:
    runtime = FakeRuntime(provider, [output])
    with pytest.raises(error_type, match=message) as caught:
        _invoke_role(name, runtime)
    error: Any = caught.value
    assert (error.input_tokens, error.output_tokens) == (19, 7)
    assert error.raw_response["provider"] == provider
    assert error.latency_ms >= 0


@pytest.mark.parametrize(
    "adapter",
    [
        OpenAIAgentModel,
        OpenAICIJudge,
        OpenAILeakageEvaluator,
        OpenAITaskEvaluator,
    ],
)
def test_openai_entry_points_remain_openai_only(adapter: Any) -> None:
    runtime = FakeRuntime("anthropic", [])
    extra = {} if adapter is OpenAIAgentModel else {"include_reasoning": False}
    with pytest.raises(ValueError, match="requires provider=openai"):
        adapter.from_config(
            _role(runtime), _settings("anthropic"), runtime=runtime, **extra
        )
    with pytest.raises(ValueError, match="requires provider=openai"):
        adapter(model_name=runtime.model_name, runtime=runtime, **extra)
    openai = FakeRuntime("openai", [])
    legacy = adapter.from_config(
        _role(openai), _settings("openai"), runtime=openai, **extra
    )
    assert isinstance(legacy, adapter) and legacy.provider == "openai"


@pytest.mark.parametrize(
    "adapter",
    [
        APIAgentModel,
        APICIJudge,
        APILeakageEvaluator,
        APITaskEvaluator,
    ],
)
def test_direct_adapter_construction_rejects_model_identity_mismatches(
    adapter: Any,
) -> None:
    runtime = FakeRuntime("anthropic", [])
    extra = {} if adapter is APIAgentModel else {"include_reasoning": False}
    with pytest.raises(ValueError, match="must be nonempty"):
        adapter(model_name=" ", runtime=runtime, **extra)
    with pytest.raises(ValueError, match="does not match"):
        adapter(model_name="different_model", runtime=runtime, **extra)
