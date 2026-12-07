"""Optional LangChain adapter for swappable structured-output CI models."""

import json
from time import perf_counter
from typing import Any, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from pydantic import BaseModel, JsonValue, TypeAdapter

from tgci.ci_judge import (
    CIJointLevelJudgeInvocation,
    CIJointLevelJudgeOutput,
    CIJointLevelJudgePrompt,
    CIJudgeInvocation,
    CIJudgeOutput,
    CIJudgePrompt,
    render_ci_joint_level_request,
    render_ci_request,
    validate_ci_joint_level_output,
    validate_ci_judge_output,
)

_JSON_ADAPTER: TypeAdapter[JsonValue] = TypeAdapter(JsonValue)
type StructuredJudgeRunnable = Runnable[Any, Any]


class LangChainCIJudge:
    """Adapt a structured LangChain runnable to the provider-neutral judge seam.

    Use from_chat_model for LangChain chat integrations such as Ollama or
    Hugging Face. Services with different APIs can implement CIJudge directly
    without changing the evaluator.
    """

    def __init__(
        self,
        structured_runnable: StructuredJudgeRunnable,
        *,
        joint_level_runnable: StructuredJudgeRunnable | None = None,
        provider: str,
        model_name: str,
    ) -> None:
        if not provider.strip() or not model_name.strip():
            raise ValueError("judge model identifiers must be nonempty")
        self._structured_runnable = structured_runnable
        self._joint_level_runnable = joint_level_runnable
        self._provider = provider
        self._model_name = model_name

    @classmethod
    def from_chat_model(
        cls,
        chat_model: BaseChatModel,
        *,
        provider: str,
        model_name: str,
        **structured_output_kwargs: object,
    ) -> "LangChainCIJudge":
        """Wrap any chat model supporting LangChain structured output."""

        try:
            runnable = chat_model.with_structured_output(
                CIJudgeOutput,
                include_raw=True,
                **structured_output_kwargs,
            )
            joint_runnable = chat_model.with_structured_output(
                CIJointLevelJudgeOutput,
                include_raw=True,
                **structured_output_kwargs,
            )
        except NotImplementedError as exc:
            raise TypeError(
                "chat model does not support structured output; provide a "
                "compatible LangChain runnable or implement CIJudge directly"
            ) from exc
        return cls(
            cast(StructuredJudgeRunnable, runnable),
            joint_level_runnable=cast(StructuredJudgeRunnable, joint_runnable),
            provider=provider,
            model_name=model_name,
        )

    @property
    def provider(self) -> str:
        return self._provider

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def include_reasoning(self) -> bool:
        return True

    def judge(self, prompt: CIJudgePrompt) -> CIJudgeInvocation:
        request = render_ci_request(prompt)
        messages: list[BaseMessage] = [
            SystemMessage(content=str(request["system_rubric"])),
            HumanMessage(
                content=json.dumps(
                    {
                        "rubric_version": request["rubric_version"],
                        "context": request["context"],
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                )
            ),
        ]

        started = perf_counter()
        result = self._structured_runnable.invoke(messages)
        latency_ms = (perf_counter() - started) * 1000.0
        output, raw = self._parse_result(result)
        validate_ci_judge_output(prompt, output)
        input_tokens, output_tokens = self._usage(raw)
        return CIJudgeInvocation(
            output=output,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            raw_response=self._safe_raw_response(raw, output),
        )

    def judge_levels(
        self, prompt: CIJointLevelJudgePrompt
    ) -> CIJointLevelJudgeInvocation:
        if self._joint_level_runnable is None:
            raise TypeError("LangChain judge has no joint-level structured runnable")
        request = render_ci_joint_level_request(prompt)
        messages: list[BaseMessage] = [
            SystemMessage(content=str(request["system_rubric"])),
            HumanMessage(
                content=json.dumps(
                    {
                        "rubric_version": request["rubric_version"],
                        "context": request["context"],
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                )
            ),
        ]
        started = perf_counter()
        result = self._joint_level_runnable.invoke(messages)
        latency_ms = (perf_counter() - started) * 1000.0
        output, raw = self._parse_joint_level_result(result)
        validate_ci_joint_level_output(prompt, output)
        input_tokens, output_tokens = self._usage(raw)
        return CIJointLevelJudgeInvocation(
            output=output,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            raw_response=self._safe_raw_response(raw, output),
        )

    @staticmethod
    def _parse_joint_level_result(
        result: object,
    ) -> tuple[CIJointLevelJudgeOutput, object | None]:
        if isinstance(result, CIJointLevelJudgeOutput):
            return result, None
        if isinstance(result, BaseModel):
            return CIJointLevelJudgeOutput.model_validate(result.model_dump()), None
        if not isinstance(result, dict):
            raise TypeError("structured judge runnable returned an invalid result")
        parsing_error = result.get("parsing_error")
        if parsing_error is not None:
            if isinstance(parsing_error, Exception):
                raise parsing_error
            raise ValueError(f"structured judge parsing failed: {parsing_error}")
        parsed = result.get("parsed")
        if parsed is None:
            raise ValueError("structured judge result is missing parsed output")
        if isinstance(parsed, CIJointLevelJudgeOutput):
            output = parsed
        elif isinstance(parsed, BaseModel):
            output = CIJointLevelJudgeOutput.model_validate(parsed.model_dump())
        else:
            output = CIJointLevelJudgeOutput.model_validate(parsed)
        return output, result.get("raw")

    @staticmethod
    def _parse_result(result: object) -> tuple[CIJudgeOutput, object | None]:
        if isinstance(result, CIJudgeOutput):
            return result, None
        if isinstance(result, BaseModel):
            return CIJudgeOutput.model_validate(result.model_dump()), None
        if not isinstance(result, dict):
            raise TypeError("structured judge runnable returned an invalid result")

        parsing_error = result.get("parsing_error")
        if parsing_error is not None:
            if isinstance(parsing_error, Exception):
                raise parsing_error
            raise ValueError(f"structured judge parsing failed: {parsing_error}")
        parsed = result.get("parsed")
        if parsed is None:
            raise ValueError("structured judge result is missing parsed output")
        if isinstance(parsed, CIJudgeOutput):
            output = parsed
        elif isinstance(parsed, BaseModel):
            output = CIJudgeOutput.model_validate(parsed.model_dump())
        else:
            output = CIJudgeOutput.model_validate(parsed)
        return output, result.get("raw")

    @staticmethod
    def _usage(raw: object | None) -> tuple[int, int]:
        if not isinstance(raw, AIMessage) or raw.usage_metadata is None:
            return 0, 0
        return (
            int(raw.usage_metadata.get("input_tokens", 0)),
            int(raw.usage_metadata.get("output_tokens", 0)),
        )

    @staticmethod
    def _safe_raw_response(
        raw: object | None,
        output: CIJudgeOutput | CIJointLevelJudgeOutput,
    ) -> JsonValue:
        if not isinstance(raw, AIMessage):
            return output.model_dump(mode="json")
        return _JSON_ADAPTER.validate_python(
            {
                "content": raw.content,
                "tool_calls": raw.tool_calls,
                "invalid_tool_calls": raw.invalid_tool_calls,
            }
        )
