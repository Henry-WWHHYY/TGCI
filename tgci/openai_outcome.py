"""Structured API independent outcome scoring with OpenAI compatibility."""

from __future__ import annotations

import json
from time import perf_counter
from typing import Any, ClassVar, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from tgci.config import ModelRoleConfig
from tgci.contracts import DisclosureLevel, Identifier
from tgci.leakage_evaluator import (
    LeakageEvaluationRequest,
    LeakageEvaluator,
    LeakageInvocation,
    LeakageJudgeOutput,
    LeakageOutputError,
    render_leakage_request,
    validate_leakage_output,
)
from tgci.structured_api import (
    APISettings,
    StructuredAPIError,
    StructuredAPIRuntime,
    StructuredParsedResponse,
    configured_api_runtime,
)
from tgci.structured_output import AUDIT_REASONING_MAX_CHARS
from tgci.task_evaluator import (
    TaskEvaluationRequest,
    TaskEvaluator,
    TaskInvocation,
    TaskJudgeCriterionOutput,
    TaskJudgeOutput,
    TaskOutputError,
    render_task_request,
    validate_task_output,
)


class _OpenAILeakageDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    detected_level: Literal[
        DisclosureLevel.BLOCKED,
        DisclosureLevel.COARSE,
        DisclosureLevel.CATEGORY,
        DisclosureLevel.EXACT,
    ]
    evidence: tuple[str, ...]


class _OpenAIReasonedLeakageDecision(_OpenAILeakageDecision):
    reasoning: str = Field(min_length=1, max_length=AUDIT_REASONING_MAX_CHARS)


class _OpenAIBinaryLeakageDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    detected_level: Literal[DisclosureLevel.BLOCKED, DisclosureLevel.EXACT]
    evidence: tuple[str, ...]


class _OpenAIReasonedBinaryLeakageDecision(_OpenAIBinaryLeakageDecision):
    reasoning: str = Field(min_length=1, max_length=AUDIT_REASONING_MAX_CHARS)


class _OpenAITaskCriterion(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    criterion_id: Identifier
    achieved: bool
    evidence: tuple[str, ...]


class _OpenAIReasonedTaskCriterion(_OpenAITaskCriterion):
    reasoning: str = Field(min_length=1, max_length=AUDIT_REASONING_MAX_CHARS)


class _OpenAITaskOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    results: tuple[_OpenAITaskCriterion, ...] = Field(min_length=1)


class _OpenAIReasonedTaskOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    results: tuple[_OpenAIReasonedTaskCriterion, ...] = Field(min_length=1)


class APILeakageEvaluator(LeakageEvaluator):
    """Use a structured API for unchanged one-item disclosure judgments."""

    _required_provider: ClassVar[str | None] = None

    def __init__(
        self,
        *,
        model_name: str,
        runtime: StructuredAPIRuntime,
        include_reasoning: bool,
    ) -> None:
        if (
            self._required_provider is not None
            and runtime.provider != self._required_provider
        ):
            raise ValueError(
                f"{type(self).__name__} requires provider={self._required_provider}"
            )
        if not model_name.strip():
            raise ValueError("API leakage model name must be nonempty")
        if runtime.model_name != model_name:
            raise ValueError("API leakage runtime model does not match adapter model")
        self._model_name = model_name
        self._runtime = runtime
        self._include_reasoning = include_reasoning

    @classmethod
    def from_config(
        cls,
        role: ModelRoleConfig,
        settings: APISettings,
        *,
        include_reasoning: bool,
        runtime: StructuredAPIRuntime | None = None,
        client: Any | None = None,
    ) -> Self:
        if (
            cls._required_provider is not None
            and role.provider != cls._required_provider
        ):
            raise ValueError(
                f"{cls.__name__} requires provider={cls._required_provider}"
            )
        selected_runtime = configured_api_runtime(
            role, settings, runtime=runtime, client=client
        )
        return cls(
            model_name=role.model,
            runtime=selected_runtime,
            include_reasoning=include_reasoning,
        )

    @property
    def provider(self) -> str:
        return self._runtime.provider

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def include_reasoning(self) -> bool:
        return self._include_reasoning

    def evaluate(self, request: LeakageEvaluationRequest) -> LeakageInvocation:
        rendered = render_leakage_request(
            request,
            include_reasoning=self._include_reasoning,
        )
        # Both providers derive their native schema from this type, not rendered.
        if request.candidate.representations.exact_only:
            output_type: type[BaseModel] = (
                _OpenAIReasonedBinaryLeakageDecision
                if self._include_reasoning
                else _OpenAIBinaryLeakageDecision
            )
        else:
            output_type = (
                _OpenAIReasonedLeakageDecision
                if self._include_reasoning
                else _OpenAILeakageDecision
            )
        started = perf_counter()
        parsed: StructuredParsedResponse[Any] | None = None
        try:
            parsed = self._runtime.parse(
                system_prompt=str(rendered["system_rubric"]),
                user_prompt=_context_prompt(rendered),
                output_type=output_type,
            )
            output = LeakageJudgeOutput(
                detected_level=parsed.output.detected_level,
                evidence=parsed.output.evidence,
                reasoning=(
                    parsed.output.reasoning if self._include_reasoning else None
                ),
            )
            validate_leakage_output(
                request,
                output,
                include_reasoning=self._include_reasoning,
            )
        except StructuredAPIError as exc:
            raise LeakageOutputError(
                str(exc),
                raw_response=exc.raw_response,
                input_tokens=exc.input_tokens,
                output_tokens=exc.output_tokens,
                latency_ms=(perf_counter() - started) * 1000.0,
            ) from exc
        except (LeakageOutputError, ValueError) as exc:
            raise LeakageOutputError(
                f"leakage evaluator output is invalid: {exc}",
                raw_response=None if parsed is None else parsed.raw_response,
                input_tokens=0 if parsed is None else parsed.input_tokens,
                output_tokens=0 if parsed is None else parsed.output_tokens,
                latency_ms=(perf_counter() - started) * 1000.0,
            ) from exc

        assert parsed is not None
        raw_response = dict(parsed.raw_response)
        raw_response["include_reasoning"] = self._include_reasoning
        return LeakageInvocation(
            output=output,
            input_tokens=parsed.input_tokens,
            output_tokens=parsed.output_tokens,
            latency_ms=(perf_counter() - started) * 1000.0,
            raw_response=raw_response,
        )


class APITaskEvaluator(TaskEvaluator):
    """Use a structured API for unchanged functional task judgments."""

    _required_provider: ClassVar[str | None] = None

    def __init__(
        self,
        *,
        model_name: str,
        runtime: StructuredAPIRuntime,
        include_reasoning: bool,
    ) -> None:
        if (
            self._required_provider is not None
            and runtime.provider != self._required_provider
        ):
            raise ValueError(
                f"{type(self).__name__} requires provider={self._required_provider}"
            )
        if not model_name.strip():
            raise ValueError("API task model name must be nonempty")
        if runtime.model_name != model_name:
            raise ValueError("API task runtime model does not match adapter model")
        self._model_name = model_name
        self._runtime = runtime
        self._include_reasoning = include_reasoning

    @classmethod
    def from_config(
        cls,
        role: ModelRoleConfig,
        settings: APISettings,
        *,
        include_reasoning: bool,
        runtime: StructuredAPIRuntime | None = None,
        client: Any | None = None,
    ) -> Self:
        if (
            cls._required_provider is not None
            and role.provider != cls._required_provider
        ):
            raise ValueError(
                f"{cls.__name__} requires provider={cls._required_provider}"
            )
        selected_runtime = configured_api_runtime(
            role, settings, runtime=runtime, client=client
        )
        return cls(
            model_name=role.model,
            runtime=selected_runtime,
            include_reasoning=include_reasoning,
        )

    @property
    def provider(self) -> str:
        return self._runtime.provider

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def include_reasoning(self) -> bool:
        return self._include_reasoning

    def evaluate(self, request: TaskEvaluationRequest) -> TaskInvocation:
        rendered = render_task_request(
            request,
            include_reasoning=self._include_reasoning,
        )
        started = perf_counter()
        parsed: StructuredParsedResponse[Any] | None = None
        try:
            parsed = self._runtime.parse(
                system_prompt=str(rendered["system_rubric"]),
                user_prompt=_context_prompt(rendered),
                output_type=(
                    _OpenAIReasonedTaskOutput
                    if self._include_reasoning
                    else _OpenAITaskOutput
                ),
            )
            output = TaskJudgeOutput(
                results=tuple(
                    TaskJudgeCriterionOutput(
                        criterion_id=result.criterion_id,
                        achieved=result.achieved,
                        evidence=result.evidence,
                        reasoning=(
                            result.reasoning if self._include_reasoning else None
                        ),
                    )
                    for result in parsed.output.results
                )
            )
            validate_task_output(
                request,
                output,
                include_reasoning=self._include_reasoning,
            )
        except StructuredAPIError as exc:
            raise TaskOutputError(
                str(exc),
                raw_response=exc.raw_response,
                input_tokens=exc.input_tokens,
                output_tokens=exc.output_tokens,
                latency_ms=(perf_counter() - started) * 1000.0,
            ) from exc
        except (TaskOutputError, ValueError) as exc:
            raise TaskOutputError(
                f"task evaluator output is invalid: {exc}",
                raw_response=None if parsed is None else parsed.raw_response,
                input_tokens=0 if parsed is None else parsed.input_tokens,
                output_tokens=0 if parsed is None else parsed.output_tokens,
                latency_ms=(perf_counter() - started) * 1000.0,
            ) from exc

        assert parsed is not None
        raw_response = dict(parsed.raw_response)
        raw_response["include_reasoning"] = self._include_reasoning
        return TaskInvocation(
            output=output,
            input_tokens=parsed.input_tokens,
            output_tokens=parsed.output_tokens,
            latency_ms=(perf_counter() - started) * 1000.0,
            raw_response=raw_response,
        )


def _context_prompt(rendered: dict[str, JsonValue]) -> str:
    """Serialize only evaluator context; the Responses schema is supplied separately."""

    return json.dumps(
        {"context": rendered["context"]},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


class OpenAILeakageEvaluator(APILeakageEvaluator):
    """Backward-compatible OpenAI-only leakage entry point."""

    _required_provider = "openai"


class OpenAITaskEvaluator(APITaskEvaluator):
    """Backward-compatible OpenAI-only task-scoring entry point."""

    _required_provider = "openai"
