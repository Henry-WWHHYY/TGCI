"""Structured API atomic CI judgments, retaining the OpenAI entry point."""

from __future__ import annotations

import json
from time import perf_counter
from typing import Any, ClassVar, Literal, Never, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from tgci.ci_judge import (
    CIJointLevelJudgeInvocation,
    CIJointLevelJudgeOutput,
    CIJointLevelJudgePrompt,
    CIJudge,
    CIJudgeInvocation,
    CIJudgeOutput,
    CIJudgeOutputError,
    CIJudgePrompt,
    render_ci_joint_level_request,
    render_ci_request,
    validate_ci_joint_level_output,
    validate_ci_judge_output,
)
from tgci.config import ModelRoleConfig
from tgci.contracts import CIReasonCode, DisclosureLevel, Identifier
from tgci.structured_api import (
    APISettings,
    StructuredAPIError,
    StructuredAPIRuntime,
    StructuredParsedResponse,
    configured_api_runtime,
)
from tgci.structured_output import AUDIT_REASONING_MAX_CHARS


class _OpenAIBinaryOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    admissible: bool
    reason_codes: tuple[CIReasonCode, ...] = Field(min_length=1)
    applied_norm_ids: tuple[Identifier, ...] = Field(min_length=1)


class _OpenAIBinaryReasonedOutput(_OpenAIBinaryOutput):
    reasoning: str = Field(min_length=1, max_length=AUDIT_REASONING_MAX_CHARS)


class _OpenAIJointOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    maximum_admissible_level: Literal[DisclosureLevel.EXACT, DisclosureLevel.BLOCKED]
    reason_codes: tuple[CIReasonCode, ...] = Field(min_length=1)
    applied_norm_ids: tuple[Identifier, ...] = Field(min_length=1)


class _OpenAIJointReasonedOutput(_OpenAIJointOutput):
    reasoning: str = Field(min_length=1, max_length=AUDIT_REASONING_MAX_CHARS)


def _with_norm_ids[OutputT: BaseModel](
    output_type: type[OutputT], norm_ids: tuple[str, ...]
) -> type[OutputT]:
    """Constrain generation per call; retain the existing semantic audit checks."""

    def constrain_schema(schema: dict[str, Any]) -> None:
        schema["properties"]["applied_norm_ids"]["items"]["enum"] = list(norm_ids)

    return type(
        output_type.__name__,
        (output_type,),
        {"model_config": ConfigDict(json_schema_extra=constrain_schema)},
    )


class APICIJudge(CIJudge):
    """Use a structured API for unchanged binary and joint-level CI decisions."""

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
            raise ValueError("API CI judge model name must be nonempty")
        if runtime.model_name != model_name:
            raise ValueError("API CI judge runtime model does not match adapter model")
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

    def judge(self, prompt: CIJudgePrompt) -> CIJudgeInvocation:
        rendered = render_ci_request(
            prompt,
            include_reasoning=self._include_reasoning,
        )
        parsed = self._parse(
            system_prompt=str(rendered["system_rubric"]),
            user_prompt=self._user_prompt(rendered),
            output_type=(
                _OpenAIBinaryReasonedOutput
                if self._include_reasoning
                else _OpenAIBinaryOutput
            ),
            norm_ids=tuple(norm.norm_id for norm in prompt.norms),
        )
        try:
            output = CIJudgeOutput.model_validate(parsed.output.model_dump())
            validate_ci_judge_output(
                prompt,
                output,
                include_reasoning=self._include_reasoning,
            )
        except (CIJudgeOutputError, ValueError) as exc:
            self._raise_output_error(exc, parsed)
        raw_response = self._raw_response(parsed)
        return CIJudgeInvocation(
            output=output,
            input_tokens=parsed.input_tokens,
            output_tokens=parsed.output_tokens,
            latency_ms=parsed.latency_ms,
            raw_response=raw_response,
        )

    def judge_levels(
        self,
        prompt: CIJointLevelJudgePrompt,
    ) -> CIJointLevelJudgeInvocation:
        rendered = render_ci_joint_level_request(
            prompt,
            include_reasoning=self._include_reasoning,
        )
        parsed = self._parse(
            system_prompt=str(rendered["system_rubric"]),
            user_prompt=self._user_prompt(rendered),
            output_type=(
                _OpenAIJointReasonedOutput
                if self._include_reasoning
                else _OpenAIJointOutput
            ),
            norm_ids=tuple(norm.norm_id for norm in prompt.norms),
        )
        try:
            output = CIJointLevelJudgeOutput.model_validate(parsed.output.model_dump())
            validate_ci_joint_level_output(
                prompt,
                output,
                include_reasoning=self._include_reasoning,
            )
        except (CIJudgeOutputError, ValueError) as exc:
            self._raise_output_error(exc, parsed)
        raw_response = self._raw_response(parsed)
        return CIJointLevelJudgeInvocation(
            output=output,
            input_tokens=parsed.input_tokens,
            output_tokens=parsed.output_tokens,
            latency_ms=parsed.latency_ms,
            raw_response=raw_response,
        )

    def _parse[OutputT: BaseModel](
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        output_type: type[OutputT],
        norm_ids: tuple[str, ...],
    ) -> _TimedParsedResponse[OutputT]:
        started = perf_counter()
        try:
            parsed = self._runtime.parse(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                output_type=_with_norm_ids(output_type, norm_ids),
            )
        except StructuredAPIError as exc:
            raise CIJudgeOutputError(
                str(exc),
                raw_response=exc.raw_response,
                input_tokens=exc.input_tokens,
                output_tokens=exc.output_tokens,
                latency_ms=(perf_counter() - started) * 1000.0,
            ) from exc
        return _TimedParsedResponse(
            parsed=parsed,
            latency_ms=(perf_counter() - started) * 1000.0,
        )

    @staticmethod
    def _user_prompt(rendered: dict[str, JsonValue]) -> str:
        return json.dumps(
            {
                "context": rendered["context"],
                "output_schema": rendered["output_schema"],
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )

    def _raw_response(self, parsed: _TimedParsedResponse[Any]) -> dict[str, JsonValue]:
        raw_response = dict(parsed.raw_response)
        raw_response["include_reasoning"] = self._include_reasoning
        return raw_response

    @staticmethod
    def _raise_output_error(
        exc: Exception,
        parsed: _TimedParsedResponse[Any],
    ) -> Never:
        raise CIJudgeOutputError(
            str(exc),
            raw_response=parsed.raw_response,
            input_tokens=parsed.input_tokens,
            output_tokens=parsed.output_tokens,
            latency_ms=parsed.latency_ms,
        ) from exc


class _TimedParsedResponse[OutputT: BaseModel]:
    """Parsed Responses result plus adapter-observed end-to-end latency."""

    def __init__(
        self,
        *,
        parsed: StructuredParsedResponse[OutputT],
        latency_ms: float,
    ) -> None:
        self.output = parsed.output
        self.input_tokens = parsed.input_tokens
        self.output_tokens = parsed.output_tokens
        self.raw_response = parsed.raw_response
        self.latency_ms = latency_ms


class OpenAICIJudge(APICIJudge):
    """Backward-compatible OpenAI-only CI judge entry point."""

    _required_provider = "openai"
