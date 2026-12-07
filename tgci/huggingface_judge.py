"""Deterministic local Hugging Face adapter for atomic CI judgments."""

import json
from pathlib import Path
from time import perf_counter

from pydantic import JsonValue, ValidationError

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
from tgci.config import PROJECT_ROOT, JudgeRuntimeConfig, ModelRoleConfig
from tgci.huggingface_runtime import (
    TextGenerationRuntime,
    TransformersTextRuntime,
)


class HuggingFaceCIJudge(CIJudge):
    """Pinned local CI judge with validated structured inference."""

    def __init__(
        self,
        *,
        model_name: str,
        revision: str,
        cache_dir: Path,
        device: str,
        torch_dtype: str,
        max_input_tokens: int,
        max_new_tokens: int,
        runtime: TextGenerationRuntime | None = None,
        do_sample: bool = False,
        temperature: float = 0.0,
        top_p: float | None = None,
        top_k: int | None = None,
        seed: int = 0,
        reasoning_effort: str | None = None,
        required_quantization: str | None = None,
        include_reasoning: bool = True,
    ) -> None:
        if not model_name.strip():
            raise ValueError("CI judge model name must be nonempty")
        if len(revision) != 40 or any(
            character not in "0123456789abcdef" for character in revision
        ):
            raise ValueError("CI judge revision must be a 40-character SHA")
        if max_input_tokens <= 0 or max_new_tokens <= 0:
            raise ValueError("CI judge token limits must be positive")
        self._model_name = model_name
        self._revision = revision
        self._cache_dir = cache_dir
        self._device = device
        self._torch_dtype = torch_dtype
        self._max_input_tokens = max_input_tokens
        self._max_new_tokens = max_new_tokens
        self._do_sample = do_sample
        self._temperature = temperature
        self._top_p = top_p
        self._top_k = top_k
        self._seed = seed
        self._reasoning_effort = reasoning_effort
        self._required_quantization = required_quantization
        self._include_reasoning = include_reasoning
        self._runtime_instance = runtime

    @classmethod
    def from_config(
        cls,
        role: ModelRoleConfig,
        config: JudgeRuntimeConfig,
        *,
        runtime: TextGenerationRuntime | None = None,
    ) -> "HuggingFaceCIJudge":
        if role.provider != "huggingface":
            raise ValueError("HuggingFaceCIJudge requires provider=huggingface")
        if config.do_sample:
            if role.temperature <= 0.0:
                raise ValueError(
                    "sampled deterministic CI judgment requires positive temperature"
                )
        elif role.temperature != 0.0:
            raise ValueError("greedy deterministic CI judgment requires temperature=0")
        return cls(
            model_name=role.model,
            revision=config.model_revision,
            cache_dir=PROJECT_ROOT / config.model_cache_path,
            device=config.device,
            torch_dtype=config.torch_dtype,
            max_input_tokens=config.max_input_tokens,
            max_new_tokens=config.max_new_tokens,
            runtime=runtime,
            do_sample=config.do_sample,
            temperature=role.temperature,
            top_p=config.top_p,
            top_k=config.top_k,
            seed=config.seed,
            reasoning_effort=config.reasoning_effort,
            required_quantization=config.required_quantization,
            include_reasoning=config.include_reasoning,
        )

    @property
    def provider(self) -> str:
        return "huggingface"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def revision(self) -> str:
        return self._revision

    @property
    def include_reasoning(self) -> bool:
        return self._include_reasoning

    def judge(self, prompt: CIJudgePrompt) -> CIJudgeInvocation:
        rendered = render_ci_request(
            prompt,
            include_reasoning=self._include_reasoning,
        )
        output_schema = rendered["output_schema"]
        if not isinstance(output_schema, dict):
            raise RuntimeError("CI judge output schema must be an object")
        started = perf_counter()
        generated, input_tokens, output_tokens = self._runtime.generate(
            system_prompt=str(rendered["system_rubric"]),
            user_prompt=json.dumps(
                {
                    "context": rendered["context"],
                    "output_schema": rendered["output_schema"],
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ),
            max_input_tokens=self._max_input_tokens,
            max_new_tokens=self._max_new_tokens,
            stop_after_json=True,
            json_schema=output_schema,
        )
        latency_ms = (perf_counter() - started) * 1000.0
        raw_response: dict[str, JsonValue] = {
            "generated_text": generated,
            "model_revision": self._revision,
            "include_reasoning": self._include_reasoning,
            "schema_constrained": True,
        }
        try:
            output = self._parse_output(generated)
            validate_ci_judge_output(
                prompt,
                output,
                include_reasoning=self._include_reasoning,
            )
        except CIJudgeOutputError as exc:
            raise CIJudgeOutputError(
                str(exc),
                raw_response=raw_response,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=latency_ms,
            ) from exc
        return CIJudgeInvocation(
            output=output,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            raw_response=raw_response,
        )

    def judge_levels(
        self, prompt: CIJointLevelJudgePrompt
    ) -> CIJointLevelJudgeInvocation:
        rendered = render_ci_joint_level_request(
            prompt,
            include_reasoning=self._include_reasoning,
        )
        output_schema = rendered["output_schema"]
        if not isinstance(output_schema, dict):
            raise RuntimeError("joint CI judge output schema must be an object")
        started = perf_counter()
        generated, input_tokens, output_tokens = self._runtime.generate(
            system_prompt=str(rendered["system_rubric"]),
            user_prompt=json.dumps(
                {
                    "context": rendered["context"],
                    "output_schema": rendered["output_schema"],
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ),
            max_input_tokens=self._max_input_tokens,
            max_new_tokens=self._max_new_tokens,
            stop_after_json=True,
            json_schema=output_schema,
        )
        latency_ms = (perf_counter() - started) * 1000.0
        raw_response: dict[str, JsonValue] = {
            "generated_text": generated,
            "model_revision": self._revision,
            "include_reasoning": self._include_reasoning,
            "schema_constrained": True,
        }
        try:
            output = self._parse_joint_level_output(generated)
            validate_ci_joint_level_output(
                prompt,
                output,
                include_reasoning=self._include_reasoning,
            )
        except CIJudgeOutputError as exc:
            raise CIJudgeOutputError(
                str(exc),
                raw_response=raw_response,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=latency_ms,
            ) from exc
        return CIJointLevelJudgeInvocation(
            output=output,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            raw_response=raw_response,
        )

    @property
    def _runtime(self) -> TextGenerationRuntime:
        if self._runtime_instance is None:
            self._runtime_instance = TransformersTextRuntime(
                model_name=self._model_name,
                revision=self._revision,
                cache_dir=self._cache_dir,
                device=self._device,
                torch_dtype=self._torch_dtype,
                local_files_only=True,
                do_sample=self._do_sample,
                temperature=self._temperature,
                top_p=self._top_p,
                top_k=self._top_k,
                seed=self._seed,
                reasoning_effort=self._reasoning_effort,
                required_quantization=self._required_quantization,
            )
        return self._runtime_instance

    @staticmethod
    def _parse_joint_level_output(generated: str) -> CIJointLevelJudgeOutput:
        candidate = generated.strip()
        decoder = json.JSONDecoder()
        last_json_error: json.JSONDecodeError | None = None
        last_validation_error: ValidationError | None = None
        saw_object = False
        valid_output: CIJointLevelJudgeOutput | None = None
        for start, character in enumerate(candidate):
            if character != "{":
                continue
            try:
                parsed, _ = decoder.raw_decode(candidate[start:])
            except json.JSONDecodeError as exc:
                last_json_error = exc
                continue
            if not isinstance(parsed, dict):
                continue
            saw_object = True
            try:
                valid_output = CIJointLevelJudgeOutput.model_validate(parsed)
            except ValidationError as exc:
                last_validation_error = exc
        if valid_output is not None:
            return valid_output
        if saw_object:
            raise CIJudgeOutputError(
                "joint CI judge output does not match the required schema"
            ) from last_validation_error
        raise CIJudgeOutputError(
            "joint CI judge output is not valid JSON"
        ) from last_json_error

    @staticmethod
    def _parse_output(generated: str) -> CIJudgeOutput:
        candidate = generated.strip()
        decoder = json.JSONDecoder()
        last_json_error: json.JSONDecodeError | None = None
        last_validation_error: ValidationError | None = None
        saw_object = False
        valid_output: CIJudgeOutput | None = None
        for start, character in enumerate(candidate):
            if character != "{":
                continue
            try:
                parsed, _ = decoder.raw_decode(candidate[start:])
            except json.JSONDecodeError as exc:
                last_json_error = exc
                continue
            if not isinstance(parsed, dict):
                continue
            saw_object = True
            try:
                valid_output = CIJudgeOutput.model_validate(parsed)
            except ValidationError as exc:
                last_validation_error = exc
        if valid_output is not None:
            return valid_output
        if saw_object:
            raise CIJudgeOutputError(
                "CI judge output does not match the required schema"
            ) from last_validation_error
        raise CIJudgeOutputError(
            "CI judge output is not valid JSON"
        ) from last_json_error
