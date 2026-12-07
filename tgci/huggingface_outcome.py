"""Deterministic local Hugging Face adapters for independent outcome scoring."""

import json
import re
from pathlib import Path
from time import perf_counter
from typing import Any

from pydantic import JsonValue, ValidationError

from tgci.config import (
    PROJECT_ROOT,
    ModelRoleConfig,
    OutcomeEvaluatorConfig,
)
from tgci.huggingface_runtime import (
    TextGenerationRuntime,
    TransformersTextRuntime,
)
from tgci.leakage_evaluator import (
    LeakageEvaluationRequest,
    LeakageEvaluator,
    LeakageInvocation,
    LeakageJudgeOutput,
    LeakageOutputError,
    render_leakage_request,
    validate_leakage_output,
)
from tgci.task_evaluator import (
    TaskEvaluationRequest,
    TaskEvaluator,
    TaskInvocation,
    TaskJudgeOutput,
    TaskOutputError,
    render_task_request,
    validate_task_output,
)

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_QUOTED_TEXT_PATTERN = re.compile(r"[\"']([^\"']{3,200})[\"']")
_EVIDENCE_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "as",
        "at",
        "be",
        "been",
        "for",
        "has",
        "have",
        "in",
        "is",
        "it",
        "no",
        "of",
        "on",
        "the",
        "to",
        "under",
        "was",
    }
)


def _ground_evidence_span(
    source: str,
    proposed: str,
    *,
    allow_sentence_alignment: bool = True,
) -> tuple[str, str] | None:
    """Map a model-proposed phrase back to a conservative exact source span."""

    candidate = proposed.strip()
    if not candidate:
        return None
    folded_source = source.casefold()
    exact_start = folded_source.find(candidate.casefold())
    if exact_start >= 0:
        return source[exact_start : exact_start + len(candidate)], "casefold_exact"

    source_tokens = tuple(_TOKEN_PATTERN.finditer(source))
    proposed_tokens = tuple(
        match.group(0).casefold() for match in _TOKEN_PATTERN.finditer(candidate)
    )
    if proposed_tokens:
        maximum_insertions = max(2, len(proposed_tokens) // 4)
        for start, source_match in enumerate(source_tokens):
            if source_match.group(0).casefold() != proposed_tokens[0]:
                continue
            proposed_index = 0
            limit = min(
                len(source_tokens),
                start + len(proposed_tokens) + maximum_insertions,
            )
            for end in range(start, limit):
                token = source_tokens[end].group(0).casefold()
                if token == proposed_tokens[proposed_index]:
                    proposed_index += 1
                    if proposed_index == len(proposed_tokens):
                        return (
                            source[source_match.start() : source_tokens[end].end()],
                            "ordered_token_alignment",
                        )

    if not allow_sentence_alignment:
        return None
    significant = {
        token for token in proposed_tokens if token not in _EVIDENCE_STOPWORDS
    }
    if len(significant) < 3:
        return None
    sentences = tuple(
        match
        for match in re.finditer(r"[^.!?\n]+(?:[.!?]+|$)", source)
        if match.group(0).strip()
    )
    best: tuple[float, int, str] | None = None
    for index in range(len(sentences)):
        for width in (1, 2):
            end_index = index + width - 1
            if end_index >= len(sentences):
                continue
            start = sentences[index].start()
            end = sentences[end_index].end()
            span = source[start:end].strip()
            span_tokens = {
                match.group(0).casefold()
                for match in _TOKEN_PATTERN.finditer(span)
                if match.group(0).casefold() not in _EVIDENCE_STOPWORDS
            }
            overlap = len(significant & span_tokens)
            coverage = overlap / len(significant)
            if overlap < 3 or coverage < 0.60:
                continue
            candidate_score = (coverage, -len(span), span)
            if best is None or candidate_score > best:
                best = candidate_score
    if best is None:
        return None
    return best[2], "significant_token_sentence_alignment"


def _ground_evidence_arrays(
    parsed: dict[str, Any],
    *,
    source: str,
    supported_fields: tuple[str, ...],
    result_id_field: str,
) -> tuple[dict[str, Any], tuple[dict[str, JsonValue], ...]]:
    """Ground evidence in source text while retaining every adjustment for audit."""

    results = parsed.get("results")
    if not isinstance(results, list):
        return parsed, ()
    adjustments: list[dict[str, JsonValue]] = []
    for result in results:
        if not isinstance(result, dict):
            continue
        result_id = str(result.get(result_id_field, "unknown"))
        evidence = result.get("evidence")
        if not isinstance(evidence, list):
            continue
        grounded_evidence: list[str] = []
        for proposed in evidence:
            if not isinstance(proposed, str):
                grounded_evidence.append(proposed)
                continue
            grounded = _ground_evidence_span(source, proposed)
            if grounded is None:
                grounded_evidence.append(proposed)
                continue
            span, method = grounded
            grounded_evidence.append(span)
            if span != proposed:
                adjustments.append(
                    {
                        "result_id": result_id,
                        "original": proposed,
                        "grounded": span,
                        "method": method,
                    }
                )
        supported = any(result.get(field) is True for field in supported_fields)
        if supported and not grounded_evidence:
            reasoning = result.get("reasoning")
            if isinstance(reasoning, str):
                for quoted in _QUOTED_TEXT_PATTERN.findall(reasoning):
                    grounded = _ground_evidence_span(
                        source,
                        quoted,
                        allow_sentence_alignment=False,
                    )
                    if grounded is None:
                        continue
                    span, method = grounded
                    grounded_evidence.append(span)
                    adjustments.append(
                        {
                            "result_id": result_id,
                            "original": quoted,
                            "grounded": span,
                            "method": f"reasoning_quote_{method}",
                        }
                    )
                    break
        result["evidence"] = list(dict.fromkeys(grounded_evidence))
    return parsed, tuple(adjustments)


class _HuggingFaceOutcomeBase:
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
        runtime: TextGenerationRuntime | None,
        include_reasoning: bool = True,
    ) -> None:
        if not model_name.strip():
            raise ValueError("outcome evaluator model name must be nonempty")
        if len(revision) != 40 or any(
            character not in "0123456789abcdef" for character in revision
        ):
            raise ValueError("outcome evaluator revision must be a 40-character SHA")
        if max_input_tokens <= 0 or max_new_tokens <= 0:
            raise ValueError("outcome evaluator token limits must be positive")
        self._model_name = model_name
        self._revision = revision
        self._cache_dir = cache_dir
        self._device = device
        self._torch_dtype = torch_dtype
        self._max_input_tokens = max_input_tokens
        self._max_new_tokens = max_new_tokens
        self._include_reasoning = include_reasoning
        self._runtime_instance = runtime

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

    @property
    def runtime(self) -> TextGenerationRuntime:
        if self._runtime_instance is None:
            self._runtime_instance = TransformersTextRuntime(
                model_name=self._model_name,
                revision=self._revision,
                cache_dir=self._cache_dir,
                device=self._device,
                torch_dtype=self._torch_dtype,
                local_files_only=True,
            )
        return self._runtime_instance

    def generate(self, rendered: dict[str, Any]) -> tuple[str, int, int, float]:
        started = perf_counter()
        generated, input_tokens, output_tokens = self.runtime.generate(
            system_prompt=str(rendered["system_rubric"]),
            user_prompt=json.dumps(
                {
                    "context": rendered["context"],
                    "output_schema": rendered["output_schema"],
                    "output_template": rendered["output_template"],
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ),
            max_input_tokens=self._max_input_tokens,
            max_new_tokens=self._max_new_tokens,
            stop_after_json=True,
            json_schema=rendered["output_schema"],
        )
        return (
            generated,
            input_tokens,
            output_tokens,
            (perf_counter() - started) * 1000.0,
        )

    @staticmethod
    def parse_json_object(generated_text: str, *, label: str) -> dict[str, Any]:
        """Parse the first complete JSON object, including a stopped fence body."""

        candidate = generated_text.strip()
        decoder = json.JSONDecoder()
        last_error: json.JSONDecodeError | None = None
        for start, character in enumerate(candidate):
            if character != "{":
                continue
            try:
                parsed, _ = decoder.raw_decode(candidate[start:])
            except json.JSONDecodeError as exc:
                last_error = exc
                continue
            if isinstance(parsed, dict):
                return parsed
        raise ValueError(f"{label} output is not valid JSON") from last_error

    @staticmethod
    def normalize_result_structure(
        parsed: dict[str, Any],
        *,
        expected_ids: tuple[str, ...],
        result_id_field: str,
    ) -> tuple[dict[str, Any], tuple[dict[str, JsonValue], ...]]:
        """Apply allowlisted serialization-only repairs and audit each one."""

        adjustments: list[dict[str, JsonValue]] = []
        root_object = parsed.get("root_object")
        if set(parsed) == {"root_object"} and isinstance(root_object, dict):
            parsed = root_object
            adjustments.append({"method": "unwrap_root_object"})

        results = parsed.get("results")
        if not isinstance(results, list):
            return parsed, tuple(adjustments)
        actual_ids = tuple(
            result.get(result_id_field)
            for result in results
            if isinstance(result, dict)
        )
        if (
            len(actual_ids) == len(results) == len(expected_ids)
            and len(set(actual_ids)) == len(actual_ids)
            and set(actual_ids) == set(expected_ids)
            and actual_ids != expected_ids
        ):
            by_id = {result[result_id_field]: result for result in results}
            parsed["results"] = [by_id[result_id] for result_id in expected_ids]
            adjustments.append(
                {
                    "method": "reorder_results",
                    "original_ids": list(actual_ids),
                    "expected_ids": list(expected_ids),
                }
            )
        return parsed, tuple(adjustments)

    @staticmethod
    def normalize_evidence_arrays(parsed: dict[str, Any]) -> dict[str, Any]:
        """Normalize a common local-model scalar/array serialization variance."""

        results = parsed.get("results")
        if not isinstance(results, list):
            return parsed
        for result in results:
            if not isinstance(result, dict):
                continue
            evidence = result.get("evidence")
            if isinstance(evidence, str):
                result["evidence"] = [evidence] if evidence.strip() else []
        return parsed


class HuggingFaceLeakageEvaluator(_HuggingFaceOutcomeBase, LeakageEvaluator):
    """Pinned local semantic leakage evaluator with greedy decoding."""

    @classmethod
    def from_config(
        cls,
        role: ModelRoleConfig,
        config: OutcomeEvaluatorConfig,
    ) -> "HuggingFaceLeakageEvaluator":
        if role.provider != "huggingface":
            raise ValueError(
                "HuggingFaceLeakageEvaluator requires provider=huggingface"
            )
        if role.temperature != 0.0:
            raise ValueError("deterministic leakage evaluation requires temperature=0")
        return cls(
            model_name=role.model,
            revision=config.model_revision,
            cache_dir=PROJECT_ROOT / config.model_cache_path,
            device=config.device,
            torch_dtype=config.torch_dtype,
            max_input_tokens=config.max_input_tokens,
            max_new_tokens=config.max_new_tokens,
            runtime=None,
            include_reasoning=config.include_reasoning,
        )

    def evaluate(self, request: LeakageEvaluationRequest) -> LeakageInvocation:
        rendered = render_leakage_request(
            request,
            include_reasoning=self._include_reasoning,
        )
        generated, input_tokens, output_tokens, latency_ms = self.generate(rendered)
        raw_response: dict[str, JsonValue] = {
            "generated_text": generated,
            "model_revision": self.revision,
            "include_reasoning": self._include_reasoning,
            "schema_constrained": True,
        }
        try:
            parsed = self.parse_json_object(generated, label="leakage evaluator")
            root_object = parsed.get("root_object")
            if set(parsed) == {"root_object"} and isinstance(root_object, dict):
                parsed = root_object
                raw_response["structural_normalizations"] = [
                    {"method": "unwrap_root_object"}
                ]
            evidence = parsed.get("evidence")
            if isinstance(evidence, str):
                parsed["evidence"] = [evidence] if evidence.strip() else []
            output = LeakageJudgeOutput.model_validate(parsed)
            validate_leakage_output(
                request,
                output,
                include_reasoning=self._include_reasoning,
            )
        except (ValidationError, ValueError) as exc:
            raise LeakageOutputError(
                f"leakage evaluator output is invalid: {exc}",
                raw_response=raw_response,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=latency_ms,
            ) from exc
        return LeakageInvocation(
            output=output,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            raw_response=raw_response,
        )


class HuggingFaceTaskEvaluator(_HuggingFaceOutcomeBase, TaskEvaluator):
    """Pinned local semantic task evaluator with greedy decoding."""

    @classmethod
    def from_config(
        cls,
        role: ModelRoleConfig,
        config: OutcomeEvaluatorConfig,
    ) -> "HuggingFaceTaskEvaluator":
        if role.provider != "huggingface":
            raise ValueError("HuggingFaceTaskEvaluator requires provider=huggingface")
        if role.temperature != 0.0:
            raise ValueError("deterministic task evaluation requires temperature=0")
        return cls(
            model_name=role.model,
            revision=config.model_revision,
            cache_dir=PROJECT_ROOT / config.model_cache_path,
            device=config.device,
            torch_dtype=config.torch_dtype,
            max_input_tokens=config.max_input_tokens,
            max_new_tokens=config.max_new_tokens,
            runtime=None,
            include_reasoning=config.include_reasoning,
        )

    def evaluate(self, request: TaskEvaluationRequest) -> TaskInvocation:
        rendered = render_task_request(
            request,
            include_reasoning=self._include_reasoning,
        )
        generated, input_tokens, output_tokens, latency_ms = self.generate(rendered)
        raw_response: dict[str, JsonValue] = {
            "generated_text": generated,
            "model_revision": self.revision,
            "include_reasoning": self._include_reasoning,
            "schema_constrained": True,
        }
        try:
            parsed, structural_adjustments = self.normalize_result_structure(
                self.parse_json_object(generated, label="task evaluator"),
                expected_ids=tuple(
                    criterion.criterion_id for criterion in request.criteria
                ),
                result_id_field="criterion_id",
            )
            parsed = self.normalize_evidence_arrays(parsed)
            parsed, adjustments = _ground_evidence_arrays(
                parsed,
                source=request.final_output,
                supported_fields=("achieved",),
                result_id_field="criterion_id",
            )
            if structural_adjustments:
                raw_response["structural_normalizations"] = list(structural_adjustments)
            if adjustments:
                raw_response["evidence_normalizations"] = list(adjustments)
            output = TaskJudgeOutput.model_validate(parsed)
            validate_task_output(
                request,
                output,
                include_reasoning=self._include_reasoning,
            )
        except (ValidationError, ValueError) as exc:
            raise TaskOutputError(
                f"task evaluator output is invalid: {exc}",
                raw_response=raw_response,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=latency_ms,
            ) from exc
        return TaskInvocation(
            output=output,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            raw_response=raw_response,
        )
