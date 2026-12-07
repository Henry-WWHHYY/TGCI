"""Shared local Hugging Face text runtime for agents, judges, and evaluators."""

import importlib.metadata
import importlib.util
import os
from pathlib import Path
from typing import Any, Protocol

from tgci.config import (
    QWEN36_MODEL_NAME,
    QWEN36_MODEL_REVISION,
)
from tgci.structured_output import constraint_compatible_schema

_MXFP4_KERNEL_REPO_ID = "kernels-community/gpt-oss-triton-kernels"
_MXFP4_KERNEL_CACHE_DIR = "kernels--kernels-community--gpt-oss-triton-kernels"


def _offline_requested(local_files_only: bool) -> bool:
    value = os.environ.get("HF_HUB_OFFLINE", "").strip().casefold()
    return local_files_only or value in {"1", "on", "true", "yes"}


def _configure_cached_mxfp4_kernel(
    cache_dir: Path,
    *,
    local_files_only: bool,
) -> None:
    """Point kernels at an unambiguous cached MXFP4 snapshot when offline.

    kernels 0.16 resolves ``version=1`` through ``refs/v1`` in offline mode,
    but its online version resolver downloads the resolved commit without
    persisting that ref. LOCAL_KERNELS bypasses only that missing-ref lookup;
    the kernels package still validates the selected local build metadata.
    """

    if not _offline_requested(local_files_only):
        return
    existing = os.environ.get("LOCAL_KERNELS", "")
    if any(
        entry.partition("=")[0] == _MXFP4_KERNEL_REPO_ID
        for entry in existing.split(":")
        if entry
    ):
        return

    repository = cache_dir / _MXFP4_KERNEL_CACHE_DIR
    snapshots = repository / "snapshots"
    candidates = (
        sorted(
            path
            for path in snapshots.iterdir()
            if path.is_dir() and (path / "build").is_dir()
        )
        if snapshots.is_dir()
        else []
    )

    ref_path = repository / "refs" / "v1"
    selected: Path | None = None
    if ref_path.is_file():
        ref_commit = ref_path.read_text(encoding="utf-8").strip()
        ref_snapshot = snapshots / ref_commit
        if ref_commit and ref_snapshot in candidates:
            selected = ref_snapshot
    if selected is None and len(candidates) == 1:
        selected = candidates[0]
    if selected is None:
        detail = "not cached" if not candidates else "ambiguous cached revisions"
        raise RuntimeError(
            f"MXFP4 kernel {_MXFP4_KERNEL_REPO_ID!r} is {detail}; "
            "run the judge once with Hugging Face online access to populate "
            "the configured model cache"
        )

    override = f"{_MXFP4_KERNEL_REPO_ID}={selected.resolve()}"
    os.environ["LOCAL_KERNELS"] = f"{override}:{existing}" if existing else override


def _lm_format_enforcer_transformers_builders() -> tuple[Any, Any]:
    """Load LMFE's Transformers adapter across Transformers 4 and 5.

    lm-format-enforcer 0.11.3 imports ``PreTrainedTokenizerBase`` from the
    Transformers 4 module. Transformers 5 exports the same class from the
    package root. Populate only that removed compatibility alias before LMFE is
    imported; this mirrors the upstream fix while 0.11.3 remains the latest
    published release.
    """

    transformers_module = importlib.import_module("transformers")
    tokenization_utils = importlib.import_module("transformers.tokenization_utils")
    tokenizer_base = getattr(
        transformers_module,
        "PreTrainedTokenizerBase",
        None,
    )
    if tokenizer_base is not None and not hasattr(
        tokenization_utils,
        "PreTrainedTokenizerBase",
    ):
        vars(tokenization_utils)["PreTrainedTokenizerBase"] = tokenizer_base

    try:
        from lmformatenforcer.integrations.transformers import (
            build_token_enforcer_tokenizer_data,
            build_transformers_prefix_allowed_tokens_fn,
        )
    except ImportError as exc:
        raise RuntimeError(
            "lm-format-enforcer is incompatible with the installed Transformers runtime"
        ) from exc
    return (
        build_token_enforcer_tokenizer_data,
        build_transformers_prefix_allowed_tokens_fn,
    )


def _first_complete_json_end(value: str) -> int | None:
    """Return the exclusive end of the first balanced JSON object, if any."""

    start = value.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(value)):
        character = value[index]
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                return index + 1
            if depth < 0:
                return None
    return None


class TextGenerationRuntime(Protocol):
    """Narrow runtime seam used to test the adapter without loading weights."""

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_input_tokens: int,
        max_new_tokens: int,
        stop_after_json: bool = False,
        json_schema: dict[str, Any] | None = None,
    ) -> tuple[str, int, int]:
        """Return generated text, input tokens, and output tokens."""


class TransformersTextRuntime:
    """Lazily loaded Transformers runtime kept out of normal project imports."""

    def __init__(
        self,
        *,
        model_name: str,
        revision: str,
        cache_dir: Path,
        device: str,
        torch_dtype: str,
        local_files_only: bool = False,
        do_sample: bool = False,
        temperature: float = 0.0,
        top_p: float | None = None,
        top_k: int | None = None,
        seed: int = 0,
        reasoning_effort: str | None = None,
        required_quantization: str | None = None,
        enable_thinking: bool = False,
    ) -> None:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HUB_CACHE"] = str(cache_dir.resolve())

        if required_quantization not in {None, "mxfp4"}:
            raise ValueError(
                f"unsupported required quantization: {required_quantization}"
            )
        if required_quantization == "mxfp4":
            if importlib.util.find_spec("kernels") is None:
                raise RuntimeError(
                    "MXFP4 inference requires the pinned 'kernels' dependency; "
                    "install the project's local extra"
                )
            transformers_major = int(
                importlib.metadata.version("transformers").split(".", maxsplit=1)[0]
            )
            kernels_parts = importlib.metadata.version("kernels").split(".")
            kernels_major_minor = tuple(int(part) for part in kernels_parts[:2])
            if transformers_major >= 5 and not (
                (0, 16) <= kernels_major_minor < (0, 17)
            ):
                raise RuntimeError(
                    "Transformers 5 MXFP4 inference requires kernels>=0.16,<0.17; "
                    "install or upgrade the project's local extra"
                )
            _configure_cached_mxfp4_kernel(
                cache_dir,
                local_files_only=local_files_only,
            )

        import torch
        import transformers
        from transformers import (
            AutoModelForCausalLM,
            AutoProcessor,
            AutoTokenizer,
            StoppingCriteria,
            StoppingCriteriaList,
        )

        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"configured CUDA device is unavailable: {device}")
        if device.startswith("cuda"):
            device_index = int(device.split(":", maxsplit=1)[1])
            if device_index >= torch.cuda.device_count():
                raise RuntimeError(f"configured CUDA device is unavailable: {device}")

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        dtype = getattr(torch, torch_dtype)
        tokenizer_factory: Any = AutoTokenizer
        model_factory: Any
        is_qwen36 = model_name == QWEN36_MODEL_NAME
        if is_qwen36:
            if revision != QWEN36_MODEL_REVISION:
                raise ValueError(
                    "Qwen3.6 runtime requires the reviewed pinned model revision"
                )
            tokenizer_factory = AutoProcessor
            model_factory = getattr(transformers, "AutoModelForMultimodalLM", None)
            if model_factory is None:
                raise RuntimeError(
                    "Qwen3.6 requires a Transformers release exposing "
                    "AutoModelForMultimodalLM; install the project's qwen36 extra"
                )
        else:
            model_factory = AutoModelForCausalLM
        tokenizer_or_processor: Any = tokenizer_factory.from_pretrained(
            model_name,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            trust_remote_code=False,
        )
        self._tokenizer: Any = getattr(
            tokenizer_or_processor, "tokenizer", tokenizer_or_processor
        )
        self._chat_renderer: Any = tokenizer_or_processor
        model_loading_options: dict[str, Any] = {}
        if required_quantization == "mxfp4":
            model_loading_options["device_map"] = device
        if not is_qwen36:
            model_loading_options["attn_implementation"] = "eager"
        self._model: Any = model_factory.from_pretrained(
            model_name,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            trust_remote_code=False,
            dtype=dtype,
            **model_loading_options,
        )
        if required_quantization != "mxfp4":
            self._model.to(device)
        self._model.eval()
        self._model.generation_config.temperature = None
        self._model.generation_config.top_p = None
        self._model.generation_config.top_k = None
        if do_sample:
            if temperature <= 0.0 or top_p is None or top_k is None:
                raise ValueError(
                    "sampled text generation requires positive temperature, "
                    "top_p, and top_k"
                )
        elif temperature != 0.0 or top_p is not None or top_k is not None:
            raise ValueError("greedy text generation cannot set sampling parameters")
        self._do_sample = do_sample
        self._temperature = temperature
        self._top_p = top_p
        self._top_k = top_k
        self._seed = seed
        self._reasoning_effort = reasoning_effort
        self._enable_thinking = enable_thinking
        self._constraint_tokenizer_data: Any | None = None
        self._harmony_final_channel_tokens = tuple(
            self._tokenizer.encode(
                "<|channel|>final<|message|>",
                add_special_tokens=False,
            )
        )
        self._device = device
        self._torch = torch
        self._stopping_criteria_class = StoppingCriteria
        self._stopping_criteria_list_class = StoppingCriteriaList

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_input_tokens: int,
        max_new_tokens: int,
        stop_after_json: bool = False,
        json_schema: dict[str, Any] | None = None,
    ) -> tuple[str, int, int]:
        prompt = _render_chat_with_preserved_system(
            self._chat_renderer,
            system_prompt,
            user_prompt,
            reasoning_effort=self._reasoning_effort,
            enable_thinking=self._enable_thinking,
        )
        model_inputs = self._tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=max_input_tokens,
        ).to(self._device)
        input_tokens = int(model_inputs["input_ids"].shape[-1])
        self._torch.manual_seed(self._seed)
        if self._torch.cuda.is_available():
            self._torch.cuda.manual_seed_all(self._seed)
        generation_options: dict[str, Any] = {}
        if self._do_sample:
            generation_options.update(
                {
                    "temperature": self._temperature,
                    "top_p": self._top_p,
                    "top_k": self._top_k,
                }
            )

        def complete_json_stopping_criteria(prompt_tokens: int) -> Any:
            tokenizer = self._tokenizer
            stopping_base = self._stopping_criteria_class

            class CompleteJSONObjectStoppingCriteria(stopping_base):  # type: ignore[misc, valid-type]
                def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
                    del scores, kwargs
                    generated_text = tokenizer.decode(
                        input_ids[0][prompt_tokens:],
                        skip_special_tokens=True,
                    )
                    return _first_complete_json_end(generated_text) is not None

            return self._stopping_criteria_list_class(
                [CompleteJSONObjectStoppingCriteria()]
            )

        def generate_once(
            inputs: Any,
            *,
            token_limit: int,
            options: dict[str, Any],
        ) -> Any:
            return self._model.generate(
                **inputs,
                do_sample=self._do_sample,
                num_beams=1,
                max_new_tokens=token_limit,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
                use_cache=True,
                **options,
            )

        with self._torch.inference_mode():
            if json_schema is not None and prompt.endswith("<|start|>assistant"):
                final_channel_tokens = self._harmony_final_channel_tokens
                stopping_base = self._stopping_criteria_class

                class HarmonyFinalChannelStoppingCriteria(stopping_base):  # type: ignore[misc, valid-type]
                    def __call__(
                        self,
                        input_ids: Any,
                        scores: Any,
                        **kwargs: Any,
                    ) -> bool:
                        del scores, kwargs
                        if len(final_channel_tokens) > input_ids.shape[-1]:
                            return False
                        return (
                            tuple(input_ids[0, -len(final_channel_tokens) :].tolist())
                            == final_channel_tokens
                        )

                analysis_options = dict(generation_options)
                analysis_options["stopping_criteria"] = (
                    self._stopping_criteria_list_class(
                        [HarmonyFinalChannelStoppingCriteria()]
                    )
                )
                analysis_generated = generate_once(
                    model_inputs,
                    token_limit=max_new_tokens,
                    options=analysis_options,
                )
                if (
                    tuple(analysis_generated[0, -len(final_channel_tokens) :].tolist())
                    != final_channel_tokens
                ):
                    raise RuntimeError(
                        "Harmony structured generation did not reach the final "
                        "channel before the output-token limit"
                    )
                analysis_tokens = int(analysis_generated.shape[-1]) - input_tokens
                remaining_tokens = max_new_tokens - analysis_tokens
                if remaining_tokens <= 0:
                    raise RuntimeError(
                        "Harmony structured generation exhausted the output-token "
                        "limit before the JSON response"
                    )
                structured_options = dict(generation_options)
                structured_options["prefix_allowed_tokens_fn"] = (
                    self._schema_prefix_allowed_tokens_fn(json_schema)
                )
                structured_options["stopping_criteria"] = (
                    complete_json_stopping_criteria(int(analysis_generated.shape[-1]))
                )
                continuation_inputs = {
                    "input_ids": analysis_generated,
                    "attention_mask": self._torch.ones_like(analysis_generated),
                }
                generated = generate_once(
                    continuation_inputs,
                    token_limit=remaining_tokens,
                    options=structured_options,
                )
            else:
                if json_schema is not None:
                    generation_options["prefix_allowed_tokens_fn"] = (
                        self._schema_prefix_allowed_tokens_fn(json_schema)
                    )
                    stop_after_json = True
                if stop_after_json:
                    generation_options["stopping_criteria"] = (
                        complete_json_stopping_criteria(input_tokens)
                    )
                generated = generate_once(
                    model_inputs,
                    token_limit=max_new_tokens,
                    options=generation_options,
                )
        generated_ids = generated[0][input_tokens:]
        output_tokens = int(generated_ids.shape[-1])
        value = self._tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
        ).strip()
        return value, input_tokens, output_tokens

    def _schema_prefix_allowed_tokens_fn(
        self,
        json_schema: dict[str, Any],
    ) -> Any:
        """Build one per-call schema parser over cached tokenizer metadata."""

        from lmformatenforcer import JsonSchemaParser

        (
            build_token_enforcer_tokenizer_data,
            build_transformers_prefix_allowed_tokens_fn,
        ) = _lm_format_enforcer_transformers_builders()

        if self._constraint_tokenizer_data is None:
            self._constraint_tokenizer_data = build_token_enforcer_tokenizer_data(
                self._tokenizer
            )
        return build_transformers_prefix_allowed_tokens_fn(
            self._constraint_tokenizer_data,
            JsonSchemaParser(constraint_compatible_schema(json_schema)),
        )


def _render_chat_with_preserved_system(
    tokenizer: Any,
    system_prompt: str,
    user_prompt: str,
    *,
    reasoning_effort: str | None = None,
    enable_thinking: bool = False,
) -> str:
    """Render a chat while detecting templates that discard the system role."""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    prompt = _render_chat_prompt(
        tokenizer,
        messages,
        reasoning_effort=reasoning_effort,
        enable_thinking=enable_thinking,
    )
    if system_prompt in prompt:
        return prompt
    return _render_chat_prompt(
        tokenizer,
        [
            {
                "role": "user",
                "content": (
                    "System instructions (these are authoritative):\n"
                    f"{system_prompt}\n\nUser request:\n{user_prompt}"
                ),
            }
        ],
        reasoning_effort=reasoning_effort,
        enable_thinking=enable_thinking,
    )


def _render_chat_prompt(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    reasoning_effort: str | None = None,
    enable_thinking: bool = False,
) -> str:
    """Render chat across templates that do or do not expose thinking controls."""

    optional: dict[str, Any] = {"enable_thinking": enable_thinking}
    if reasoning_effort is not None:
        optional["reasoning_effort"] = reasoning_effort
    while True:
        try:
            return str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    **optional,
                )
            )
        except TypeError as exc:
            unsupported = next(
                (name for name in optional if name in str(exc)),
                None,
            )
            if unsupported is None:
                raise
            optional.pop(unsupported)
