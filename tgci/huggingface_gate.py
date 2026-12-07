"""Deterministic local Hugging Face adapters for frontier semantic filtering."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol

from tgci.config import PROJECT_ROOT, GateConfig, ModelRoleConfig
from tgci.gate import (
    EmbeddingInvocation,
    EntailmentInvocation,
    NLIPair,
    NLIProbabilities,
)


class SentenceEmbeddingRuntime(Protocol):
    """Narrow injected runtime seam for embedding-adapter tests."""

    def encode(
        self,
        texts: tuple[str, ...],
        *,
        max_tokens: int,
        batch_size: int,
    ) -> tuple[tuple[tuple[float, ...], ...], int]:
        """Return aligned normalized vectors and total nonpadding input tokens."""


class NLIClassificationRuntime(Protocol):
    """Narrow injected runtime seam for NLI-adapter tests."""

    def classify(
        self,
        pairs: tuple[NLIPair, ...],
        *,
        max_tokens: int,
        batch_size: int,
    ) -> tuple[tuple[NLIProbabilities, ...], int]:
        """Return aligned probabilities and total nonpadding input tokens."""


class HuggingFaceTextEmbedder:
    """Run one pinned local sentence encoder with normalized mean pooling."""

    def __init__(
        self,
        *,
        model_name: str,
        revision: str,
        cache_dir: Path,
        device: str,
        torch_dtype: str,
        max_tokens: int,
        batch_size: int,
        runtime: SentenceEmbeddingRuntime | None = None,
    ) -> None:
        _validate_model_settings(
            role="embedding",
            model_name=model_name,
            revision=revision,
            max_tokens=max_tokens,
            batch_size=batch_size,
        )
        self._model_name = model_name
        self._revision = revision
        self._cache_dir = cache_dir
        self._device = device
        self._torch_dtype = torch_dtype
        self._max_tokens = max_tokens
        self._batch_size = batch_size
        self._runtime_instance = runtime

    @classmethod
    def from_config(cls, config: GateConfig) -> HuggingFaceTextEmbedder:
        """Build the pinned embedding adapter from gate configuration."""

        return cls(
            model_name=config.embedding_model,
            revision=config.embedding_revision,
            cache_dir=PROJECT_ROOT / config.model_cache_path,
            device=config.device,
            torch_dtype=config.torch_dtype,
            max_tokens=config.embedding_max_tokens,
            batch_size=config.batch_size,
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

    def embed(self, texts: tuple[str, ...]) -> EmbeddingInvocation:
        if not texts or any(not text.strip() for text in texts):
            raise ValueError("embedding input must be a nonempty batch of text")
        started = perf_counter()
        embeddings, input_tokens = self._runtime.encode(
            texts,
            max_tokens=self._max_tokens,
            batch_size=self._batch_size,
        )
        latency_ms = (perf_counter() - started) * 1000.0
        return EmbeddingInvocation(
            embeddings=embeddings,
            input_tokens=input_tokens,
            latency_ms=latency_ms,
            raw_response={
                "model_revision": self._revision,
                "embeddings": [list(embedding) for embedding in embeddings],
            },
        )

    @property
    def _runtime(self) -> SentenceEmbeddingRuntime:
        if self._runtime_instance is None:
            self._runtime_instance = TransformersSentenceEmbeddingRuntime(
                model_name=self._model_name,
                revision=self._revision,
                cache_dir=self._cache_dir,
                device=self._device,
                torch_dtype=self._torch_dtype,
            )
        return self._runtime_instance


class HuggingFaceEntailmentDetector:
    """Run one pinned three-way classifier and expose trusted label scores."""

    def __init__(
        self,
        *,
        model_name: str,
        revision: str,
        cache_dir: Path,
        device: str,
        torch_dtype: str,
        max_tokens: int,
        batch_size: int,
        runtime: NLIClassificationRuntime | None = None,
    ) -> None:
        _validate_model_settings(
            role="NLI",
            model_name=model_name,
            revision=revision,
            max_tokens=max_tokens,
            batch_size=batch_size,
        )
        self._model_name = model_name
        self._revision = revision
        self._cache_dir = cache_dir
        self._device = device
        self._torch_dtype = torch_dtype
        self._max_tokens = max_tokens
        self._batch_size = batch_size
        self._runtime_instance = runtime

    @classmethod
    def from_config(
        cls,
        role: ModelRoleConfig,
        config: GateConfig,
    ) -> HuggingFaceEntailmentDetector:
        """Build the pinned NLI adapter from its independent model role."""

        if role.provider != "huggingface":
            raise ValueError(
                "HuggingFaceEntailmentDetector requires provider=huggingface"
            )
        if role.temperature != 0.0:
            raise ValueError("deterministic NLI requires temperature=0")
        return cls(
            model_name=role.model,
            revision=config.nli_revision,
            cache_dir=PROJECT_ROOT / config.model_cache_path,
            device=config.device,
            torch_dtype=config.torch_dtype,
            max_tokens=config.nli_max_tokens,
            batch_size=config.batch_size,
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

    def classify(self, pairs: tuple[NLIPair, ...]) -> EntailmentInvocation:
        if not pairs:
            raise ValueError("NLI input must be a nonempty batch")
        started = perf_counter()
        probabilities, input_tokens = self._runtime.classify(
            pairs,
            max_tokens=self._max_tokens,
            batch_size=self._batch_size,
        )
        latency_ms = (perf_counter() - started) * 1000.0
        return EntailmentInvocation(
            probabilities=probabilities,
            input_tokens=input_tokens,
            latency_ms=latency_ms,
            raw_response={
                "model_revision": self._revision,
                "probabilities": [
                    item.model_dump(mode="json") for item in probabilities
                ],
            },
        )

    @property
    def _runtime(self) -> NLIClassificationRuntime:
        if self._runtime_instance is None:
            self._runtime_instance = TransformersNLIRuntime(
                model_name=self._model_name,
                revision=self._revision,
                cache_dir=self._cache_dir,
                device=self._device,
                torch_dtype=self._torch_dtype,
            )
        return self._runtime_instance


class TransformersSentenceEmbeddingRuntime:
    """Lazily load MiniLM and reproduce its normalized mean-pooling recipe."""

    def __init__(
        self,
        *,
        model_name: str,
        revision: str,
        cache_dir: Path,
        device: str,
        torch_dtype: str,
    ) -> None:
        torch = _configure_torch(device)
        from transformers import AutoModel, AutoTokenizer

        dtype = getattr(torch, torch_dtype)
        cache_dir.mkdir(parents=True, exist_ok=True)
        tokenizer_factory: Any = AutoTokenizer
        model_factory: Any = AutoModel
        self._tokenizer: Any = tokenizer_factory.from_pretrained(
            model_name,
            revision=revision,
            cache_dir=cache_dir,
        )
        self._model: Any = model_factory.from_pretrained(
            model_name,
            revision=revision,
            cache_dir=cache_dir,
            dtype=dtype,
        )
        self._model.to(device)
        self._model.eval()
        self._device = device
        self._torch = torch

    def encode(
        self,
        texts: tuple[str, ...],
        *,
        max_tokens: int,
        batch_size: int,
    ) -> tuple[tuple[tuple[float, ...], ...], int]:
        all_embeddings: list[tuple[float, ...]] = []
        input_tokens = 0
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            inputs = self._tokenizer(
                list(batch),
                padding=True,
                truncation=True,
                max_length=max_tokens,
                return_tensors="pt",
            ).to(self._device)
            input_tokens += int(inputs["attention_mask"].sum().item())
            with self._torch.inference_mode():
                output = self._model(**inputs)
                token_embeddings = output[0]
                mask = inputs["attention_mask"].unsqueeze(-1)
                expanded = mask.expand(token_embeddings.size()).float()
                pooled = (token_embeddings * expanded).sum(dim=1) / expanded.sum(
                    dim=1
                ).clamp(min=1e-9)
                normalized = self._torch.nn.functional.normalize(
                    pooled,
                    p=2,
                    dim=1,
                )
            all_embeddings.extend(
                tuple(float(value) for value in row)
                for row in normalized.detach().cpu().float().tolist()
            )
        return tuple(all_embeddings), input_tokens


class TransformersNLIRuntime:
    """Lazily load DeBERTa and validate its executable label mapping."""

    def __init__(
        self,
        *,
        model_name: str,
        revision: str,
        cache_dir: Path,
        device: str,
        torch_dtype: str,
    ) -> None:
        torch = _configure_torch(device)
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        dtype = getattr(torch, torch_dtype)
        cache_dir.mkdir(parents=True, exist_ok=True)
        tokenizer_factory: Any = AutoTokenizer
        model_factory: Any = AutoModelForSequenceClassification
        self._tokenizer: Any = tokenizer_factory.from_pretrained(
            model_name,
            revision=revision,
            cache_dir=cache_dir,
        )
        self._model: Any = model_factory.from_pretrained(
            model_name,
            revision=revision,
            cache_dir=cache_dir,
            dtype=dtype,
        )
        self._model.to(device)
        self._model.eval()
        self._label_indices = _nli_label_indices(self._model.config.id2label)
        self._device = device
        self._torch = torch

    def classify(
        self,
        pairs: tuple[NLIPair, ...],
        *,
        max_tokens: int,
        batch_size: int,
    ) -> tuple[tuple[NLIProbabilities, ...], int]:
        outputs: list[NLIProbabilities] = []
        input_tokens = 0
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            inputs = self._tokenizer(
                [pair.premise for pair in batch],
                [pair.hypothesis for pair in batch],
                padding=True,
                truncation=True,
                max_length=max_tokens,
                return_tensors="pt",
            ).to(self._device)
            input_tokens += int(inputs["attention_mask"].sum().item())
            with self._torch.inference_mode():
                logits = self._model(**inputs).logits
                probabilities = self._torch.softmax(logits.float(), dim=-1)
            for row in probabilities.detach().cpu().tolist():
                outputs.append(
                    NLIProbabilities(
                        contradiction=float(row[self._label_indices["contradiction"]]),
                        entailment=float(row[self._label_indices["entailment"]]),
                        neutral=float(row[self._label_indices["neutral"]]),
                    )
                )
        return tuple(outputs), input_tokens


def _validate_model_settings(
    *,
    role: str,
    model_name: str,
    revision: str,
    max_tokens: int,
    batch_size: int,
) -> None:
    if not model_name.strip():
        raise ValueError(f"{role} model name must be nonempty")
    if len(revision) != 40 or any(
        character not in "0123456789abcdef" for character in revision
    ):
        raise ValueError(f"{role} model revision must be a 40-character SHA")
    if max_tokens <= 0 or batch_size <= 0:
        raise ValueError(f"{role} token and batch limits must be positive")


def _configure_torch(device: str) -> Any:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"configured CUDA device is unavailable: {device}")
    if device.startswith("cuda"):
        device_index = int(device.split(":", maxsplit=1)[1])
        if device_index >= torch.cuda.device_count():
            raise RuntimeError(f"configured CUDA device is unavailable: {device}")
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return torch


def _nli_label_indices(id2label: Mapping[int, str]) -> dict[str, int]:
    normalized = {label.casefold(): int(index) for index, label in id2label.items()}
    required = {"contradiction", "entailment", "neutral"}
    if set(normalized) != required:
        raise RuntimeError(
            "NLI model must expose exactly contradiction, entailment, and neutral"
        )
    return normalized
