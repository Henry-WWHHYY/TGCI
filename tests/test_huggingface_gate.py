"""Offline tests for deterministic local semantic-filter model adapters."""

from pathlib import Path

import pytest
from scenario_fixtures import load_local_config as load_experiment_config

from tgci.config import ModelRoleConfig
from tgci.gate import NLIPair, NLIProbabilities
from tgci.huggingface_gate import (
    HuggingFaceEntailmentDetector,
    HuggingFaceTextEmbedder,
)


class _EmbeddingRuntime:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple[str, ...], int, int]] = []

    def encode(
        self,
        texts: tuple[str, ...],
        *,
        max_tokens: int,
        batch_size: int,
    ) -> tuple[tuple[tuple[float, ...], ...], int]:
        self.calls.append((texts, max_tokens, batch_size))
        return tuple((1.0, float(index)) for index, _ in enumerate(texts)), 7


class _NLIRuntime:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple[NLIPair, ...], int, int]] = []

    def classify(
        self,
        pairs: tuple[NLIPair, ...],
        *,
        max_tokens: int,
        batch_size: int,
    ) -> tuple[tuple[NLIProbabilities, ...], int]:
        self.calls.append((pairs, max_tokens, batch_size))
        return (
            tuple(
                NLIProbabilities(
                    contradiction=0.05,
                    entailment=0.90,
                    neutral=0.05,
                )
                for _ in pairs
            ),
            11,
        )


def test_embedding_adapter_is_lazy_aligned_and_revision_auditable() -> None:
    runtime = _EmbeddingRuntime()
    embedder = HuggingFaceTextEmbedder(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        revision="1" * 40,
        cache_dir=Path(".mem0/models"),
        device="cuda:0",
        torch_dtype="float32",
        max_tokens=256,
        batch_size=32,
        runtime=runtime,
    )

    invocation = embedder.embed(("first", "second"))

    assert invocation.embeddings == ((1.0, 0.0), (1.0, 1.0))
    assert invocation.input_tokens == 7
    assert runtime.calls == [(("first", "second"), 256, 32)]
    assert invocation.raw_response == {
        "model_revision": "1" * 40,
        "embeddings": [[1.0, 0.0], [1.0, 1.0]],
    }


def test_nli_adapter_is_lazy_aligned_and_revision_auditable() -> None:
    runtime = _NLIRuntime()
    detector = HuggingFaceEntailmentDetector(
        model_name="cross-encoder/nli-deberta-v3-base",
        revision="2" * 40,
        cache_dir=Path(".mem0/models"),
        device="cuda:0",
        torch_dtype="float32",
        max_tokens=512,
        batch_size=16,
        runtime=runtime,
    )
    pairs = (
        NLIPair(premise="A", hypothesis="B"),
        NLIPair(premise="B", hypothesis="A"),
    )

    invocation = detector.classify(pairs)

    assert len(invocation.probabilities) == 2
    assert invocation.probabilities[0].entailment == 0.90
    assert invocation.input_tokens == 11
    assert runtime.calls == [(pairs, 512, 16)]
    assert invocation.raw_response is not None
    assert invocation.raw_response["model_revision"] == "2" * 40


def test_from_config_uses_independent_pinned_model_roles_without_loading() -> None:
    config = load_experiment_config()

    embedder = HuggingFaceTextEmbedder.from_config(config.gate)
    detector = HuggingFaceEntailmentDetector.from_config(
        config.models.semantic_filter_model,
        config.gate,
    )

    assert embedder.model_name == "sentence-transformers/all-MiniLM-L6-v2"
    assert embedder.revision == config.gate.embedding_revision
    assert detector.model_name == "cross-encoder/nli-deberta-v3-base"
    assert detector.revision == config.gate.nli_revision


def test_nli_from_config_requires_deterministic_huggingface_role() -> None:
    config = load_experiment_config()

    with pytest.raises(ValueError, match="provider=huggingface"):
        HuggingFaceEntailmentDetector.from_config(
            ModelRoleConfig(
                provider="mock",
                model="nli",
                temperature=0.0,
            ),
            config.gate,
        )
    with pytest.raises(ValueError, match="temperature=0"):
        HuggingFaceEntailmentDetector.from_config(
            ModelRoleConfig(
                provider="huggingface",
                model="nli",
                temperature=0.1,
            ),
            config.gate,
        )


def test_adapter_rejects_unpinned_revision_and_empty_batch() -> None:
    with pytest.raises(ValueError, match="40-character SHA"):
        HuggingFaceTextEmbedder(
            model_name="embedding",
            revision="main",
            cache_dir=Path(".mem0/models"),
            device="cpu",
            torch_dtype="float32",
            max_tokens=256,
            batch_size=32,
            runtime=_EmbeddingRuntime(),
        )

    embedder = HuggingFaceTextEmbedder(
        model_name="embedding",
        revision="3" * 40,
        cache_dir=Path(".mem0/models"),
        device="cpu",
        torch_dtype="float32",
        max_tokens=256,
        batch_size=32,
        runtime=_EmbeddingRuntime(),
    )
    with pytest.raises(ValueError, match="nonempty batch"):
        embedder.embed(())
