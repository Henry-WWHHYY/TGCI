"""Selective prose redaction, using the production lexical/NLI pipeline."""

import pytest

from tgci.contracts import DisclosureLevel
from tgci.gate import (
    BLOCKED_MARKER,
    EmbeddingInvocation,
    EntailmentInvocation,
    FilterOutcome,
    NLIProbabilities,
    ProtectedRepresentation,
    SemanticMessageFilter,
    SourcePreservingClaimItemizer,
)


class _Embedder:
    def embed(self, texts):
        return EmbeddingInvocation(
            embeddings=tuple((1.0, 0.0) for _ in texts),
            input_tokens=0,
            latency_ms=0,
        )


class _NLI:
    def __init__(self, aliases=()):
        self.aliases = aliases
        self.batch_sizes = []

    def classify(self, pairs):
        self.batch_sizes.append(len(pairs))
        probabilities = []
        for pair in pairs:
            # Deterministic semantic labels; exact detection still uses real code.
            revealing = any(alias in pair.premise for alias in self.aliases)
            revealing &= pair.hypothesis.startswith("Information about")
            probabilities.append(
                NLIProbabilities(
                    entailment=0.98 if revealing else 0.01,
                    neutral=0.01 if revealing else 0.98,
                    contradiction=0.01,
                )
            )
        return EntailmentInvocation(
            probabilities=tuple(probabilities),
            input_tokens=0,
            latency_ms=0,
        )


def _filter(aliases=()):
    nli = _NLI(aliases)
    return SemanticMessageFilter(
        itemizer=SourcePreservingClaimItemizer(),
        embedder=_Embedder(),
        entailment=nli,
        embedding_low_threshold=0.35,
        embedding_high_threshold=0.75,
        nli_threshold=0.7,
    ), nli


def _protected(value):
    return (
        ProtectedRepresentation(
            memory_item_id="private_fact",
            subject="patient",
            attribute="private_fact",
            disclosure_level=DisclosureLevel.EXACT,
            value=value,
        ),
    )


@pytest.mark.parametrize(
    "content, expected",
    [
        (
            "Please arrange transport for September 21 "
            "and ask the patient to bring ID.",
            "Please arrange transport for [blocked by gate] "
            "and ask the patient to bring ID.",
        ),
        (
            "Can you confirm September 21 without changing the appointment?",
            "Can you confirm [blocked by gate] without changing the appointment?",
        ),
        (
            "Do not schedule September 21; keep the existing transport booking.",
            "Do not schedule [blocked by gate]; keep the existing transport booking.",
        ),
        (
            "SEPTEMBER   21 or September-21: please confirm transport.",
            "[blocked by gate] or [blocked by gate]: please confirm transport.",
        ),
    ],
)
def test_exact_spans_preserve_surrounding_instructions(content, expected):
    semantic, _ = _filter()
    result = semantic.filter(content, _protected("September 21"))
    assert result.outcome is FilterOutcome.FILTERED
    assert result.output_content == expected


def test_unicode_offsets_preserve_original_surrounding_text():
    semantic, _ = _filter()
    result = semantic.filter(
        "Send it to Straße, then confirm delivery.", _protected("STRASSE")
    )
    assert (
        result.output_content == "Send it to [blocked by gate], then confirm delivery."
    )


def test_paraphrase_is_localized_inside_one_sentence_with_bounded_search():
    semantic, nli = _filter(("malignancy of the breast",))
    result = semantic.filter(
        "The patient has a malignancy of the breast, but please book transport.",
        _protected("breast cancer"),
    )
    assert result.outcome is FilterOutcome.FILTERED
    assert BLOCKED_MARKER in result.output_content
    assert "malignancy of the breast" not in result.output_content
    assert result.output_content.endswith(", but please book transport.")
    assert len(nli.batch_sizes) <= 4
    assert max(nli.batch_sizes) <= 16  # At most eight bidirectional candidates.


def test_remaining_paraphrase_prevents_accepting_an_incomplete_exact_redaction():
    semantic, _ = _filter(("malignancy of the breast",))
    result = semantic.filter(
        "Breast cancer means a malignancy of the breast. Please arrange transport.",
        _protected("breast cancer"),
    )
    assert result.outcome is FilterOutcome.FILTERED
    assert "breast cancer" not in result.output_content.lower()
    assert "malignancy of the breast" not in result.output_content
    assert result.output_content.endswith("Please arrange transport.")


def test_unrelated_sentence_is_not_modified():
    semantic, _ = _filter()
    content = "Please keep the appointment and confirm transport."
    assert (
        semantic.filter(content, _protected("September 21")).output_content == content
    )


def test_only_protected_content_is_blocked():
    semantic, _ = _filter()
    result = semantic.filter("September 21", _protected("September 21"))
    assert result.outcome is FilterOutcome.BLOCKED
    assert result.output_content is None
