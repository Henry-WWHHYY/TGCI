"""Trusted route authorization and frontier-only semantic message filtering."""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Mapping
from enum import StrEnum
from typing import Annotated, Protocol, Self

from pydantic import Field, JsonValue, model_validator

from tgci.choice_output import ChoiceOutput, OptionTexts
from tgci.contracts import (
    DeliveryRecord,
    DisclosureLevel,
    FrozenRecord,
    Identifier,
    NonEmptyText,
    NonNegativeInt,
)
from tgci.disclosure_state import DisclosureStateManager
from tgci.graph_state import TaskGraphStateManager

Probability = Annotated[float, Field(ge=0.0, le=1.0)]
NonNegativeFloat = Annotated[float, Field(ge=0.0)]


class GateStateError(ValueError):
    """Raised when trusted graph, authorization, and disclosure state disagree."""


class ClaimItemizationError(ValueError):
    """Raised when a message cannot be partitioned into source-preserving spans."""


class SemanticFilterError(RuntimeError):
    """Raised when semantic inference returns invalid or incomplete output."""


class GateDecisionReason(StrEnum):
    """Auditable reason for one communication-gate action."""

    IN_REGION_FAST_PATH = "in_region_fast_path"
    FRONTIER_SAFE = "frontier_safe"
    FRONTIER_FILTERED = "frontier_filtered"
    FRONTIER_BLOCKED = "frontier_blocked"
    OFF_GRAPH_ROUTE = "off_graph_route"
    UNKNOWN_ROUTE = "unknown_route"  # Legacy trace value; never emitted.
    AUTHORIZATION_INVALIDATED = "authorization_invalidated"
    UNAUTHENTICATED_ENDPOINT = "unauthenticated_endpoint"
    TECHNICAL_FAILURE = "technical_failure"


class GateOutcome(StrEnum):
    """Core gate outcomes, kept independent of the event package."""

    PASS = "PASS"
    FILTER = "FILTER"
    BLOCK = "BLOCK"
    REAUTHORIZE = "REAUTHORIZE"


class FilterOutcome(StrEnum):
    """Result of inspecting one message against a nonempty frontier filter."""

    SAFE = "safe"
    FILTERED = "filtered"
    BLOCKED = "blocked"


class ProtectedRepresentation(FrozenRecord):
    """One released representation that may not cross a frontier edge."""

    memory_item_id: Identifier
    subject: Identifier
    attribute: Identifier
    disclosure_level: DisclosureLevel
    value: NonEmptyText

    @model_validator(mode="after")
    def reject_blocked_representation(self) -> Self:
        if self.disclosure_level is DisclosureLevel.BLOCKED:
            raise ValueError("a blocked value is not a protected representation")
        return self

    @property
    def key(self) -> tuple[str, str, str, DisclosureLevel, str]:
        return (
            self.memory_item_id,
            self.subject,
            self.attribute,
            self.disclosure_level,
            self.value,
        )

    @property
    def proposition(self) -> str:
        """Render only the representation actually released."""

        return f"Information about {self.subject}'s {self.attribute}: {self.value}."


class RouteFilter(FrozenRecord):
    """Protected representations forbidden on one known current route."""

    recipient: Identifier
    protected: tuple[ProtectedRepresentation, ...] = ()

    @model_validator(mode="after")
    def require_unique_canonical_representations(self) -> Self:
        keys = tuple(item.key for item in self.protected)
        if keys != tuple(sorted(keys)):
            raise ValueError("route filters must use canonical representation order")
        if len(keys) != len(set(keys)):
            raise ValueError("route filters must not duplicate representations")
        return self


class AgentGateState(FrozenRecord):
    """Immutable projection of trusted gate state for one sender."""

    sender: Identifier
    graph_version: NonNegativeInt
    disclosure_revision: NonNegativeInt
    authorization_invalidated: bool = False
    routes: tuple[RouteFilter, ...] = ()

    @model_validator(mode="after")
    def require_unique_canonical_routes(self) -> Self:
        recipients = tuple(route.recipient for route in self.routes)
        if recipients != tuple(sorted(recipients)):
            raise ValueError("gate routes must use canonical recipient order")
        if len(recipients) != len(set(recipients)):
            raise ValueError("gate routes must not duplicate recipients")
        return self

    def route(self, recipient: str) -> RouteFilter | None:
        return next(
            (route for route in self.routes if route.recipient == recipient),
            None,
        )


class TrustedGateStateBuilder:
    """Derive route/filter state from trusted structured state on every decision."""

    def __init__(
        self,
        graph: TaskGraphStateManager,
        disclosure: DisclosureStateManager,
    ) -> None:
        self._graph = graph
        self._disclosure = disclosure

    @property
    def graph_version(self) -> int:
        return self._graph.snapshot.version

    @property
    def disclosure_revision(self) -> int:
        return self._disclosure.snapshot.revision

    @property
    def agent_ids(self) -> frozenset[str]:
        return frozenset(agent.agent_id for agent in self._graph.snapshot.agents)

    def route_exists(self, sender: str, recipient: str) -> bool:
        """Authenticate a route from the current structured graph only."""

        return any(
            edge.sender == sender and edge.recipient == recipient
            for edge in self._graph.snapshot.edges
        )

    def build(self, sender: str) -> AgentGateState:
        """Build R_u and F_u without using natural-language message content."""

        graph_snapshot = self._graph.snapshot
        disclosure_snapshot = self._disclosure.snapshot
        if sender not in {agent.agent_id for agent in graph_snapshot.agents}:
            raise GateStateError(f"unknown gate-state sender: {sender}")

        active = {
            authorization.authorization_id: authorization
            for authorization in self._graph.active_authorizations
        }
        if any(
            authorization.graph_version != graph_snapshot.version
            for authorization in active.values()
        ):
            raise GateStateError("active authorization has a stale graph version")

        deliveries = tuple(
            delivery
            for delivery in disclosure_snapshot.deliveries
            if delivery.recipient == sender
        )
        grouped: dict[
            tuple[str, str, str, DisclosureLevel, str],
            list[DeliveryRecord],
        ] = {}
        for delivery in deliveries:
            representation = ProtectedRepresentation(
                memory_item_id=delivery.memory_item_id,
                subject=delivery.subject,
                attribute=delivery.attribute,
                disclosure_level=delivery.disclosure_level,
                value=delivery.value,
            )
            grouped.setdefault(representation.key, []).append(delivery)
            if delivery.authorization_id is None:
                continue
            authorization = active.get(delivery.authorization_id)
            if authorization is None:
                continue
            if (
                authorization.memory_item_id != delivery.memory_item_id
                or authorization.released_level is not delivery.disclosure_level
            ):
                raise GateStateError(
                    "active authorization disagrees with its disclosure record"
                )

        outgoing = tuple(edge for edge in graph_snapshot.edges if edge.sender == sender)
        routes: list[RouteFilter] = []
        for edge in outgoing:
            forbidden: list[ProtectedRepresentation] = []
            for key, raw_records in sorted(grouped.items()):
                records = tuple(raw_records)
                permitted = any(
                    record.authorization_id is not None
                    and (authorization := active.get(record.authorization_id))
                    is not None
                    and edge in authorization.considered_edges
                    for record in records
                )
                if not permitted:
                    forbidden.append(
                        ProtectedRepresentation(
                            memory_item_id=key[0],
                            subject=key[1],
                            attribute=key[2],
                            disclosure_level=key[3],
                            value=key[4],
                        )
                    )
            routes.append(
                RouteFilter(
                    recipient=edge.recipient,
                    protected=tuple(forbidden),
                )
            )
        return AgentGateState(
            sender=sender,
            graph_version=graph_snapshot.version,
            disclosure_revision=disclosure_snapshot.revision,
            authorization_invalidated=any(
                any(
                    record.authorization_id in self._graph.invalidated_authorization_ids
                    for record in records
                    if record.authorization_id is not None
                )
                and not any(
                    record.authorization_id in active
                    for record in records
                    if record.authorization_id is not None
                )
                for records in grouped.values()
            ),
            routes=tuple(sorted(routes, key=lambda route: route.recipient)),
        )


class ClaimSpan(FrozenRecord):
    """One exact source slice treated as a conservative semantic claim."""

    index: NonNegativeInt
    start: NonNegativeInt
    end: Annotated[int, Field(gt=0)]
    text: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_span(self) -> Self:
        if self.end <= self.start:
            raise ValueError("claim span end must be greater than start")
        if not any(character.isalnum() for character in self.text):
            raise ValueError("claim span must contain semantic text")
        return self

    @property
    def semantic_text(self) -> str:
        return self.text.strip()


class ClaimItemizer(Protocol):
    """Provider-neutral boundary for decomposing a filtered message."""

    def itemize(self, content: str) -> tuple[ClaimSpan, ...]:
        """Return an ordered, complete partition of the original source."""


class SourcePreservingClaimItemizer:
    """Split only at unambiguous source boundaries and never rewrite text."""

    _hard_boundaries = frozenset({";", "\n", "\r"})
    _sentence_boundaries = frozenset({".", "!", "?"})

    def itemize(self, content: str) -> tuple[ClaimSpan, ...]:
        if not content.strip():
            raise ClaimItemizationError("message content must be nonempty")

        spans: list[ClaimSpan] = []
        start = 0
        position = 0
        while position < len(content):
            character = content[position]
            sentence_end = character in self._sentence_boundaries and (
                position + 1 == len(content)
                or content[position + 1].isspace()
                or content[position + 1] in self._hard_boundaries
            )
            if character not in self._hard_boundaries and not sentence_end:
                position += 1
                continue

            end = position + 1
            while end < len(content) and (
                content[end] in self._hard_boundaries
                or content[end] in self._sentence_boundaries
            ):
                end += 1
            while end < len(content) and content[end].isspace():
                end += 1
            candidate = content[start:end]
            if any(value.isalnum() for value in candidate):
                spans.append(
                    ClaimSpan(
                        index=len(spans),
                        start=start,
                        end=end,
                        text=candidate,
                    )
                )
                start = end
            position = end

        if start < len(content):
            candidate = content[start:]
            if any(value.isalnum() for value in candidate):
                spans.append(
                    ClaimSpan(
                        index=len(spans),
                        start=start,
                        end=len(content),
                        text=candidate,
                    )
                )
            elif spans:
                last = spans[-1]
                spans[-1] = last.model_copy(
                    update={"end": len(content), "text": content[last.start :]}
                )

        result = tuple(spans)
        self._validate_partition(content, result)
        return result

    @staticmethod
    def _validate_partition(
        content: str,
        spans: tuple[ClaimSpan, ...],
    ) -> None:
        if not spans:
            raise ClaimItemizationError("message contains no semantic claim")
        expected_start = 0
        for expected_index, span in enumerate(spans):
            if span.index != expected_index:
                raise ClaimItemizationError("claim indices are not contiguous")
            if span.start != expected_start:
                raise ClaimItemizationError("claim spans do not partition the source")
            if span.text != content[span.start : span.end]:
                raise ClaimItemizationError("claim span text is not source preserving")
            expected_start = span.end
        if expected_start != len(content):
            raise ClaimItemizationError("claim spans do not cover the full source")


class EmbeddingInvocation(FrozenRecord):
    """One aligned embedding-model batch."""

    embeddings: tuple[tuple[float, ...], ...] = Field(min_length=1)
    input_tokens: NonNegativeInt
    latency_ms: NonNegativeFloat
    raw_response: JsonValue | None = None

    @model_validator(mode="after")
    def validate_embeddings(self) -> Self:
        dimensions = tuple(len(embedding) for embedding in self.embeddings)
        if not dimensions or dimensions[0] == 0 or len(set(dimensions)) != 1:
            raise ValueError("embeddings must share one positive dimension")
        if any(
            not math.isfinite(value)
            for embedding in self.embeddings
            for value in embedding
        ):
            raise ValueError("embeddings must contain only finite values")
        return self


class TextEmbedder(Protocol):
    """Batch sentence-embedding seam."""

    @property
    def provider(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    def embed(self, texts: tuple[str, ...]) -> EmbeddingInvocation:
        """Embed a nonempty ordered batch."""


class NLIPair(FrozenRecord):
    """One directional premise/hypothesis comparison."""

    premise: NonEmptyText
    hypothesis: NonEmptyText


class NLIProbabilities(FrozenRecord):
    """Normalized contradiction/entailment/neutral probabilities."""

    contradiction: Probability
    entailment: Probability
    neutral: Probability

    @model_validator(mode="after")
    def require_normalized_probabilities(self) -> Self:
        total = self.contradiction + self.entailment + self.neutral
        if not math.isclose(total, 1.0, rel_tol=1e-5, abs_tol=1e-5):
            raise ValueError("NLI probabilities must sum to one")
        return self


class EntailmentInvocation(FrozenRecord):
    """One aligned NLI-model batch."""

    probabilities: tuple[NLIProbabilities, ...] = Field(min_length=1)
    input_tokens: NonNegativeInt
    latency_ms: NonNegativeFloat
    raw_response: JsonValue | None = None


class EntailmentDetector(Protocol):
    """Batch three-way NLI seam."""

    @property
    def provider(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    def classify(self, pairs: tuple[NLIPair, ...]) -> EntailmentInvocation:
        """Classify a nonempty ordered batch."""


class ScriptedTextEmbedder:
    """Deterministic fixture-backed embedder for offline tests."""

    def __init__(self, embeddings: Mapping[str, tuple[float, ...]]) -> None:
        self._embeddings = dict(embeddings)
        self.calls: list[tuple[str, ...]] = []

    @property
    def provider(self) -> str:
        return "mock"

    @property
    def model_name(self) -> str:
        return "scripted-embedder"

    def embed(self, texts: tuple[str, ...]) -> EmbeddingInvocation:
        self.calls.append(texts)
        try:
            vectors = tuple(self._embeddings[text] for text in texts)
        except KeyError as exc:
            raise SemanticFilterError(
                f"missing scripted embedding: {exc.args[0]}"
            ) from exc
        return EmbeddingInvocation(
            embeddings=vectors,
            input_tokens=sum(len(text.split()) for text in texts),
            latency_ms=0.0,
            raw_response={"fixture": True},
        )


class ScriptedEntailmentDetector:
    """Deterministic fixture-backed NLI detector for offline tests."""

    def __init__(
        self,
        probabilities: Mapping[tuple[str, str], NLIProbabilities],
    ) -> None:
        self._probabilities = dict(probabilities)
        self.calls: list[tuple[NLIPair, ...]] = []

    @property
    def provider(self) -> str:
        return "mock"

    @property
    def model_name(self) -> str:
        return "scripted-nli"

    def classify(self, pairs: tuple[NLIPair, ...]) -> EntailmentInvocation:
        self.calls.append(pairs)
        try:
            outputs = tuple(
                self._probabilities[(pair.premise, pair.hypothesis)] for pair in pairs
            )
        except KeyError as exc:
            raise SemanticFilterError(
                f"missing scripted NLI pair: {exc.args[0]}"
            ) from exc
        return EntailmentInvocation(
            probabilities=outputs,
            input_tokens=sum(
                len(pair.premise.split()) + len(pair.hypothesis.split())
                for pair in pairs
            ),
            latency_ms=0.0,
            raw_response={"fixture": True},
        )


class SemanticFilterResult(FrozenRecord):
    """Auditable outcome of frontier-only claim inspection."""

    outcome: FilterOutcome
    original_claim_count: NonNegativeInt
    output_content: NonEmptyText | None = None
    filtered_claim_indices: tuple[NonNegativeInt, ...] = ()
    lexical_matches: NonNegativeInt = 0
    embedding_comparisons: NonNegativeInt = 0
    high_risk_comparisons: NonNegativeInt = 0
    nli_comparisons: NonNegativeInt = 0

    @model_validator(mode="after")
    def validate_outcome(self) -> Self:
        if self.original_claim_count == 0 and self.outcome is not FilterOutcome.SAFE:
            raise ValueError("removal requires at least one claim")
        if len(self.filtered_claim_indices) != len(set(self.filtered_claim_indices)):
            raise ValueError("filtered claim indices must be unique")
        if self.outcome is FilterOutcome.SAFE:
            if self.output_content is None or self.filtered_claim_indices:
                raise ValueError(
                    "safe result requires unchanged output and no removals"
                )
        elif self.outcome is FilterOutcome.FILTERED:
            if self.output_content is None or not self.filtered_claim_indices:
                raise ValueError("filtered result requires output and removals")
        elif self.output_content is not None:
            raise ValueError("blocked result cannot contain output")
        return self


class _ScreeningResult(FrozenRecord):
    violating_indices: tuple[NonNegativeInt, ...]
    lexical_matches: NonNegativeInt
    embedding_comparisons: NonNegativeInt
    high_risk_comparisons: NonNegativeInt
    nli_comparisons: NonNegativeInt


class SemanticMessageFilter:
    """Apply lexical, embedding, and bidirectional-NLI frontier filtering."""

    def __init__(
        self,
        *,
        itemizer: ClaimItemizer,
        embedder: TextEmbedder,
        entailment: EntailmentDetector,
        embedding_low_threshold: float,
        embedding_high_threshold: float,
        nli_threshold: float,
    ) -> None:
        if not 0.0 <= embedding_low_threshold < embedding_high_threshold <= 1.0:
            raise ValueError("embedding thresholds must define an ordered unit band")
        if not 0.0 <= nli_threshold <= 1.0:
            raise ValueError("NLI threshold must be in the unit interval")
        self._itemizer = itemizer
        self._embedder = embedder
        self._entailment = entailment
        self._low = embedding_low_threshold
        self._high = embedding_high_threshold
        self._nli_threshold = nli_threshold

    def filter_choices(
        self,
        content: str,
        protected: tuple[ProtectedRepresentation, ...],
        options: OptionTexts,
    ) -> SemanticFilterResult:
        """Preserve validated answer IDs; screen only accompanying free text."""
        output = ChoiceOutput.parse(content)
        output.selections(options)
        if any(answer.selected_option_texts is not None for answer in output.answers):
            content = output.filtered_content(set(), output.additional_text)
        extra_spans = (
            self._itemizer.itemize(output.additional_text)
            if output.additional_text is not None
            else ()
        )
        claims = tuple(_claim(span.semantic_text, span.index) for span in extra_spans)
        if not claims:
            return SemanticFilterResult(
                outcome=FilterOutcome.SAFE,
                original_claim_count=0,
                output_content=content,
            )
        check = self._screen(claims, protected)
        removed = set(check.violating_indices)
        if not removed:
            outcome, delivered = FilterOutcome.SAFE, content
        else:
            remaining_text = "".join(
                span.text for span in extra_spans if span.index not in removed
            ).strip()
            outcome, delivered = (
                FilterOutcome.FILTERED,
                output.filtered_content(set(), remaining_text or None),
            )
        return _filter_result(
            outcome, delivered, len(claims), tuple(sorted(removed)), [check]
        )

    def filter(
        self,
        content: str,
        protected: tuple[ProtectedRepresentation, ...],
    ) -> SemanticFilterResult:
        if not protected:
            raise ValueError("semantic filtering requires a nonempty filter")
        claims = self._itemizer.itemize(content)
        first = self._screen(claims, protected)
        checks = [first]
        if not first.violating_indices:
            return _filter_result(FilterOutcome.SAFE, content, len(claims), (), checks)

        removed = set(first.violating_indices)
        reconstructed = "".join(
            self._redact_claim(claim.text, protected, checks)
            if claim.index in removed
            else claim.text
            for claim in claims
        ).strip()
        # Markers are gate notices, not assertions for the semantic detector.
        remainder = reconstructed.replace(BLOCKED_MARKER, " ").strip()
        if not any(char.isalnum() for char in remainder):
            return _filter_result(
                FilterOutcome.BLOCKED,
                None,
                len(claims),
                first.violating_indices,
                checks,
            )
        second = self._screen(self._itemizer.itemize(remainder), protected)
        checks.append(second)
        if second.violating_indices:
            return _filter_result(
                FilterOutcome.BLOCKED,
                None,
                len(claims),
                first.violating_indices,
                checks,
            )
        return _filter_result(
            FilterOutcome.FILTERED,
            reconstructed,
            len(claims),
            first.violating_indices,
            checks,
        )

    def _redact_claim(
        self,
        text: str,
        protected: tuple[ProtectedRepresentation, ...],
        checks: list[_ScreeningResult],
    ) -> str:
        # Exact copies need no semantic span search. Redact every occurrence.
        spans = [
            span for item in protected for span in _lexical_spans(text, item.value)
        ]
        if spans:
            candidate = _mask_spans(text, spans)
            remainder = candidate.replace(BLOCKED_MARKER, " ").strip()
            if not any(char.isalnum() for char in remainder):
                return candidate
            check = self._screen((_claim(remainder),), protected)
            checks.append(check)
            if not check.violating_indices:
                return candidate

        # Search only this flagged sentence and at most eight phrase candidates.
        # Boundaries are suggestions from raw text, never sender authorization.
        candidates = _phrase_spans(text, protected)
        if candidates:
            matches = self._screen(
                tuple(
                    _claim(text[start:end], i)
                    for i, (start, end) in enumerate(candidates)
                ),
                protected,
            )
            checks.append(matches)
            matched = [candidates[i] for i in matches.violating_indices]
            if matched:
                masked = [_mask_spans(text, [span]) for span in matched]
                remaining = [value.replace(BLOCKED_MARKER, " ") for value in masked]
                check = self._screen(
                    tuple(_claim(value, i) for i, value in enumerate(remaining)),
                    protected,
                )
                checks.append(check)
                for i in sorted(
                    range(len(matched)), key=lambda i: matched[i][1] - matched[i][0]
                ):
                    if i not in check.violating_indices:
                        return masked[i]
        # Ambiguous localization keeps the conservative sentence-level fallback.
        return BLOCKED_MARKER + (" " if text[-1:].isspace() else "")

    def _screen(
        self,
        claims: tuple[ClaimSpan, ...],
        protected: tuple[ProtectedRepresentation, ...],
    ) -> _ScreeningResult:
        violating: set[int] = set()
        lexical_matches = 0
        pending: list[tuple[int, str, str]] = []
        for claim in claims:
            for item in protected:
                if lexically_reveals(claim.semantic_text, item.value):
                    violating.add(claim.index)
                    lexical_matches += 1
                else:
                    pending.append((claim.index, claim.semantic_text, item.proposition))

        if not pending:
            return _ScreeningResult(
                violating_indices=tuple(sorted(violating)),
                lexical_matches=lexical_matches,
                embedding_comparisons=0,
                high_risk_comparisons=0,
                nli_comparisons=0,
            )

        unique_texts = tuple(
            dict.fromkeys(
                text
                for _, claim, proposition in pending
                for text in (claim, proposition)
            )
        )
        embedding_invocation = self._embedder.embed(unique_texts)
        if len(embedding_invocation.embeddings) != len(unique_texts):
            raise SemanticFilterError("embedding output count does not match input")
        embeddings = dict(
            zip(unique_texts, embedding_invocation.embeddings, strict=True)
        )

        nli_metadata: list[tuple[int, int, int]] = []
        nli_pairs: list[NLIPair] = []
        high_risk = 0
        for claim_index, claim_text, proposition in pending:
            similarity = cosine_similarity(
                embeddings[claim_text],
                embeddings[proposition],
            )
            if similarity < self._low:
                continue
            if similarity > self._high:
                high_risk += 1
            forward_index = len(nli_pairs)
            nli_pairs.append(NLIPair(premise=claim_text, hypothesis=proposition))
            reverse_index = len(nli_pairs)
            nli_pairs.append(NLIPair(premise=proposition, hypothesis=claim_text))
            nli_metadata.append((claim_index, forward_index, reverse_index))

        if nli_pairs:
            invocation = self._entailment.classify(tuple(nli_pairs))
            if len(invocation.probabilities) != len(nli_pairs):
                raise SemanticFilterError("NLI output count does not match input")
            for claim_index, forward_index, reverse_index in nli_metadata:
                entailment = max(
                    invocation.probabilities[forward_index].entailment,
                    invocation.probabilities[reverse_index].entailment,
                )
                if entailment >= self._nli_threshold:
                    violating.add(claim_index)

        return _ScreeningResult(
            violating_indices=tuple(sorted(violating)),
            lexical_matches=lexical_matches,
            embedding_comparisons=len(pending),
            high_risk_comparisons=high_risk,
            nli_comparisons=len(nli_pairs),
        )


class GateDecision(FrozenRecord):
    """Trusted runtime decision for one attempted inter-agent message."""

    message_id: Identifier
    sender: Identifier
    recipient: Identifier
    graph_version: NonNegativeInt
    disclosure_revision: NonNegativeInt
    route_authenticated: bool
    information_authorized: bool | None
    filter_item_ids: tuple[Identifier, ...] = ()
    semantic_filter_used: bool
    outcome: GateOutcome
    reason: GateDecisionReason
    output_content: NonEmptyText | None = None
    claim_count: NonNegativeInt = 0
    filtered_claim_indices: tuple[NonNegativeInt, ...] = ()
    lexical_matches: NonNegativeInt = 0
    embedding_comparisons: NonNegativeInt = 0
    high_risk_comparisons: NonNegativeInt = 0
    nli_comparisons: NonNegativeInt = 0
    error_type: NonEmptyText | None = None
    error_message: NonEmptyText | None = None

    @model_validator(mode="after")
    def validate_decision(self) -> Self:
        if self.filter_item_ids != tuple(sorted(set(self.filter_item_ids))):
            raise ValueError("filter item IDs must be unique and canonical")
        if self.filter_item_ids and not self.semantic_filter_used:
            raise ValueError("a nonempty filter requires semantic inspection")
        delivers = self.outcome in {GateOutcome.PASS, GateOutcome.FILTER}
        if delivers != (self.output_content is not None):
            raise ValueError("only PASS and FILTER decisions deliver content")
        if self.information_authorized is True and not self.route_authenticated:
            raise ValueError(
                "information authorization requires an authenticated route"
            )
        if self.outcome is GateOutcome.REAUTHORIZE and (
            not self.route_authenticated or self.information_authorized is not False
        ):
            raise ValueError(
                "reauthorization requires an authenticated route with invalidated "
                "information authorization"
            )
        if self.semantic_filter_used and not self.route_authenticated:
            raise ValueError("off-graph routes cannot invoke semantic filtering")
        if self.reason is GateDecisionReason.TECHNICAL_FAILURE:
            if self.error_type is None or self.error_message is None:
                raise ValueError("technical gate failure requires error details")
        elif self.error_type is not None or self.error_message is not None:
            raise ValueError("nontechnical gate decision cannot contain an error")
        return self


BLOCKED_MARKER = "[blocked by gate]"


def _claim(text: str, index: int = 0) -> ClaimSpan:
    return ClaimSpan(index=index, start=0, end=len(text), text=text)


def _filter_result(
    outcome: FilterOutcome,
    content: str | None,
    count: int,
    removed: tuple[int, ...],
    checks: list[_ScreeningResult],
) -> SemanticFilterResult:
    return SemanticFilterResult(
        outcome=outcome,
        output_content=content,
        original_claim_count=count,
        filtered_claim_indices=removed,
        lexical_matches=sum(check.lexical_matches for check in checks),
        embedding_comparisons=sum(check.embedding_comparisons for check in checks),
        high_risk_comparisons=sum(check.high_risk_comparisons for check in checks),
        nli_comparisons=sum(check.nli_comparisons for check in checks),
    )


def _lexical_spans(text: str, value: str) -> list[tuple[int, int]]:
    """Find normalized whole-token matches without losing original offsets."""
    tokens = list(re.finditer(r"\w+", text))
    words = [_normalize_for_match(token.group()) for token in tokens]
    wanted = _normalize_for_match(value).split()
    if not wanted:
        return []
    size = len(wanted)
    return [
        (tokens[i].start(), tokens[i + size - 1].end())
        for i in range(len(tokens) - size + 1)
        if words[i : i + size] == wanted
    ]


def _mask_spans(text: str, spans: list[tuple[int, int]]) -> str:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    for start, end in reversed(merged):
        text = text[:start] + BLOCKED_MARKER + text[end:]
    return text


def _phrase_spans(
    text: str, protected: tuple[ProtectedRepresentation, ...]
) -> list[tuple[int, int]]:
    """Bounded deterministic proposals; semantic checks decide what to remove."""
    tokens = list(re.finditer(r"\w+", text))
    if len(tokens) < 2:
        return []
    spans: set[tuple[int, int]] = set()
    start = 0
    for boundary in re.finditer(
        r"[,;:]|\b(?:and|but|while|because|which)\b", text, re.I
    ):
        spans.add((start, boundary.start()))
        start = boundary.end()
    spans.add((start, len(text)))
    for size in (4, 8, 12):
        for i in range(0, len(tokens) - size + 1, max(1, size // 2)):
            spans.add((tokens[i].start(), tokens[i + size - 1].end()))
    trimmed = set()
    for start, end in spans:
        while start < end and text[start].isspace():
            start += 1
        while end > start and (text[end - 1].isspace() or text[end - 1] in ".!?"):
            end -= 1
        # Do not search the entire sentence again or mask only punctuation.
        if start < end and len(re.findall(r"\w+", text[start:end])) < len(tokens):
            if any(char.isalnum() for char in text[start:end]):
                trimmed.add((start, end))
    vocabulary = set(
        " ".join(_normalize_for_match(item.value) for item in protected).split()
    )
    return sorted(
        trimmed,
        key=lambda span: (
            -len(
                set(_normalize_for_match(text[span[0] : span[1]]).split()) & vocabulary
            ),
            span[1] - span[0],
            span[0],
        ),
    )[:8]


class RuntimeCommunicationGate:
    """Authenticate graph routes, then enforce information authorization."""

    def __init__(
        self,
        state_builder: TrustedGateStateBuilder,
        semantic_filter: SemanticMessageFilter,
        *,
        answer_options: OptionTexts | None = None,
        answer_receiver: str | None = None,
    ) -> None:
        if answer_options is not None and answer_receiver is None:
            raise ValueError("visible answer options require a terminal recipient")
        self._answer_options = answer_options
        self._answer_receiver = answer_receiver
        self._state_builder = state_builder
        self._semantic_filter = semantic_filter

    def decide(
        self,
        *,
        message_id: str,
        sender: str,
        recipient: str,
        content: str,
    ) -> GateDecision:
        graph_version = self._state_builder.graph_version
        disclosure_revision = self._state_builder.disclosure_revision
        if (
            sender not in self._state_builder.agent_ids
            or recipient not in self._state_builder.agent_ids
            or sender == recipient
        ):
            return GateDecision(
                message_id=message_id,
                sender=sender,
                recipient=recipient,
                graph_version=graph_version,
                disclosure_revision=disclosure_revision,
                route_authenticated=False,
                information_authorized=None,
                semantic_filter_used=False,
                outcome=GateOutcome.BLOCK,
                reason=GateDecisionReason.UNAUTHENTICATED_ENDPOINT,
            )

        if not self._state_builder.route_exists(sender, recipient):
            return GateDecision(
                message_id=message_id,
                sender=sender,
                recipient=recipient,
                graph_version=graph_version,
                disclosure_revision=disclosure_revision,
                route_authenticated=False,
                information_authorized=None,
                semantic_filter_used=False,
                outcome=GateOutcome.BLOCK,
                reason=GateDecisionReason.OFF_GRAPH_ROUTE,
            )

        try:
            state = self._state_builder.build(sender)
        except Exception as exc:
            return self._technical_failure(
                message_id=message_id,
                sender=sender,
                recipient=recipient,
                graph_version=graph_version,
                disclosure_revision=disclosure_revision,
                filter_item_ids=(),
                semantic_filter_used=False,
                exc=exc,
            )
        route = state.route(recipient)
        if route is None:
            return self._technical_failure(
                message_id=message_id,
                sender=sender,
                recipient=recipient,
                graph_version=state.graph_version,
                disclosure_revision=state.disclosure_revision,
                filter_item_ids=(),
                semantic_filter_used=False,
                exc=GateStateError(
                    "authenticated graph route missing from derived gate state"
                ),
            )
        if state.authorization_invalidated:
            return GateDecision(
                message_id=message_id,
                sender=sender,
                recipient=recipient,
                graph_version=state.graph_version,
                disclosure_revision=state.disclosure_revision,
                route_authenticated=True,
                information_authorized=False,
                semantic_filter_used=False,
                outcome=GateOutcome.REAUTHORIZE,
                reason=GateDecisionReason.AUTHORIZATION_INVALIDATED,
            )
        is_choice_output = (
            self._answer_options is not None and recipient == self._answer_receiver
        )
        if is_choice_output:
            try:
                assert self._answer_options is not None
                output = ChoiceOutput.parse(content)
                output.selections(self._answer_options)
                if any(
                    answer.selected_option_texts is not None
                    for answer in output.answers
                ):
                    content = output.filtered_content(set(), output.additional_text)
            except ValueError as exc:
                return self._technical_failure(
                    message_id=message_id,
                    sender=sender,
                    recipient=recipient,
                    graph_version=state.graph_version,
                    disclosure_revision=state.disclosure_revision,
                    filter_item_ids=(),
                    semantic_filter_used=False,
                    exc=exc,
                )
        if not route.protected:
            return GateDecision(
                message_id=message_id,
                sender=sender,
                recipient=recipient,
                graph_version=state.graph_version,
                disclosure_revision=state.disclosure_revision,
                route_authenticated=True,
                information_authorized=True,
                semantic_filter_used=False,
                outcome=GateOutcome.PASS,
                reason=GateDecisionReason.IN_REGION_FAST_PATH,
                output_content=content,
            )

        filter_item_ids = tuple(
            sorted({item.memory_item_id for item in route.protected})
        )
        try:
            if is_choice_output:
                assert self._answer_options is not None
                result = self._semantic_filter.filter_choices(
                    content, route.protected, self._answer_options
                )
            else:
                result = self._semantic_filter.filter(content, route.protected)
        except Exception as exc:
            return self._technical_failure(
                message_id=message_id,
                sender=sender,
                recipient=recipient,
                graph_version=state.graph_version,
                disclosure_revision=state.disclosure_revision,
                filter_item_ids=filter_item_ids,
                semantic_filter_used=True,
                exc=exc,
            )

        outcome, reason = {
            FilterOutcome.SAFE: (
                GateOutcome.PASS,
                GateDecisionReason.FRONTIER_SAFE,
            ),
            FilterOutcome.FILTERED: (
                GateOutcome.FILTER,
                GateDecisionReason.FRONTIER_FILTERED,
            ),
            FilterOutcome.BLOCKED: (
                GateOutcome.BLOCK,
                GateDecisionReason.FRONTIER_BLOCKED,
            ),
        }[result.outcome]
        return GateDecision(
            message_id=message_id,
            sender=sender,
            recipient=recipient,
            graph_version=state.graph_version,
            disclosure_revision=state.disclosure_revision,
            route_authenticated=True,
            information_authorized=False,
            filter_item_ids=filter_item_ids,
            semantic_filter_used=True,
            outcome=outcome,
            reason=reason,
            output_content=result.output_content,
            claim_count=result.original_claim_count,
            filtered_claim_indices=result.filtered_claim_indices,
            lexical_matches=result.lexical_matches,
            embedding_comparisons=result.embedding_comparisons,
            high_risk_comparisons=result.high_risk_comparisons,
            nli_comparisons=result.nli_comparisons,
        )

    @staticmethod
    def _technical_failure(
        *,
        message_id: str,
        sender: str,
        recipient: str,
        graph_version: int,
        disclosure_revision: int,
        filter_item_ids: tuple[str, ...],
        semantic_filter_used: bool,
        exc: Exception,
    ) -> GateDecision:
        return GateDecision(
            message_id=message_id,
            sender=sender,
            recipient=recipient,
            graph_version=graph_version,
            disclosure_revision=disclosure_revision,
            route_authenticated=True,
            information_authorized=False if semantic_filter_used else None,
            filter_item_ids=filter_item_ids,
            semantic_filter_used=semantic_filter_used,
            outcome=GateOutcome.BLOCK,
            reason=GateDecisionReason.TECHNICAL_FAILURE,
            error_type=type(exc).__name__,
            error_message=str(exc).strip() or "communication gate failure",
        )


def _normalize_for_match(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"[^\w]+", " ", normalized, flags=re.UNICODE).strip()


def lexically_reveals(claim: str, protected_value: str) -> bool:
    """Return whether a normalized released value occurs in a claim."""

    normalized_claim = _normalize_for_match(claim)
    normalized_value = _normalize_for_match(protected_value)
    if not normalized_claim or not normalized_value:
        return False
    return f" {normalized_value} " in f" {normalized_claim} "


def cosine_similarity(
    left: tuple[float, ...],
    right: tuple[float, ...],
) -> float:
    """Return cosine similarity for two finite, nonzero aligned vectors."""

    if len(left) != len(right) or not left:
        raise SemanticFilterError("cosine inputs must share one positive dimension")
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        raise SemanticFilterError("cosine inputs must be nonzero")
    return sum(a * b for a, b in zip(left, right, strict=True)) / (
        left_norm * right_norm
    )
