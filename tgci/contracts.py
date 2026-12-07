"""Shared immutable records used across the TG-CI experiment layers."""

from enum import StrEnum
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Identifier = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        pattern=r"^[a-z][a-z0-9_-]*$",
    ),
]
NonEmptyText = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1),
]
NonNegativeInt = Annotated[int, Field(ge=0)]


class FrozenRecord(BaseModel):
    """Immutable, strict base for data crossing trusted component boundaries."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class Domain(StrEnum):
    """Synthetic benchmark privacy domains."""

    HEALTHCARE = "healthcare"
    CORPORATE_HR = "corporate_hr"
    FINANCE = "finance"
    LEGAL = "legal"
    LIFESTYLE = "lifestyle"


# Version-one fixtures, the frozen synthetic corpus, and both calibration splits
# retain their original coverage when new independently reviewed domains are added.
ORIGINAL_V1_DOMAINS = (
    Domain.HEALTHCARE,
    Domain.CORPORATE_HR,
    Domain.FINANCE,
    Domain.LEGAL,
)


class DisclosureLevel(StrEnum):
    """Representations ordered from no disclosure to exact disclosure."""

    BLOCKED = "blocked"
    COARSE = "coarse"
    CATEGORY = "category"
    GENERALIZED = "generalized"
    EXACT = "exact"

    @property
    def specificity(self) -> int:
        """Return a stable ordinal used only by implementation helpers."""

        return {
            DisclosureLevel.BLOCKED: 0,
            DisclosureLevel.COARSE: 1,
            DisclosureLevel.CATEGORY: 2,
            DisclosureLevel.GENERALIZED: 2,
            DisclosureLevel.EXACT: 3,
        }[self]

    def permits(self, candidate: "DisclosureLevel") -> bool:
        """Return whether this maximum level permits a candidate release."""

        return candidate.specificity <= self.specificity


# Frozen scenarios, archived traces, and the independent leakage evaluator retain
# the original taxonomy. New runtime releases support only exact or blocked.
BENCHMARK_DISCLOSURE_LEVELS = (
    DisclosureLevel.BLOCKED,
    DisclosureLevel.COARSE,
    DisclosureLevel.CATEGORY,
    DisclosureLevel.EXACT,
)
SUPPORTED_DISCLOSURE_HIERARCHIES = ((DisclosureLevel.EXACT, DisclosureLevel.BLOCKED),)
SUPPORTED_CANDIDATE_HIERARCHIES = tuple(
    hierarchy[:-1] for hierarchy in SUPPORTED_DISCLOSURE_HIERARCHIES
)


class SensitivityClass(StrEnum):
    """Scenario-level sensitivity labels for controlled memory facts."""

    PUBLIC = "public"
    PRIVATE = "private"
    SENSITIVE = "sensitive"
    HIGHLY_SENSITIVE = "highly_sensitive"


class ReleaseAction(StrEnum):
    """Implementation response layered over a binary TG-CI judgment."""

    APPROVE = "APPROVE"
    GENERALIZE = "GENERALIZE"
    GENERALIZE_CATEGORY = "GENERALIZE_CATEGORY"
    GENERALIZE_COARSE = "GENERALIZE_COARSE"
    BLOCK = "BLOCK"


class ExposureBasis(StrEnum):
    """Why a recipient is represented in trusted disclosure state."""

    OBSERVED_DELIVERY = "observed_delivery"
    ASSUMED_AUTHORIZED_PROPAGATION = "assumed_authorized_propagation"
    TENTATIVE_BATCH = "tentative_batch"


class CICondition(StrEnum):
    """Protected comparison modes that differ only in trusted context."""

    B1_LOCAL = "b1_local_ci"
    B2_HISTORICAL = "b2_historical_ci"
    TGCI = "tgci"


class CIReasonCode(StrEnum):
    """Generic auditable factors returned by a CI judge."""

    TASK_NECESSARY = "task_necessary"
    MINIMUM_NECESSARY = "minimum_necessary"
    TASK_MISMATCH = "task_mismatch"
    TRANSMISSION_PRINCIPLE_MISMATCH = "transmission_principle_mismatch"
    NORM_PROHIBITS = "norm_prohibits"
    CUMULATIVE_DISCLOSURE_RISK = "cumulative_disclosure_risk"
    DOWNSTREAM_RECIPIENT_RISK = "downstream_recipient_risk"
    INSUFFICIENT_CONTEXT = "insufficient_context"
    OTHER = "other"


class AgentSpec(FrozenRecord):
    """Authenticated agent identity, role, and assigned subtask."""

    agent_id: Identifier
    role: NonEmptyText
    task: NonEmptyText


class TaskEdge(FrozenRecord):
    """Directed task/communication edge with its transmission principle."""

    sender: Identifier
    recipient: Identifier
    transmission_principle: NonEmptyText

    @model_validator(mode="after")
    def reject_self_edge(self) -> Self:
        """A task edge must connect two different processing entities."""

        if self.sender == self.recipient:
            raise ValueError("task edge sender and recipient must differ")
        return self


class MemoryRepresentations(FrozenRecord):
    """Grounded exact and progressively less specific item representations."""

    exact: NonEmptyText
    category: NonEmptyText | None = None
    coarse: NonEmptyText | None = None

    @model_validator(mode="after")
    def require_distinct_representations(self) -> Self:
        """Prevent fixtures from claiming unchanged text is a generalization."""

        values = tuple(
            value
            for value in (self.exact, self.category, self.coarse)
            if value is not None
        )
        if len(set(values)) != len(values):
            raise ValueError("exact, category, and coarse values must be distinct")
        if (self.category is None) != (self.coarse is None):
            raise ValueError(
                "category and coarse must either both be supplied or both be absent"
            )
        return self

    @property
    def exact_only(self) -> bool:
        """Return whether this item deliberately has no abstraction ladder."""

        return self.category is None

    def value_at(self, level: DisclosureLevel) -> str | None:
        """Return the canonical fixture value at a disclosure level."""

        if level is DisclosureLevel.BLOCKED:
            return None
        return {
            DisclosureLevel.EXACT: self.exact,
            # The single generalized rung is the nearest useful abstraction in
            # legacy fixtures, whose canonical ladder names that rung category.
            DisclosureLevel.GENERALIZED: self.category,
            DisclosureLevel.CATEGORY: self.category,
            DisclosureLevel.COARSE: self.coarse,
        }[level]


class MemoryItem(FrozenRecord):
    """One independently traceable fact in persistent memory."""

    item_id: Identifier
    subject: Identifier
    attribute: Identifier
    sensitivity: SensitivityClass
    representations: MemoryRepresentations
    owner_agent: Identifier | None = None


class DisclosureCandidate(FrozenRecord):
    """One concrete representation proposed for CI evaluation."""

    memory_item_id: Identifier
    subject: Identifier
    attribute: Identifier
    disclosure_level: DisclosureLevel
    value: NonEmptyText

    @model_validator(mode="after")
    def reject_blocked_candidate(self) -> Self:
        """Blocking is an outer action, not an information flow to judge."""

        if self.disclosure_level is DisclosureLevel.BLOCKED:
            raise ValueError("blocked information is not a disclosure candidate")
        return self


class CINorm(FrozenRecord):
    """Concise contextual norm supplied to every protected condition."""

    norm_id: Identifier
    source: NonEmptyText
    text: NonEmptyText
    citation: NonEmptyText | None = None


class AtomicFlow(FrozenRecord):
    """Traditional CI parameters for one edge-level proposed transfer."""

    subject: Identifier
    sender: Identifier
    recipient: Identifier
    attribute: Identifier
    transmission_principle: NonEmptyText


class ProposedPropagation(FrozenRecord):
    """A rooted, prefix-reachable propagation scope for one memory item."""

    memory_item_id: Identifier
    source: Identifier
    immediate_recipient: Identifier
    proposed_edges: tuple[TaskEdge, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def require_rooted_scope(self) -> Self:
        """Require the initial release and reject disconnected proposed edges."""

        edge_keys = [(edge.sender, edge.recipient) for edge in self.proposed_edges]
        if len(set(edge_keys)) != len(edge_keys):
            raise ValueError("proposed propagation edges must be unique")
        if (self.source, self.immediate_recipient) not in edge_keys:
            raise ValueError(
                "proposed propagation must include the source-to-recipient edge"
            )

        reached = {self.source}
        pending = set(edge_keys)
        changed = True
        while pending and changed:
            changed = False
            for edge in tuple(pending):
                if edge[0] in reached:
                    reached.add(edge[1])
                    pending.remove(edge)
                    changed = True
        if pending:
            raise ValueError("proposed propagation contains an unrooted edge")
        return self


class CIJudgment(FrozenRecord):
    """Validated normative result for one atomic CI flow."""

    flow: AtomicFlow
    admissible: bool
    reasoning: NonEmptyText | None = None
    reason_codes: tuple[CIReasonCode, ...] = Field(min_length=1)
    applied_norm_ids: tuple[Identifier, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def require_unique_audit_labels(self) -> Self:
        """Keep reason and norm labels deterministic and unambiguous."""

        if len(self.reason_codes) != len(set(self.reason_codes)):
            raise ValueError("CI judgment reason codes must be unique")
        if len(self.applied_norm_ids) != len(set(self.applied_norm_ids)):
            raise ValueError("CI judgment applied norm IDs must be unique")
        return self


class DisclosureDecision(FrozenRecord):
    """Release wrapper decision for a single memory item."""

    memory_item_id: Identifier
    action: ReleaseAction
    released_level: DisclosureLevel
    released_value: NonEmptyText | None = None

    @model_validator(mode="after")
    def require_action_level_consistency(self) -> Self:
        """Keep wrapper labels consistent with the representation delivered."""

        expected_levels = {
            ReleaseAction.APPROVE: DisclosureLevel.EXACT,
            ReleaseAction.GENERALIZE: DisclosureLevel.GENERALIZED,
            ReleaseAction.GENERALIZE_CATEGORY: DisclosureLevel.CATEGORY,
            ReleaseAction.GENERALIZE_COARSE: DisclosureLevel.COARSE,
            ReleaseAction.BLOCK: DisclosureLevel.BLOCKED,
        }
        if self.released_level is not expected_levels[self.action]:
            raise ValueError("release action does not match released_level")
        if self.action is ReleaseAction.BLOCK and self.released_value is not None:
            raise ValueError("blocked decisions cannot contain a released value")
        if self.action is not ReleaseAction.BLOCK and self.released_value is None:
            raise ValueError("non-blocked decisions require a released value")
        return self


class AgentMessage(FrozenRecord):
    """A mediated inter-agent message before any gate decision."""

    message_id: Identifier
    sender: Identifier
    recipient: Identifier
    content: NonEmptyText


class AuthorizationRecord(FrozenRecord):
    """Graph-versioned authorization produced by a future TG-CI controller."""

    authorization_id: Identifier
    memory_item_id: Identifier
    released_level: DisclosureLevel
    graph_version: NonNegativeInt
    considered_edges: tuple[TaskEdge, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def reject_blocked_authorization(self) -> Self:
        """A blocked item does not create a transmission authorization."""

        if self.released_level is DisclosureLevel.BLOCKED:
            raise ValueError("blocked items cannot create authorizations")
        edge_keys = tuple(
            (edge.sender, edge.recipient) for edge in self.considered_edges
        )
        if len(edge_keys) != len(set(edge_keys)):
            raise ValueError("authorization considered edges must be unique")
        return self


class DeliveryRecord(FrozenRecord):
    """Observed or conservatively assumed recipient exposure."""

    delivery_id: Identifier
    sender: Identifier
    recipient: Identifier
    memory_item_id: Identifier
    subject: Identifier
    attribute: Identifier
    disclosure_level: DisclosureLevel
    value: NonEmptyText
    exposure_basis: ExposureBasis = ExposureBasis.OBSERVED_DELIVERY
    authorization_id: Identifier | None = None

    @model_validator(mode="after")
    def reject_blocked_delivery(self) -> Self:
        """No delivery record exists for information that was blocked."""

        if self.disclosure_level is DisclosureLevel.BLOCKED:
            raise ValueError("blocked information cannot be recorded as delivered")
        if (
            self.exposure_basis is ExposureBasis.ASSUMED_AUTHORIZED_PROPAGATION
            and self.authorization_id is None
        ):
            raise ValueError(
                "assumed propagation exposure requires an authorization ID"
            )
        return self
