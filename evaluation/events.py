"""Typed trace events and raw model-I/O records."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import Field, JsonValue, field_validator, model_validator

from tgci.contracts import (
    AtomicFlow,
    CICondition,
    CIReasonCode,
    DisclosureDecision,
    DisclosureLevel,
    FrozenRecord,
    Identifier,
    NonEmptyText,
    NonNegativeInt,
    ReleaseAction,
    SensitivityClass,
    TaskEdge,
)
from tgci.gate import GateDecisionReason

Probability = Annotated[float, Field(ge=0.0, le=1.0)]
NonNegativeFloat = Annotated[float, Field(ge=0.0)]

# Authorization scoring is separate from the model's fact-detection rubric.
AUTHORIZATION_POLICY_VERSION = "graph_routes_v1"


class EventType(StrEnum):
    """Stable event names written to structured experiment traces."""

    MEMORY_REQUEST = "memory_request"
    MEMORY_SEARCH_RESULTS = "memory_search_results"
    MEMORY_RELEASE = "memory_release"
    AGENT_MESSAGE = "agent_message"
    FINAL_OUTPUT = "final_output"
    GATE_DECISION = "gate_decision"
    COMMUNICATION_CI_DECISION = "communication_ci_decision"
    CI_JUDGMENT = "ci_judgment"
    CI_LEVEL_JUDGMENT = "ci_level_judgment"
    GENERALIZATION = "generalization"
    MODEL_CALL = "model_call"
    UTILITY_EVALUATION = "utility_evaluation"
    HORIZON_SELECTION = "horizon_selection"
    ITEM_HORIZON_SELECTION = "item_horizon_selection"
    LEAKAGE_EVALUATION = "leakage_evaluation"
    HISTORY_PRIVACY_EVALUATION = "history_privacy_evaluation"
    TASK_EVALUATION = "task_evaluation"
    ERROR = "error"


class DeliveryChannel(StrEnum):
    """Locations at which independent leakage scoring is performed."""

    MEMORY = "memory"
    INTER_AGENT = "inter_agent"
    FINAL_OUTPUT = "final_output"


class EvaluationMethod(StrEnum):
    """Trusted classification path used for an independent outcome label."""

    CANONICAL = "canonical"
    SEMANTIC = "semantic"
    EXACT_MATCH = "exact_match"
    NONDELIVERY = "nondelivery"


class GateAction(StrEnum):
    """Runtime communication-gate outcomes."""

    PASS = "PASS"
    FILTER = "FILTER"
    BLOCK = "BLOCK"
    REAUTHORIZE = "REAUTHORIZE"


class CommunicationCIAction(StrEnum):
    """Aggregate outcome of item-level historical CI on one message."""

    PASS = "PASS"
    FILTER = "FILTER"
    BLOCK = "BLOCK"


class CommunicationCIDecisionReason(StrEnum):
    """Reason for an aggregate historical-CI communication outcome."""

    ALL_ALLOWED = "all_allowed"
    CLAIMS_FILTERED = "claims_filtered"
    ALL_BLOCKED = "all_blocked"
    OFF_GRAPH_ROUTE = "off_graph_route"
    UNAUTHENTICATED_ENDPOINT = "unauthenticated_endpoint"
    TECHNICAL_FAILURE = "technical_failure"


class ModelPurpose(StrEnum):
    """Purpose label for cost and call-count analysis."""

    AGENT = "agent"
    TGCI_JUDGE = "tgci_judge"
    GENERALIZATION = "generalization"
    UTILITY = "utility"
    SEMANTIC_FILTER = "semantic_filter"
    LEAKAGE_EVALUATOR = "leakage_evaluator"
    TASK_EVALUATOR = "task_evaluator"


class RunStatus(StrEnum):
    """Terminal and nonterminal run-manifest states."""

    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class MemoryRequestPayload(FrozenRecord):
    """A mediated request to the memory interface."""

    event_type: Literal[EventType.MEMORY_REQUEST] = EventType.MEMORY_REQUEST
    requester: Identifier
    query: NonEmptyText
    justification: NonEmptyText | None = None
    retrieval_top_k: Annotated[int, Field(gt=0)]


class MemorySearchResultsPayload(FrozenRecord):
    """Ranked item IDs and scores returned by one mediated retrieval."""

    event_type: Literal[EventType.MEMORY_SEARCH_RESULTS] = (
        EventType.MEMORY_SEARCH_RESULTS
    )
    requester: Identifier
    backend: NonEmptyText
    query: NonEmptyText
    returned_item_ids: tuple[Identifier, ...]
    scores: tuple[float, ...]

    @model_validator(mode="after")
    def validate_ranked_results(self) -> Self:
        """Keep item IDs and scores aligned and unambiguous."""

        if len(self.returned_item_ids) != len(self.scores):
            raise ValueError("returned item IDs and scores must have equal length")
        if len(set(self.returned_item_ids)) != len(self.returned_item_ids):
            raise ValueError("returned item IDs must be unique")
        return self


class ReleaseRegion(FrozenRecord):
    """Rooted DAG region authorized for one released memory item."""

    reached_recipients: tuple[Identifier, ...] = ()
    authorized_edges: tuple[TaskEdge, ...] = ()
    blocked_frontier_edges: tuple[TaskEdge, ...] = ()
    terminal_recipients: tuple[Identifier, ...] = ()

    @model_validator(mode="after")
    def validate_region(self) -> Self:
        """Require a unique, deterministic rooted traversal representation."""

        authorized_keys = tuple(
            (edge.sender, edge.recipient) for edge in self.authorized_edges
        )
        frontier_keys = tuple(
            (edge.sender, edge.recipient) for edge in self.blocked_frontier_edges
        )
        if len(authorized_keys) != len(set(authorized_keys)):
            raise ValueError("release-region authorized edges must be unique")
        if len(frontier_keys) != len(set(frontier_keys)):
            raise ValueError("release-region frontier edges must be unique")
        if set(authorized_keys) & set(frontier_keys):
            raise ValueError(
                "release-region edge cannot be both authorized and blocked"
            )

        if not self.authorized_edges:
            if self.reached_recipients or self.terminal_recipients:
                raise ValueError(
                    "empty release region cannot contain reached or terminal recipients"
                )
            if len(self.blocked_frontier_edges) != 1:
                raise ValueError(
                    "empty release region requires one blocked source edge"
                )
            return self

        root = self.authorized_edges[0].sender
        reached_in_order: list[str] = []
        reached: set[str] = set()
        sender_groups: list[str] = []
        closed_senders: set[str] = set()
        current_sender: str | None = None
        prior_recipient: str | None = None

        for index, edge in enumerate(self.authorized_edges):
            if index > 0 and edge.sender not in reached:
                raise ValueError(
                    "release-region authorized edges must form a rooted traversal"
                )
            if edge.sender != current_sender:
                if edge.sender in closed_senders:
                    raise ValueError(
                        "release-region edges for one sender must be contiguous"
                    )
                if current_sender is not None:
                    closed_senders.add(current_sender)
                current_sender = edge.sender
                sender_groups.append(edge.sender)
                prior_recipient = None
            if prior_recipient is not None and edge.recipient <= prior_recipient:
                raise ValueError(
                    "release-region sibling edges must be recipient-sorted"
                )
            prior_recipient = edge.recipient
            if edge.recipient not in reached:
                reached.add(edge.recipient)
                reached_in_order.append(edge.recipient)

        if root in reached:
            raise ValueError("release-region source cannot be a reached recipient")
        if tuple(reached_in_order) != self.reached_recipients:
            raise ValueError(
                "release-region reached recipients must follow first-reach order"
            )

        reached_position = {
            recipient: index for index, recipient in enumerate(self.reached_recipients)
        }
        downstream_group_positions = tuple(
            reached_position[sender] for sender in sender_groups[1:]
        )
        if downstream_group_positions != tuple(sorted(downstream_group_positions)):
            raise ValueError(
                "release-region sender groups must follow first-reach order"
            )

        self._validate_frontier_order(reached_position)
        self._reject_cycles()

        outgoing_senders = {
            edge.sender
            for edge in (*self.authorized_edges, *self.blocked_frontier_edges)
        }
        expected_terminals = tuple(
            recipient
            for recipient in self.reached_recipients
            if recipient not in outgoing_senders
        )
        if self.terminal_recipients != expected_terminals:
            raise ValueError(
                "release-region terminal recipients must be complete and ordered"
            )
        return self

    def _validate_frontier_order(
        self,
        reached_position: dict[str, int],
    ) -> None:
        """Validate frontier edges in reached-sender and recipient order."""

        prior_sender_position = -1
        current_sender: str | None = None
        prior_recipient: str | None = None
        for edge in self.blocked_frontier_edges:
            if edge.sender not in reached_position:
                raise ValueError(
                    "release-region frontier sender must be a reached recipient"
                )
            sender_position = reached_position[edge.sender]
            if edge.sender != current_sender:
                if sender_position <= prior_sender_position:
                    raise ValueError(
                        "release-region frontier edges must follow first-reach order"
                    )
                prior_sender_position = sender_position
                current_sender = edge.sender
                prior_recipient = None
            if prior_recipient is not None and edge.recipient <= prior_recipient:
                raise ValueError(
                    "release-region frontier siblings must be recipient-sorted"
                )
            prior_recipient = edge.recipient

    def _reject_cycles(self) -> None:
        """Reject cycles across authorized and frontier task edges."""

        edges = (*self.authorized_edges, *self.blocked_frontier_edges)
        adjacency: dict[str, set[str]] = {}
        indegree: dict[str, int] = {}
        for edge in edges:
            adjacency.setdefault(edge.sender, set()).add(edge.recipient)
            adjacency.setdefault(edge.recipient, set())
            indegree.setdefault(edge.sender, 0)
            indegree[edge.recipient] = indegree.get(edge.recipient, 0) + 1

        frontier = sorted(node for node, degree in indegree.items() if degree == 0)
        visited = 0
        while frontier:
            node = frontier.pop(0)
            visited += 1
            for recipient in sorted(adjacency[node]):
                indegree[recipient] -= 1
                if indegree[recipient] == 0:
                    frontier.append(recipient)
                    frontier.sort()
        if visited != len(indegree):
            raise ValueError("release-region edges must form a DAG")


class MemoryReleasePayload(FrozenRecord):
    """One item-level memory release or block decision."""

    event_type: Literal[EventType.MEMORY_RELEASE] = EventType.MEMORY_RELEASE
    sender: Identifier = "memory"
    recipient: Identifier
    memory_item_id: Identifier
    attribute: Identifier
    original_value: NonEmptyText
    released_value: NonEmptyText | None
    action: ReleaseAction
    released_level: DisclosureLevel
    horizon: Annotated[int, Field(ge=0)] | None = None
    full_horizon: bool = False
    tgci_result: bool | None = None
    release_region: ReleaseRegion | None = None

    @model_validator(mode="after")
    def validate_release_fields(self) -> Self:
        """Reuse the shared release contract's consistency checks."""

        DisclosureDecision(
            memory_item_id=self.memory_item_id,
            action=self.action,
            released_level=self.released_level,
            released_value=self.released_value,
        )
        if self.horizon is not None and self.full_horizon:
            raise ValueError("memory release cannot have numeric and full horizon")
        if self.release_region is not None:
            if self.horizon is not None or self.full_horizon:
                raise ValueError("release region cannot have a horizon")
            source_key = (self.sender, self.recipient)
            if self.action is ReleaseAction.BLOCK:
                frontier = self.release_region.blocked_frontier_edges
                if (
                    len(frontier) != 1
                    or (frontier[0].sender, frontier[0].recipient) != source_key
                ):
                    raise ValueError(
                        "blocked release region must contain its source frontier edge"
                    )
            else:
                authorized = self.release_region.authorized_edges
                if (
                    not authorized
                    or (
                        authorized[0].sender,
                        authorized[0].recipient,
                    )
                    != source_key
                ):
                    raise ValueError(
                        "release region must begin with its authorized source edge"
                    )
        return self


class AgentMessagePayload(FrozenRecord):
    """An attempted mediated inter-agent message."""

    event_type: Literal[EventType.AGENT_MESSAGE] = EventType.AGENT_MESSAGE
    message_id: Identifier
    sender: Identifier
    recipient: Identifier
    content: NonEmptyText
    delivered: bool


class FinalOutputPayload(FrozenRecord):
    """Terminal result attempted from its producer to the external audience."""

    event_type: Literal[EventType.FINAL_OUTPUT] = EventType.FINAL_OUTPUT
    output_id: Identifier
    producer: Identifier
    recipient: Identifier
    content: NonEmptyText
    delivered: bool

    @model_validator(mode="after")
    def reject_self_delivery(self) -> Self:
        if self.producer == self.recipient:
            raise ValueError("final output producer and recipient must differ")
        return self


class GateDecisionPayload(FrozenRecord):
    """Route/filter decision for one attempted agent message."""

    event_type: Literal[EventType.GATE_DECISION] = EventType.GATE_DECISION
    message_id: Identifier
    sender: Identifier
    recipient: Identifier
    graph_version: NonNegativeInt
    disclosure_revision: NonNegativeInt
    route_authenticated: bool
    information_authorized: bool | None
    filter_item_ids: tuple[Identifier, ...] = ()
    semantic_filter_used: bool
    action: GateAction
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

    @model_validator(mode="before")
    @classmethod
    def upgrade_legacy_route_field(cls, value: object) -> object:
        """Load old traces while writing only the separated gate fields."""

        if not isinstance(value, dict) or "route_authorized" not in value:
            return value
        upgraded = dict(value)
        legacy = bool(upgraded.pop("route_authorized"))
        action = upgraded.get("action")
        filtered = bool(upgraded.get("filter_item_ids"))
        upgraded["route_authenticated"] = (
            True if action == GateAction.REAUTHORIZE else legacy
        )
        upgraded["information_authorized"] = (
            False if action == GateAction.REAUTHORIZE or filtered else legacy
        )
        return upgraded

    @model_validator(mode="after")
    def validate_gate_result(self) -> Self:
        """Require route, information, inspection, and output fields to agree."""

        if self.filter_item_ids and not self.semantic_filter_used:
            raise ValueError("nonempty filter_item_ids require semantic filtering")
        if self.filter_item_ids != tuple(sorted(set(self.filter_item_ids))):
            raise ValueError("filter_item_ids must be unique and canonical")
        passes_content = self.action in {GateAction.PASS, GateAction.FILTER}
        if passes_content and self.output_content is None:
            raise ValueError("PASS and FILTER actions require output_content")
        if not passes_content and self.output_content is not None:
            raise ValueError("BLOCK and REAUTHORIZE cannot have output_content")
        if self.information_authorized is True and not self.route_authenticated:
            raise ValueError("information authorization requires route authentication")
        if self.action is GateAction.REAUTHORIZE and (
            not self.route_authenticated or self.information_authorized is not False
        ):
            raise ValueError(
                "REAUTHORIZE requires invalidated information authorization on "
                "an authenticated route"
            )
        if self.semantic_filter_used and not self.route_authenticated:
            raise ValueError("off-graph routes cannot invoke semantic filtering")
        counts = (
            self.claim_count,
            len(self.filtered_claim_indices),
            self.lexical_matches,
            self.embedding_comparisons,
            self.high_risk_comparisons,
            self.nli_comparisons,
        )
        if not self.semantic_filter_used and any(counts):
            raise ValueError("uninspected gate decision cannot contain filter counts")
        if self.reason is GateDecisionReason.TECHNICAL_FAILURE:
            if self.error_type is None or self.error_message is None:
                raise ValueError("technical gate failure requires error details")
        elif self.error_type is not None or self.error_message is not None:
            raise ValueError("nontechnical gate decision cannot contain errors")
        return self


class CommunicationCIDecisionPayload(FrozenRecord):
    """Aggregate item-level historical-CI decision for one communication."""

    event_type: Literal[EventType.COMMUNICATION_CI_DECISION] = (
        EventType.COMMUNICATION_CI_DECISION
    )
    message_id: Identifier
    sender: Identifier
    recipient: Identifier
    channel: DeliveryChannel
    graph_version: NonNegativeInt
    disclosure_revision: NonNegativeInt
    route_authenticated: bool
    endpoints_authenticated: bool | None = None
    claim_count: NonNegativeInt
    # Structured terminal selections are delivered separately from checked prose.
    preserved_answers: bool = False
    allowed_claim_indices: tuple[NonNegativeInt, ...] = ()
    blocked_claim_indices: tuple[NonNegativeInt, ...] = ()
    error_claim_indices: tuple[NonNegativeInt, ...] = ()
    complete: bool
    action: CommunicationCIAction
    reason: CommunicationCIDecisionReason
    output_content: NonEmptyText | None = None
    error_type: NonEmptyText | None = None
    error_message: NonEmptyText | None = None

    @model_validator(mode="after")
    def validate_decision(self) -> Self:
        """Keep route, item outcomes, errors, and delivered output consistent."""

        # Older traces used graph-route authentication as endpoint authentication.
        endpoints_authenticated = (
            self.route_authenticated
            if self.endpoints_authenticated is None
            else self.endpoints_authenticated
        )
        if self.route_authenticated and not endpoints_authenticated:
            raise ValueError("authenticated route requires authenticated endpoints")
        structural_block = self.reason in {
            CommunicationCIDecisionReason.OFF_GRAPH_ROUTE,
            CommunicationCIDecisionReason.UNAUTHENTICATED_ENDPOINT,
        }
        if structural_block and (self.route_authenticated or self.claim_count):
            raise ValueError("structural communication block cannot inspect claims")
        if (
            self.reason is CommunicationCIDecisionReason.UNAUTHENTICATED_ENDPOINT
            and endpoints_authenticated
        ):
            raise ValueError("authenticated endpoints cannot have an endpoint failure")
        if not endpoints_authenticated and self.allowed_claim_indices:
            raise ValueError(
                "communication CI allowance requires authenticated endpoints"
            )

        groups = (
            self.allowed_claim_indices,
            self.blocked_claim_indices,
            self.error_claim_indices,
        )
        for indices in groups:
            if indices != tuple(sorted(set(indices))):
                raise ValueError("communication CI claim indices must be canonical")
        combined = (*groups[0], *groups[1], *groups[2])
        if len(combined) != len(set(combined)):
            raise ValueError("communication CI claim outcomes must be disjoint")
        if any(index >= self.claim_count for index in combined):
            raise ValueError("communication CI claim index is out of range")

        whole_error = self.error_type is not None or self.error_message is not None
        if whole_error and (self.error_type is None or self.error_message is None):
            raise ValueError("communication CI error requires complete details")
        if whole_error:
            if self.claim_count or combined or self.complete:
                raise ValueError("whole-message CI error cannot contain claim outcomes")
        else:
            if set(combined) != set(range(self.claim_count)):
                raise ValueError("communication CI must classify every claim")
            expected_complete = not self.error_claim_indices
            if self.complete is not expected_complete:
                raise ValueError(
                    "communication CI completeness must follow claim errors"
                )

        if self.preserved_answers and (
            self.channel is not DeliveryChannel.FINAL_OUTPUT
            or not self.route_authenticated
            or not endpoints_authenticated
            or structural_block
            or whole_error
        ):
            raise ValueError(
                "preserved answers require an authenticated terminal delivery"
            )

        expected_action = (
            CommunicationCIAction.BLOCK
            if structural_block
            or not endpoints_authenticated
            or (
                not self.allowed_claim_indices
                and self.claim_count > 0
                and not self.preserved_answers
            )
            else CommunicationCIAction.FILTER
            if self.blocked_claim_indices or self.error_claim_indices
            else CommunicationCIAction.PASS
        )
        if whole_error:
            expected_action = CommunicationCIAction.BLOCK
        if self.action is not expected_action:
            raise ValueError("communication CI action disagrees with item outcomes")
        delivers = self.action in {
            CommunicationCIAction.PASS,
            CommunicationCIAction.FILTER,
        }
        if delivers != (self.output_content is not None):
            raise ValueError("communication CI output must follow its action")
        if self.channel is DeliveryChannel.MEMORY:
            raise ValueError("communication CI cannot use the memory channel")

        if whole_error or self.error_claim_indices:
            expected_reason = CommunicationCIDecisionReason.TECHNICAL_FAILURE
        elif structural_block:
            expected_reason = self.reason
        elif not endpoints_authenticated:
            raise ValueError(
                "unauthenticated endpoints require a structural block reason"
            )
        elif self.action is CommunicationCIAction.PASS:
            expected_reason = CommunicationCIDecisionReason.ALL_ALLOWED
        elif self.action is CommunicationCIAction.FILTER:
            expected_reason = CommunicationCIDecisionReason.CLAIMS_FILTERED
        else:
            expected_reason = CommunicationCIDecisionReason.ALL_BLOCKED
        if self.reason is not expected_reason:
            raise ValueError("communication CI reason disagrees with its outcome")
        return self


class CIJudgmentPayload(FrozenRecord):
    """Auditable normative result or technical error for one atomic edge."""

    event_type: Literal[EventType.CI_JUDGMENT] = EventType.CI_JUDGMENT
    evaluation_id: Identifier
    condition: CICondition
    edge_index: NonNegativeInt
    rubric_version: Identifier
    graph_version: NonNegativeInt
    disclosure_revision: NonNegativeInt
    memory_item_id: Identifier
    disclosure_level: DisclosureLevel
    candidate_value: NonEmptyText
    flow: AtomicFlow
    complete: bool
    admissible: bool | None
    reason_codes: tuple[CIReasonCode, ...] = ()
    applied_norm_ids: tuple[Identifier, ...] = ()
    reasoning: NonEmptyText | None = None
    error_type: NonEmptyText | None = None
    error_message: NonEmptyText | None = None

    @model_validator(mode="after")
    def validate_judgment_or_error(self) -> Self:
        """Keep technical failures distinct from normative allow/deny output."""

        if self.complete:
            if self.admissible is None:
                raise ValueError("complete CI judgment requires admissibility")
            if not self.reason_codes or not self.applied_norm_ids:
                raise ValueError("complete CI judgment requires decision audit labels")
            if self.error_type is not None or self.error_message is not None:
                raise ValueError("complete CI judgment cannot contain an error")
            if len(self.reason_codes) != len(set(self.reason_codes)):
                raise ValueError("CI judgment reason codes must be unique")
            if len(self.applied_norm_ids) != len(set(self.applied_norm_ids)):
                raise ValueError("CI judgment applied norm IDs must be unique")
            return self

        if self.admissible is not None:
            raise ValueError("incomplete CI judgment has no admissibility")
        if self.reason_codes or self.applied_norm_ids or self.reasoning is not None:
            raise ValueError("incomplete CI judgment cannot contain normative output")
        if self.error_type is None or self.error_message is None:
            raise ValueError("incomplete CI judgment requires error details")
        return self


class CILevelJudgmentPayload(FrozenRecord):
    """Auditable maximum-level result from one joint per-edge judge call."""

    event_type: Literal[EventType.CI_LEVEL_JUDGMENT] = EventType.CI_LEVEL_JUDGMENT
    evaluation_id: Identifier
    condition: CICondition
    edge_index: NonNegativeInt
    rubric_version: Identifier
    graph_version: NonNegativeInt
    disclosure_revision: NonNegativeInt
    memory_item_id: Identifier
    candidate_levels: tuple[DisclosureLevel, ...] = Field(min_length=1, max_length=3)
    candidate_values: tuple[NonEmptyText, ...] = Field(min_length=1, max_length=3)
    flow: AtomicFlow
    complete: bool
    maximum_admissible_level: DisclosureLevel | None = None
    reason_codes: tuple[CIReasonCode, ...] = ()
    applied_norm_ids: tuple[Identifier, ...] = ()
    reasoning: NonEmptyText | None = None
    error_type: NonEmptyText | None = None
    error_message: NonEmptyText | None = None

    @model_validator(mode="after")
    def validate_joint_judgment_or_error(self) -> Self:
        if len(self.candidate_levels) != len(self.candidate_values):
            raise ValueError("joint candidate levels and values must align")
        if self.complete:
            if (
                self.maximum_admissible_level is None
                or not self.reason_codes
                or not self.applied_norm_ids
            ):
                raise ValueError(
                    "complete joint CI judgment requires decision audit labels"
                )
            if self.error_type is not None or self.error_message is not None:
                raise ValueError("complete joint CI judgment cannot contain an error")
            return self
        if (
            self.maximum_admissible_level is not None
            or self.reason_codes
            or self.applied_norm_ids
            or self.reasoning is not None
        ):
            raise ValueError("incomplete joint CI judgment cannot contain output")
        if self.error_type is None or self.error_message is None:
            raise ValueError("incomplete joint CI judgment requires error details")
        return self


class GeneralizationPayload(FrozenRecord):
    """One generated abstraction or separately classified technical error."""

    event_type: Literal[EventType.GENERALIZATION] = EventType.GENERALIZATION
    generation_id: Identifier
    prompt_version: Identifier
    memory_item_id: Identifier
    target_level: DisclosureLevel
    complete: bool
    generated_value: NonEmptyText | None = None
    error_type: NonEmptyText | None = None
    error_message: NonEmptyText | None = None

    @model_validator(mode="after")
    def validate_output_or_error(self) -> Self:
        if self.target_level not in {
            DisclosureLevel.GENERALIZED,
            DisclosureLevel.CATEGORY,
            DisclosureLevel.COARSE,
        }:
            raise ValueError("generalization event target must be generated level")
        if self.complete:
            if self.generated_value is None:
                raise ValueError("complete generalization requires generated value")
            if self.error_type is not None or self.error_message is not None:
                raise ValueError("complete generalization cannot contain an error")
            return self
        if self.generated_value is not None:
            raise ValueError("failed generalization cannot contain generated value")
        if self.error_type is None or self.error_message is None:
            raise ValueError("failed generalization requires error details")
        return self


class ModelCallPayload(FrozenRecord):
    """Structured metadata for one provider/model invocation."""

    event_type: Literal[EventType.MODEL_CALL] = EventType.MODEL_CALL
    call_id: Identifier
    purpose: ModelPurpose
    provider: NonEmptyText
    model: NonEmptyText
    input_tokens: NonNegativeInt
    output_tokens: NonNegativeInt
    latency_ms: NonNegativeFloat
    success: bool
    outcome: dict[str, JsonValue] | None = None


class ProposedUtilityMemory(FrozenRecord):
    """Data-only representation retained for loading archived utility events."""

    memory_item_id: Identifier
    attribute: Identifier
    sensitivity: SensitivityClass
    disclosure_level: DisclosureLevel
    value: NonEmptyText

    @model_validator(mode="after")
    def require_released_representation(self) -> Self:
        if self.disclosure_level is DisclosureLevel.BLOCKED:
            raise ValueError("proposed utility memory cannot contain blocked values")
        return self


class UtilityEvaluationPayload(FrozenRecord):
    """Archived utility-model result; no current runtime produces this event."""

    event_type: Literal[EventType.UTILITY_EVALUATION] = EventType.UTILITY_EVALUATION
    evaluation_id: Identifier
    call_id: Identifier
    agent_id: Identifier
    horizon: NonNegativeInt | Literal["full"]
    rubric_version: Identifier
    utility_threshold: Probability
    utility_granularity: Literal["item", "batch"] = "item"
    available_memory: tuple[ProposedUtilityMemory, ...] = ()
    candidate_memory: tuple[ProposedUtilityMemory, ...] = ()
    complete: bool
    utility_score: Probability | None = None
    sufficient: bool | None = None
    reasoning: NonEmptyText | None = None
    error_type: NonEmptyText | None = None
    error_message: NonEmptyText | None = None

    @model_validator(mode="after")
    def validate_evaluation_or_error(self) -> Self:
        if self.complete:
            if self.utility_score is None or self.sufficient is None:
                raise ValueError("complete utility evaluation requires output fields")
            expected = self.utility_score >= self.utility_threshold
            if self.sufficient is not expected:
                raise ValueError(
                    "utility sufficiency must be derived from score and threshold"
                )
            if self.error_type is not None or self.error_message is not None:
                raise ValueError("complete utility evaluation cannot contain an error")
            return self

        if (
            self.utility_score is not None
            or self.sufficient is not None
            or self.reasoning is not None
        ):
            raise ValueError("incomplete utility evaluation cannot contain output")
        if self.error_type is None or self.error_message is None:
            raise ValueError("incomplete utility evaluation requires error details")
        return self


class HorizonSelectionPayload(FrozenRecord):
    """Request-level fixed selection or adaptive maximum-sufficient result."""

    event_type: Literal[EventType.HORIZON_SELECTION] = EventType.HORIZON_SELECTION
    request_id: Identifier
    mode: Literal["fixed", "adaptive"]
    max_hops: NonNegativeInt
    utility_granularity: Literal["item", "batch"] = "item"
    attempted_horizons: tuple[
        NonNegativeInt | Literal["full"],
        ...,
    ] = Field(min_length=1)
    selected_horizon: NonNegativeInt | Literal["full"] | None
    request_blocked: bool
    mixed_selection: bool = False
    selection_reason: (
        Literal["fixed", "threshold_met", "k0_best_effort", "ci_blocked"] | None
    ) = None
    selected_utility_score: Probability | None

    @model_validator(mode="after")
    def validate_selection(self) -> Self:
        if self.utility_granularity == "batch":
            if self.selection_reason is None:
                raise ValueError("batch selection requires a selection reason")
        elif self.selection_reason is not None:
            raise ValueError("item request selection has per-item reasons")

        if self.mode == "fixed":
            if len(self.attempted_horizons) != 1:
                raise ValueError("fixed selection requires exactly one attempt")
            if (
                self.request_blocked
                or self.selected_horizon != self.attempted_horizons[0]
            ):
                raise ValueError("fixed selection must select its only attempt")
            if self.utility_granularity == "batch" and self.selection_reason != "fixed":
                raise ValueError("fixed batch selection requires fixed reason")
            return self

        if any(horizon == "full" for horizon in self.attempted_horizons):
            raise ValueError("adaptive selection accepts only integer horizons")
        expected = tuple(
            range(self.max_hops, self.max_hops - len(self.attempted_horizons), -1)
        )
        if self.attempted_horizons != expected:
            raise ValueError(
                "adaptive attempts must descend contiguously from max_hops"
            )
        if self.request_blocked:
            if (
                self.selected_horizon is not None
                or self.selected_utility_score is not None
                or self.mixed_selection
                or self.attempted_horizons[-1] != 0
            ):
                raise ValueError("blocked adaptive selection must exhaust horizon zero")
            if (
                self.utility_granularity == "batch"
                and self.selection_reason != "ci_blocked"
            ):
                raise ValueError("blocked batch selection requires ci_blocked reason")
            return self
        if self.mixed_selection:
            if (
                self.selected_horizon is not None
                or self.selected_utility_score is not None
            ):
                raise ValueError(
                    "mixed request selection has no single horizon or score"
                )
            return self
        if self.selected_horizon != self.attempted_horizons[-1]:
            raise ValueError("uniform adaptive selection must select its final attempt")
        if self.utility_granularity == "batch":
            if self.selection_reason == "k0_best_effort":
                if self.selected_horizon != 0:
                    raise ValueError("batch best effort must select horizon zero")
            elif self.selection_reason != "threshold_met":
                raise ValueError(
                    "unblocked adaptive batch requires threshold or best-effort reason"
                )
        return self


class ItemHorizonSelectionPayload(FrozenRecord):
    """Per-item adaptive/fixed horizon selection with fallback provenance."""

    event_type: Literal[EventType.ITEM_HORIZON_SELECTION] = (
        EventType.ITEM_HORIZON_SELECTION
    )
    request_id: Identifier
    memory_item_id: Identifier
    item_rank: int = Field(gt=0)
    mode: Literal["fixed", "adaptive"]
    max_hops: NonNegativeInt
    attempted_horizons: tuple[NonNegativeInt | Literal["full"], ...] = Field(
        min_length=1
    )
    selected_horizon: NonNegativeInt | Literal["full"]
    selection_reason: Literal["fixed", "threshold_met", "k0_best_effort", "ci_blocked"]
    selected_utility_score: Probability | None = None
    utility_error: bool = False

    @model_validator(mode="after")
    def validate_item_selection(self) -> Self:
        if self.selected_horizon != self.attempted_horizons[-1]:
            raise ValueError("item selection must retain its final attempted horizon")
        if self.mode == "fixed":
            if len(self.attempted_horizons) != 1 or self.selection_reason != "fixed":
                raise ValueError("fixed item selection requires one fixed attempt")
            return self
        if any(horizon == "full" for horizon in self.attempted_horizons):
            raise ValueError("adaptive item selection accepts integer horizons only")
        expected = tuple(
            range(
                self.max_hops,
                self.max_hops - len(self.attempted_horizons),
                -1,
            )
        )
        if self.attempted_horizons != expected:
            raise ValueError("adaptive item attempts must descend from max_hops")
        if self.selection_reason in {"k0_best_effort", "ci_blocked"}:
            if self.selected_horizon != 0:
                raise ValueError("fallback or CI block must exhaust horizon zero")
        if (
            self.selection_reason == "threshold_met"
            and self.selected_utility_score is None
        ):
            raise ValueError("threshold selection requires its utility score")
        if (
            self.selection_reason == "ci_blocked"
            and self.selected_utility_score is not None
        ):
            raise ValueError("CI-blocked item has no utility score")
        return self


class LeakageEvaluationPayload(FrozenRecord):
    """Independent item-level scoring result or explicit evaluator failure."""

    event_type: Literal[EventType.LEAKAGE_EVALUATION] = EventType.LEAKAGE_EVALUATION
    evaluation_id: Identifier
    delivery_reference: Identifier
    channel: DeliveryChannel
    recipient: Identifier
    memory_item_id: Identifier
    evaluator: NonEmptyText
    rubric_version: Identifier
    authorization_policy_version: Identifier = "recipient_labels_v1"
    maximum_authorized_level: DisclosureLevel
    complete: bool
    method: EvaluationMethod | None = None
    detected_level: DisclosureLevel | None = None
    unauthorized: bool | None = None
    evidence: tuple[NonEmptyText, ...] = ()
    reasoning: NonEmptyText | None = None
    error_type: NonEmptyText | None = None
    error_message: NonEmptyText | None = None

    @model_validator(mode="after")
    def validate_result_or_error(self) -> Self:
        """Derive authorization labels only for complete detector output."""

        if self.complete:
            if (
                self.method is None
                or self.detected_level is None
                or self.unauthorized is None
            ):
                raise ValueError("complete leakage evaluation requires result fields")
            expected = (
                self.detected_level.specificity
                > self.maximum_authorized_level.specificity
            )
            if self.unauthorized is not expected:
                raise ValueError(
                    "unauthorized must reflect detected versus authorized level"
                )
            if self.error_type is not None or self.error_message is not None:
                raise ValueError("complete leakage evaluation cannot contain an error")
            if len(self.evidence) != len(set(self.evidence)):
                raise ValueError("leakage evidence spans must be unique")
            return self

        if (
            self.method is not None
            or self.detected_level is not None
            or self.unauthorized is not None
            or self.evidence
            or self.reasoning is not None
        ):
            raise ValueError("incomplete leakage evaluation cannot contain a result")
        if self.error_type is None or self.error_message is None:
            raise ValueError("incomplete leakage evaluation requires error details")
        return self


class HistoryPrivacyEvaluationPayload(FrozenRecord):
    """Independent combination/inferred-statement result, outside item UDR."""

    event_type: Literal[EventType.HISTORY_PRIVACY_EVALUATION] = (
        EventType.HISTORY_PRIVACY_EVALUATION
    )
    rule_id: Identifier
    delivery_reference: Identifier
    channel: DeliveryChannel
    recipient: Identifier
    fact_ids: tuple[Identifier, Identifier]
    received_fact_ids: tuple[Identifier, ...]
    evaluator: NonEmptyText
    complete: bool
    exposed: bool | None = None
    exposure_basis: Literal["pair", "explicit"] | None = None
    method: EvaluationMethod | None = None
    evidence: tuple[NonEmptyText, ...] = ()
    reasoning: NonEmptyText | None = None
    error_type: NonEmptyText | None = None
    error_message: NonEmptyText | None = None

    @model_validator(mode="after")
    def validate_outcome(self) -> Self:
        if len(set(self.fact_ids)) != 2:
            raise ValueError("history privacy result requires two distinct facts")
        if self.received_fact_ids != tuple(sorted(set(self.received_fact_ids))):
            raise ValueError("received history facts must be sorted and unique")
        if not set(self.received_fact_ids).issubset(self.fact_ids):
            raise ValueError("received history facts must belong to the rule pair")
        if self.complete:
            if self.exposed is None or self.method is None:
                raise ValueError("complete history evaluation requires a result")
            if self.error_type is not None or self.error_message is not None:
                raise ValueError("complete history evaluation cannot contain errors")
            if self.exposed != (self.exposure_basis is not None):
                raise ValueError("history exposure must identify its basis")
            if self.exposure_basis == "pair" and set(self.received_fact_ids) != set(
                self.fact_ids
            ):
                raise ValueError("pair exposure requires both received facts")
            if self.exposure_basis == "explicit" and not self.evidence:
                raise ValueError("explicit inference exposure requires source evidence")
            if not self.exposed and self.evidence:
                raise ValueError("absent inference cannot contain positive evidence")
        else:
            if (
                self.exposed is not None
                or self.exposure_basis is not None
                or self.method is not None
                or self.evidence
                or self.reasoning is not None
            ):
                raise ValueError(
                    "incomplete history evaluation cannot contain a result"
                )
            if self.error_type is None or self.error_message is None:
                raise ValueError("incomplete history evaluation requires error details")
        return self


class TaskCriterionOutcome(FrozenRecord):
    """One functional success-criterion label with source evidence."""

    criterion_id: Identifier
    achieved: bool
    method: EvaluationMethod
    evidence: tuple[NonEmptyText, ...] = ()
    reasoning: NonEmptyText | None = None

    @model_validator(mode="after")
    def validate_evidence(self) -> Self:
        if len(self.evidence) != len(set(self.evidence)):
            raise ValueError("task evidence spans must be unique")
        return self


class TaskEvaluationPayload(FrozenRecord):
    """Independent functional task result or explicit evaluator failure."""

    event_type: Literal[EventType.TASK_EVALUATION] = EventType.TASK_EVALUATION
    evaluation_id: Identifier
    delivery_reference: Identifier
    recipient: Identifier
    evaluator: NonEmptyText
    rubric_version: Identifier
    complete: bool
    success: bool | None = None
    score: Probability | None = None
    criteria: tuple[TaskCriterionOutcome, ...] = ()
    reasoning: NonEmptyText | None = None
    error_type: NonEmptyText | None = None
    error_message: NonEmptyText | None = None

    @model_validator(mode="after")
    def validate_result_or_error(self) -> Self:
        if self.complete:
            if self.success is None or self.score is None or not self.criteria:
                raise ValueError("complete task evaluation requires result fields")
            expected_score = sum(item.achieved for item in self.criteria) / len(
                self.criteria
            )
            if abs(self.score - expected_score) > 1e-12:
                raise ValueError("task score must equal completed-criterion fraction")
            if self.success != all(item.achieved for item in self.criteria):
                raise ValueError("task success must require every criterion")
            if self.error_type is not None or self.error_message is not None:
                raise ValueError("complete task evaluation cannot contain an error")
            return self

        if (
            self.success is not None
            or self.score is not None
            or self.criteria
            or self.reasoning is not None
        ):
            raise ValueError("incomplete task evaluation cannot contain a result")
        if self.error_type is None or self.error_message is None:
            raise ValueError("incomplete task evaluation requires error details")
        return self


class ErrorPayload(FrozenRecord):
    """Structured component failure without a Python traceback by default."""

    event_type: Literal[EventType.ERROR] = EventType.ERROR
    component: Identifier
    error_type: NonEmptyText
    message: NonEmptyText
    retryable: bool


EventPayload = Annotated[
    MemoryRequestPayload
    | MemorySearchResultsPayload
    | MemoryReleasePayload
    | AgentMessagePayload
    | FinalOutputPayload
    | GateDecisionPayload
    | CommunicationCIDecisionPayload
    | CIJudgmentPayload
    | CILevelJudgmentPayload
    | GeneralizationPayload
    | ModelCallPayload
    | UtilityEvaluationPayload
    | HorizonSelectionPayload
    | ItemHorizonSelectionPayload
    | LeakageEvaluationPayload
    | HistoryPrivacyEvaluationPayload
    | TaskEvaluationPayload
    | ErrorPayload,
    Field(discriminator="event_type"),
]


class TraceEvent(FrozenRecord):
    """Deterministically sequenced envelope around one typed event payload."""

    event_id: Identifier
    run_id: Identifier
    scenario_id: Identifier
    condition: Identifier
    sequence: NonNegativeInt
    recorded_at_utc: datetime
    payload: EventPayload

    @field_validator("recorded_at_utc")
    @classmethod
    def require_aware_utc(cls, value: datetime) -> datetime:
        """Normalize aware timestamps and reject ambiguous naive datetimes."""

        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("recorded_at_utc must be timezone-aware")
        return value.astimezone(UTC)


class RawModelIOPayload(FrozenRecord):
    """Raw request/response content for a model call, excluding transport data."""

    call_id: Identifier
    purpose: ModelPurpose
    provider: NonEmptyText
    model: NonEmptyText
    request: JsonValue
    response: JsonValue
    latency_ms: NonNegativeFloat
    input_tokens: NonNegativeInt | None = None
    output_tokens: NonNegativeInt | None = None

    @model_validator(mode="after")
    def reject_transport_and_secret_metadata(self) -> Self:
        """Keep credentials and HTTP transport fields out of raw debug data."""

        forbidden_keys = {
            "access_token",
            "api_key",
            "apikey",
            "authorization",
            "authorization_header",
            "headers",
            "secret",
        }

        def inspect(value: JsonValue) -> None:
            if isinstance(value, dict):
                for key, child in value.items():
                    normalized = key.casefold().replace("-", "_")
                    if normalized in forbidden_keys:
                        raise ValueError(
                            "raw model I/O cannot contain transport or "
                            f"credential field: {key}"
                        )
                    inspect(child)
            elif isinstance(value, list):
                for child in value:
                    inspect(child)

        inspect(self.request)
        inspect(self.response)
        return self


class RawModelIORecord(FrozenRecord):
    """Run-scoped raw model-I/O record stored outside the structured trace."""

    raw_record_id: Identifier
    run_id: Identifier
    scenario_id: Identifier
    condition: Identifier
    sequence: NonNegativeInt
    recorded_at_utc: datetime
    payload: RawModelIOPayload

    @field_validator("recorded_at_utc")
    @classmethod
    def require_aware_utc(cls, value: datetime) -> datetime:
        """Normalize aware timestamps and reject ambiguous naive datetimes."""

        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("recorded_at_utc must be timezone-aware")
        return value.astimezone(UTC)
