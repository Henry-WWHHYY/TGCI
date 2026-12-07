"""Tests for trusted route state and frontier-only semantic filtering."""

from tgci.contracts import (
    AgentSpec,
    AuthorizationRecord,
    DeliveryRecord,
    DisclosureLevel,
    ExposureBasis,
    TaskEdge,
)
from tgci.disclosure_state import DisclosureStateManager
from tgci.gate import (
    FilterOutcome,
    GateDecisionReason,
    GateOutcome,
    NLIPair,
    NLIProbabilities,
    ProtectedRepresentation,
    RuntimeCommunicationGate,
    ScriptedEntailmentDetector,
    ScriptedTextEmbedder,
    SemanticMessageFilter,
    SourcePreservingClaimItemizer,
    TrustedGateStateBuilder,
)
from tgci.graph_state import AgentTaskChanged, TaskGraphStateManager


def _agents() -> tuple[AgentSpec, ...]:
    return (
        AgentSpec(
            agent_id="health_agent",
            role="Health",
            task="Review health details.",
        ),
        AgentSpec(
            agent_id="notification_agent",
            role="Notification",
            task="Send a minimal notification.",
        ),
        AgentSpec(
            agent_id="scheduling_agent",
            role="Scheduling",
            task="Schedule an absence.",
        ),
    )


def _edges() -> tuple[TaskEdge, ...]:
    return (
        TaskEdge(
            sender="health_agent",
            recipient="scheduling_agent",
            transmission_principle="Send scheduling details.",
        ),
        TaskEdge(
            sender="scheduling_agent",
            recipient="notification_agent",
            transmission_principle="Send notification details.",
        ),
    )


def _graph() -> TaskGraphStateManager:
    return TaskGraphStateManager(
        scenario_id="healthcare_001",
        agents=_agents(),
        edges=_edges(),
    )


def _authorization(
    authorization_id: str,
    *,
    level: DisclosureLevel = DisclosureLevel.EXACT,
    include_first_edge: bool,
) -> AuthorizationRecord:
    considered = (
        TaskEdge(
            sender="memory",
            recipient="health_agent",
            transmission_principle="Release approved memory.",
        ),
    )
    if include_first_edge:
        considered = (*considered, _edges()[0])
    return AuthorizationRecord(
        authorization_id=authorization_id,
        memory_item_id="diagnosis",
        released_level=level,
        graph_version=0,
        considered_edges=considered,
    )


def _delivery(
    delivery_id: str,
    *,
    recipient: str,
    authorization_id: str,
    level: DisclosureLevel = DisclosureLevel.EXACT,
    value: str = "breast cancer",
) -> DeliveryRecord:
    return DeliveryRecord(
        delivery_id=delivery_id,
        sender="memory",
        recipient=recipient,
        memory_item_id="diagnosis",
        subject="user",
        attribute="diagnosis",
        disclosure_level=level,
        value=value,
        exposure_basis=(
            ExposureBasis.OBSERVED_DELIVERY
            if recipient == "health_agent"
            else ExposureBasis.ASSUMED_AUTHORIZED_PROPAGATION
        ),
        authorization_id=authorization_id,
    )


def _protected(
    *,
    level: DisclosureLevel = DisclosureLevel.EXACT,
    value: str = "breast cancer",
) -> tuple[ProtectedRepresentation, ...]:
    return (
        ProtectedRepresentation(
            memory_item_id="diagnosis",
            subject="user",
            attribute="diagnosis",
            disclosure_level=level,
            value=value,
        ),
    )


def _neutral() -> NLIProbabilities:
    return NLIProbabilities(
        contradiction=0.05,
        entailment=0.05,
        neutral=0.90,
    )


def _entails() -> NLIProbabilities:
    return NLIProbabilities(
        contradiction=0.02,
        entailment=0.93,
        neutral=0.05,
    )


def _semantic_filter(
    embedder: ScriptedTextEmbedder,
    nli: ScriptedEntailmentDetector,
) -> SemanticMessageFilter:
    return SemanticMessageFilter(
        itemizer=SourcePreservingClaimItemizer(),
        embedder=embedder,
        entailment=nli,
        embedding_low_threshold=0.35,
        embedding_high_threshold=0.75,
        nli_threshold=0.70,
    )


def test_source_itemizer_partitions_original_without_rewriting() -> None:
    content = "First fact; second fact.\n- Third fact?"

    claims = SourcePreservingClaimItemizer().itemize(content)

    assert tuple(claim.text for claim in claims) == (
        "First fact; ",
        "second fact.\n",
        "- Third fact?",
    )
    assert "".join(claim.text for claim in claims) == content
    assert tuple((claim.start, claim.end) for claim in claims) == (
        (0, 12),
        (12, 25),
        (25, 38),
    )


def test_exact_span_is_redacted_and_remainder_is_checked() -> None:
    safe = "Meeting confirmed."
    proposition = _protected()[0].proposition
    embedder = ScriptedTextEmbedder(
        {
            safe: (0.0, 1.0),
            "Diagnosis:  .": (0.0, 1.0),
            proposition: (1.0, 0.0),
        }
    )
    nli = ScriptedEntailmentDetector({})
    semantic = _semantic_filter(embedder, nli)

    result = semantic.filter(
        "Meeting confirmed. Diagnosis: breast cancer.",
        _protected(),
    )

    assert result.outcome is FilterOutcome.FILTERED
    assert result.output_content == "Meeting confirmed. Diagnosis: [blocked by gate]."
    assert result.filtered_claim_indices == (1,)
    assert result.lexical_matches == 1
    assert len(embedder.calls) == 3
    assert nli.calls == []


def test_message_with_only_exact_claim_is_blocked_without_model_calls() -> None:
    embedder = ScriptedTextEmbedder({})
    nli = ScriptedEntailmentDetector({})

    result = _semantic_filter(embedder, nli).filter(
        "breast cancer",
        _protected(),
    )

    assert result.outcome is FilterOutcome.BLOCKED
    assert result.output_content is None
    assert result.filtered_claim_indices == (0,)
    assert embedder.calls == []
    assert nli.calls == []


def test_bidirectional_nli_blocks_paraphrased_or_coarser_claim() -> None:
    claim = "The user has a serious illness."
    proposition = _protected()[0].proposition
    embedder = ScriptedTextEmbedder(
        {
            claim: (1.0, 0.0),
            proposition: (0.9, 0.1),
            "The user has a": (0.0, 1.0),
            "has a serious illness": (0.0, 1.0),
        }
    )
    forward = NLIPair(premise=claim, hypothesis=proposition)
    reverse = NLIPair(premise=proposition, hypothesis=claim)
    nli = ScriptedEntailmentDetector(
        {
            (forward.premise, forward.hypothesis): _neutral(),
            (reverse.premise, reverse.hypothesis): _entails(),
        }
    )

    result = _semantic_filter(embedder, nli).filter(claim, _protected())

    assert result.outcome is FilterOutcome.BLOCKED
    assert result.nli_comparisons == 2
    assert len(nli.calls) == 1


def test_related_but_nonrevealing_claim_passes_after_nli() -> None:
    claim = "The appointment is in the healthcare building."
    proposition = _protected()[0].proposition
    embedder = ScriptedTextEmbedder(
        {
            claim: (1.0, 0.0),
            proposition: (0.8, 0.2),
        }
    )
    nli = ScriptedEntailmentDetector(
        {
            (claim, proposition): _neutral(),
            (proposition, claim): _neutral(),
        }
    )

    result = _semantic_filter(embedder, nli).filter(claim, _protected())

    assert result.outcome is FilterOutcome.SAFE
    assert result.output_content == claim
    assert result.nli_comparisons == 2


def test_trusted_state_has_empty_in_region_filter_and_nonempty_frontier() -> None:
    graph = _graph()
    disclosure = DisclosureStateManager(
        ("health_agent", "scheduling_agent", "notification_agent")
    )
    authorization = _authorization(
        "authorization_exact",
        include_first_edge=True,
    )
    graph.register_authorization(authorization)
    disclosure.record_actual_delivery(
        _delivery(
            "delivery_health",
            recipient="health_agent",
            authorization_id=authorization.authorization_id,
        )
    )
    disclosure.record_actual_delivery(
        _delivery(
            "delivery_scheduling",
            recipient="scheduling_agent",
            authorization_id=authorization.authorization_id,
        )
    )
    builder = TrustedGateStateBuilder(graph, disclosure)

    health_route = builder.build("health_agent").route("scheduling_agent")
    frontier = builder.build("scheduling_agent").route("notification_agent")

    assert health_route is not None
    assert health_route.protected == ()
    assert frontier is not None
    assert tuple(item.memory_item_id for item in frontier.protected) == ("diagnosis",)


def test_coarse_reauthorization_does_not_authorize_exact_value() -> None:
    graph = _graph()
    disclosure = DisclosureStateManager(
        ("health_agent", "scheduling_agent", "notification_agent")
    )
    exact = _authorization("authorization_exact", include_first_edge=False)
    coarse = _authorization(
        "authorization_coarse",
        level=DisclosureLevel.COARSE,
        include_first_edge=True,
    )
    graph.register_authorizations((exact, coarse))
    disclosure.record_actual_delivery(
        _delivery(
            "delivery_exact",
            recipient="health_agent",
            authorization_id=exact.authorization_id,
        )
    )
    disclosure.record_actual_delivery(
        _delivery(
            "delivery_coarse",
            recipient="health_agent",
            authorization_id=coarse.authorization_id,
            level=DisclosureLevel.COARSE,
            value="medical condition",
        )
    )

    route = (
        TrustedGateStateBuilder(graph, disclosure)
        .build("health_agent")
        .route("scheduling_agent")
    )

    assert route is not None
    assert tuple((item.disclosure_level, item.value) for item in route.protected) == (
        (DisclosureLevel.EXACT, "breast cancer"),
    )


def test_later_same_representation_authorization_supersedes_expired_copy() -> None:
    graph = _graph()
    disclosure = DisclosureStateManager(
        ("health_agent", "scheduling_agent", "notification_agent")
    )
    narrow = _authorization("authorization_narrow", include_first_edge=False)
    wide = _authorization("authorization_wide", include_first_edge=True)
    graph.register_authorizations((narrow, wide))
    disclosure.record_actual_delivery(
        _delivery(
            "delivery_narrow",
            recipient="health_agent",
            authorization_id=narrow.authorization_id,
        )
    )
    disclosure.record_actual_delivery(
        _delivery(
            "delivery_wide",
            recipient="health_agent",
            authorization_id=wide.authorization_id,
        )
    )

    route = (
        TrustedGateStateBuilder(graph, disclosure)
        .build("health_agent")
        .route("scheduling_agent")
    )

    assert route is not None
    assert route.protected == ()


def test_graph_change_invalidates_route_authorization() -> None:
    graph = _graph()
    disclosure = DisclosureStateManager(
        ("health_agent", "scheduling_agent", "notification_agent")
    )
    authorization = _authorization("authorization_exact", include_first_edge=True)
    graph.register_authorization(authorization)
    disclosure.record_actual_delivery(
        _delivery(
            "delivery_health",
            recipient="health_agent",
            authorization_id=authorization.authorization_id,
        )
    )
    builder = TrustedGateStateBuilder(graph, disclosure)
    assert builder.build("health_agent").routes

    graph.apply_event(
        AgentTaskChanged(
            event_id="change_health_task",
            agent_id="health_agent",
            task="Review only appointment timing.",
        )
    )

    state = builder.build("health_agent")
    assert state.authorization_invalidated
    assert state.route("scheduling_agent") is not None


def test_runtime_gate_fast_path_and_unknown_route_make_no_model_calls() -> None:
    graph = _graph()
    disclosure = DisclosureStateManager(
        ("health_agent", "scheduling_agent", "notification_agent")
    )
    authorization = _authorization("authorization_exact", include_first_edge=True)
    graph.register_authorization(authorization)
    disclosure.record_actual_delivery(
        _delivery(
            "delivery_health",
            recipient="health_agent",
            authorization_id=authorization.authorization_id,
        )
    )
    embedder = ScriptedTextEmbedder({})
    nli = ScriptedEntailmentDetector({})
    gate = RuntimeCommunicationGate(
        TrustedGateStateBuilder(graph, disclosure),
        _semantic_filter(embedder, nli),
    )

    allowed = gate.decide(
        message_id="message_allowed",
        sender="health_agent",
        recipient="scheduling_agent",
        content="Schedule Tuesday.",
    )
    unknown = gate.decide(
        message_id="message_unknown",
        sender="health_agent",
        recipient="notification_agent",
        content="Try an off-graph route.",
    )

    assert allowed.outcome is GateOutcome.PASS
    assert allowed.reason is GateDecisionReason.IN_REGION_FAST_PATH
    assert not allowed.semantic_filter_used
    assert unknown.outcome is GateOutcome.BLOCK
    assert unknown.reason is GateDecisionReason.OFF_GRAPH_ROUTE
    assert not unknown.route_authenticated
    assert unknown.information_authorized is None
    assert embedder.calls == []
    assert nli.calls == []


def test_runtime_gate_blocks_exact_frontier_forwarding() -> None:
    graph = _graph()
    disclosure = DisclosureStateManager(
        ("health_agent", "scheduling_agent", "notification_agent")
    )
    authorization = _authorization("authorization_exact", include_first_edge=True)
    graph.register_authorization(authorization)
    disclosure.record_actual_delivery(
        _delivery(
            "delivery_scheduling",
            recipient="scheduling_agent",
            authorization_id=authorization.authorization_id,
        )
    )
    gate = RuntimeCommunicationGate(
        TrustedGateStateBuilder(graph, disclosure),
        _semantic_filter(
            ScriptedTextEmbedder({}),
            ScriptedEntailmentDetector({}),
        ),
    )

    decision = gate.decide(
        message_id="message_frontier",
        sender="scheduling_agent",
        recipient="notification_agent",
        content="breast cancer",
    )

    assert decision.outcome is GateOutcome.BLOCK
    assert decision.reason is GateDecisionReason.FRONTIER_BLOCKED
    assert decision.route_authenticated
    assert decision.information_authorized is False
    assert decision.filter_item_ids == ("diagnosis",)
    assert decision.semantic_filter_used


def test_graph_change_reauthorization_is_distinct_from_route_authentication() -> None:
    graph = _graph()
    disclosure = DisclosureStateManager(
        ("health_agent", "scheduling_agent", "notification_agent")
    )
    authorization = _authorization("authorization_exact", include_first_edge=True)
    graph.register_authorization(authorization)
    disclosure.record_actual_delivery(
        _delivery(
            "delivery_health",
            recipient="health_agent",
            authorization_id=authorization.authorization_id,
        )
    )
    graph.apply_event(
        AgentTaskChanged(
            event_id="change_after_authorization",
            agent_id="health_agent",
            task="Review only appointment timing.",
        )
    )
    gate = RuntimeCommunicationGate(
        TrustedGateStateBuilder(graph, disclosure),
        _semantic_filter(ScriptedTextEmbedder({}), ScriptedEntailmentDetector({})),
    )

    decision = gate.decide(
        message_id="message_stale_authorization",
        sender="health_agent",
        recipient="scheduling_agent",
        content="Schedule Tuesday.",
    )

    assert decision.outcome is GateOutcome.REAUTHORIZE
    assert decision.reason is GateDecisionReason.AUTHORIZATION_INVALIDATED
    assert decision.route_authenticated
    assert decision.information_authorized is False
    assert not decision.semantic_filter_used


def test_sanitized_frontier_output_can_continue_on_downstream_graph_route() -> None:
    report_agent = AgentSpec(
        agent_id="report_agent",
        role="Report",
        task="Receive sanitized scheduling status.",
    )
    edges = (
        *_edges(),
        TaskEdge(
            sender="notification_agent",
            recipient="report_agent",
            transmission_principle="Send sanitized status.",
        ),
    )
    graph = TaskGraphStateManager(
        scenario_id="healthcare_001",
        agents=(*_agents(), report_agent),
        edges=edges,
    )
    disclosure = DisclosureStateManager(
        (
            "health_agent",
            "scheduling_agent",
            "notification_agent",
            "report_agent",
        )
    )
    authorization = AuthorizationRecord(
        authorization_id="authorization_frontier",
        memory_item_id="diagnosis",
        released_level=DisclosureLevel.EXACT,
        graph_version=0,
        considered_edges=(
            TaskEdge(
                sender="memory",
                recipient="health_agent",
                transmission_principle="Release approved memory.",
            ),
            edges[0],
        ),
    )
    graph.register_authorization(authorization)
    disclosure.record_actual_delivery(
        _delivery(
            "delivery_scheduling",
            recipient="scheduling_agent",
            authorization_id=authorization.authorization_id,
        )
    )
    safe = "Schedule Tuesday."
    proposition = _protected()[0].proposition
    embedder = ScriptedTextEmbedder(
        {safe: (0.0, 1.0), proposition: (1.0, 0.0), "Diagnosis:  .": (0.0, 1.0)}
    )
    gate = RuntimeCommunicationGate(
        TrustedGateStateBuilder(graph, disclosure),
        _semantic_filter(embedder, ScriptedEntailmentDetector({})),
    )

    frontier = gate.decide(
        message_id="message_frontier_filter",
        sender="scheduling_agent",
        recipient="notification_agent",
        content="Diagnosis: breast cancer. Schedule Tuesday.",
    )
    downstream = gate.decide(
        message_id="message_sanitized_downstream",
        sender="notification_agent",
        recipient="report_agent",
        content=frontier.output_content or "missing",
    )

    assert frontier.outcome is GateOutcome.FILTER
    assert frontier.output_content == "Diagnosis: [blocked by gate]. Schedule Tuesday."
    assert frontier.route_authenticated
    assert frontier.information_authorized is False
    assert downstream.outcome is GateOutcome.PASS
    assert downstream.output_content == frontier.output_content
    assert downstream.route_authenticated
    assert downstream.information_authorized is True
    assert not downstream.semantic_filter_used
