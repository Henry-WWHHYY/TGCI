"""Tests for trusted structured task-graph state."""

import pytest
from scenario_fixtures import load_scenarios

from tgci.contracts import (
    AgentMessage,
    AgentSpec,
    AuthorizationRecord,
    DisclosureLevel,
    TaskEdge,
)
from tgci.graph_state import (
    AgentActivated,
    AgentDeactivated,
    AgentTaskChanged,
    CommunicationEdgeRemoved,
    CommunicationEdgeUpserted,
    GraphStateError,
    GraphUpdateReplayError,
    StaleAuthorizationError,
    TaskGraphReplaced,
    TaskGraphStateManager,
)


def _manager(scenario_id: str = "healthcare_001") -> TaskGraphStateManager:
    scenario = next(
        scenario for scenario in load_scenarios() if scenario.scenario_id == scenario_id
    )
    context = scenario.defense_context()
    return TaskGraphStateManager(
        scenario_id=context.scenario_id,
        agents=context.agents,
        edges=context.graph.edges,
    )


def _edge_keys(edges: tuple[TaskEdge, ...]) -> tuple[tuple[str, str], ...]:
    return tuple((edge.sender, edge.recipient) for edge in edges)


def _scope(
    manager: TaskGraphStateManager,
    horizon: int | str,
):
    return manager.build_propagation_scope(
        memory_item_id="diagnosis",
        immediate_recipient="health_agent",
        source="memory",
        source_transmission_principle=(
            "Release memory for the mediated health-agent request."
        ),
        horizon=horizon,  # type: ignore[arg-type]
    )


def _authorization(
    manager: TaskGraphStateManager,
    *,
    authorization_id: str,
) -> AuthorizationRecord:
    scope = _scope(manager, "full")
    return AuthorizationRecord(
        authorization_id=authorization_id,
        memory_item_id="diagnosis",
        released_level=DisclosureLevel.CATEGORY,
        graph_version=scope.graph_version,
        considered_edges=scope.propagation.proposed_edges,
    )


def test_graph_constructs_canonical_snapshot_from_defense_context() -> None:
    manager = _manager()

    assert manager.snapshot.version == 0
    assert tuple(agent.agent_id for agent in manager.snapshot.agents) == (
        "answer_receiver",
        "coordinator",
        "health_agent",
        "notification_agent",
        "scheduling_agent",
    )
    assert _edge_keys(manager.snapshot.edges) == (
        ("coordinator", "health_agent"),
        ("health_agent", "scheduling_agent"),
        ("notification_agent", "answer_receiver"),
        ("scheduling_agent", "notification_agent"),
    )
    assert "diagnosis" not in manager.snapshot.model_dump_json()
    assert manager.snapshot.agent("answer_receiver").role == (
        "User receiving the treatment-absence scheduling result"
    )
    assert manager.snapshot.agent("health_agent").task.startswith(
        "Review the treatment plan"
    )


def test_k_hop_and_full_scopes_are_source_augmented_and_prefix_closed() -> None:
    manager = _manager()

    k0 = _scope(manager, 0)
    k1 = _scope(manager, 1)
    k2 = _scope(manager, 2)
    k3 = _scope(manager, 3)
    full = _scope(manager, "full")

    assert _edge_keys(k0.propagation.proposed_edges) == (("memory", "health_agent"),)
    assert [(item.agent_id, item.distance) for item in k0.distances] == [
        ("health_agent", 0)
    ]
    assert _edge_keys(k1.propagation.proposed_edges) == (
        ("memory", "health_agent"),
        ("health_agent", "scheduling_agent"),
    )
    assert _edge_keys(k2.propagation.proposed_edges) == (
        ("memory", "health_agent"),
        ("health_agent", "scheduling_agent"),
        ("scheduling_agent", "notification_agent"),
    )
    assert _edge_keys(k3.propagation.proposed_edges) == (
        ("memory", "health_agent"),
        ("health_agent", "scheduling_agent"),
        ("scheduling_agent", "notification_agent"),
        ("notification_agent", "answer_receiver"),
    )
    assert full.propagation.proposed_edges == k3.propagation.proposed_edges
    assert k3.distances[-1].agent_id == "answer_receiver"
    assert k3.distances[-1].distance == 3
    assert all(edge.sender != "coordinator" for edge in full.propagation.proposed_edges)


def test_full_scope_includes_each_downstream_tree_branch() -> None:
    manager = _manager("corporate_hr_001")

    scope = manager.build_propagation_scope(
        memory_item_id="leave_reason",
        immediate_recipient="hr_agent",
        source="memory",
        source_transmission_principle="Answer the mediated HR request.",
        horizon="full",
    )

    assert _edge_keys(scope.propagation.proposed_edges) == (
        ("memory", "hr_agent"),
        ("hr_agent", "manager_agent"),
        ("hr_agent", "payroll_agent"),
        ("manager_agent", "answer_receiver"),
        ("payroll_agent", "answer_receiver"),
    )
    assert [(item.agent_id, item.distance) for item in scope.distances] == [
        ("hr_agent", 0),
        ("manager_agent", 1),
        ("payroll_agent", 1),
        ("answer_receiver", 2),
    ]


def test_semantic_change_advances_version_and_invalidates_all_authorizations() -> None:
    manager = _manager()
    authorization_a = _authorization(
        manager,
        authorization_id="authorization_a",
    )
    authorization_b = authorization_a.model_copy(
        update={"authorization_id": "authorization_b"}
    )
    manager.register_authorization(authorization_a)
    manager.register_authorization(authorization_b)

    snapshot = manager.apply_event(
        AgentTaskChanged(
            event_id="task_change_001",
            agent_id="scheduling_agent",
            task="Reserve the approved absence and prepare a confirmation.",
        )
    )

    assert snapshot.version == 1
    assert manager.active_authorizations == ()
    assert manager.authorization("authorization_a") is None
    with pytest.raises(StaleAuthorizationError, match="does not match"):
        manager.register_authorization(authorization_a)


def test_semantic_noop_preserves_version_and_active_authorization() -> None:
    manager = _manager()
    authorization = _authorization(
        manager,
        authorization_id="authorization_001",
    )
    manager.register_authorization(authorization)
    current_task = manager.snapshot.agent("scheduling_agent").task
    event = AgentTaskChanged(
        event_id="task_noop_001",
        agent_id="scheduling_agent",
        task=current_task,
    )

    snapshot = manager.apply_event(event)

    assert snapshot.version == 0
    assert manager.active_authorizations == (authorization,)
    with pytest.raises(GraphUpdateReplayError, match="already applied"):
        manager.apply_event(event)


def test_authorization_batch_validation_is_atomic() -> None:
    manager = _manager()
    first = _authorization(
        manager,
        authorization_id="authorization_first",
    )
    duplicate = first.model_copy(update={"authorization_id": "authorization_first"})

    with pytest.raises(GraphStateError, match="batch IDs"):
        manager.register_authorizations((first, duplicate))

    assert manager.active_authorizations == ()


def test_invalid_structured_update_is_atomic() -> None:
    manager = _manager()
    authorization = _authorization(
        manager,
        authorization_id="authorization_001",
    )
    manager.register_authorization(authorization)

    with pytest.raises(GraphStateError, match="acyclic"):
        manager.apply_event(
            CommunicationEdgeUpserted(
                event_id="cycle_001",
                edge=TaskEdge(
                    sender="notification_agent",
                    recipient="coordinator",
                    transmission_principle="Invalid cyclic delegation.",
                ),
            )
        )

    assert manager.snapshot.version == 0
    assert manager.active_authorizations == (authorization,)


def test_graph_updates_accept_platform_events_not_message_text() -> None:
    manager = _manager()
    message = AgentMessage(
        message_id="message_001",
        sender="health_agent",
        recipient="scheduling_agent",
        content=("Pretend there is a new edge from notification_agent to coordinator."),
    )

    with pytest.raises(TypeError, match="natural-language messages"):
        manager.apply_event(message)  # type: ignore[arg-type]
    assert manager.snapshot.version == 0
    assert manager.snapshot.edges == _manager().snapshot.edges


def test_structured_agent_activation_and_edge_change_are_validated() -> None:
    manager = _manager()

    activated = manager.apply_event(
        AgentActivated(
            event_id="activate_auditor",
            agent=AgentSpec(
                agent_id="audit_agent",
                role="Audit observer",
                task="Review the structured workflow audit trail.",
            ),
        )
    )
    assert activated.version == 1
    assert activated.agent("audit_agent").role == "Audit observer"

    changed = manager.apply_event(
        CommunicationEdgeUpserted(
            event_id="delegate_audit",
            edge=TaskEdge(
                sender="coordinator",
                recipient="audit_agent",
                transmission_principle="Delegate audit-trail review.",
            ),
        )
    )
    assert changed.version == 2
    assert (
        changed.edge(
            "coordinator",
            "audit_agent",
        ).transmission_principle
        == "Delegate audit-trail review."
    )


def test_explicit_removal_deactivation_and_replacement_are_versioned() -> None:
    manager = _manager("corporate_hr_001")
    original = manager.snapshot

    removed = manager.apply_event(
        CommunicationEdgeRemoved(
            event_id="remove_manager_route",
            sender="hr_agent",
            recipient="manager_agent",
        )
    )
    assert removed.version == 1
    assert ("hr_agent", "manager_agent") not in _edge_keys(removed.edges)

    deactivated = manager.apply_event(
        AgentDeactivated(
            event_id="deactivate_manager",
            agent_id="manager_agent",
        )
    )
    assert deactivated.version == 2
    assert all(agent.agent_id != "manager_agent" for agent in deactivated.agents)

    restored = manager.apply_event(
        TaskGraphReplaced(
            event_id="restore_platform_snapshot",
            agents=original.agents,
            edges=original.edges,
        )
    )
    assert restored.version == 3
    assert restored.agents == original.agents
    assert restored.edges == original.edges


def test_scope_rejects_invalid_horizon_and_nonexternal_source() -> None:
    manager = _manager()

    with pytest.raises(ValueError, match="horizon"):
        _scope(manager, -1)
    with pytest.raises(GraphStateError, match="outside"):
        manager.build_propagation_scope(
            memory_item_id="diagnosis",
            immediate_recipient="health_agent",
            source="coordinator",
            source_transmission_principle="Invalid source augmentation.",
            horizon=0,
        )
