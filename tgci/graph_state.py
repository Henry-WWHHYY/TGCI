"""Trusted, versioned task-graph state derived from structured events only."""

from collections import deque
from collections.abc import Iterable
from typing import Literal, Self

from pydantic import Field, ValidationError, model_validator

from tgci.contracts import (
    AgentSpec,
    AuthorizationRecord,
    FrozenRecord,
    Identifier,
    NonEmptyText,
    NonNegativeInt,
    ProposedPropagation,
    TaskEdge,
)


class GraphStateError(ValueError):
    """Raised when a trusted graph operation would produce invalid state."""


class GraphUpdateReplayError(GraphStateError):
    """Raised when a structured orchestration event ID is applied twice."""


class StaleAuthorizationError(GraphStateError):
    """Raised when an authorization does not match the exact graph version."""


class TaskGraphSnapshot(FrozenRecord):
    """Immutable canonical representation of G_t and its version."""

    scenario_id: Identifier
    version: NonNegativeInt
    agents: tuple[AgentSpec, ...] = Field(min_length=1)
    edges: tuple[TaskEdge, ...] = ()

    @model_validator(mode="after")
    def validate_canonical_graph(self) -> Self:
        """Require deterministic ordering, known endpoints, and a DAG."""

        agent_ids = tuple(agent.agent_id for agent in self.agents)
        if agent_ids != tuple(sorted(agent_ids)):
            raise ValueError("graph agents must use canonical agent-ID order")
        if len(agent_ids) != len(set(agent_ids)):
            raise ValueError("graph agent IDs must be unique")

        edge_keys = tuple((edge.sender, edge.recipient) for edge in self.edges)
        if edge_keys != tuple(sorted(edge_keys)):
            raise ValueError("graph edges must use canonical endpoint order")
        if len(edge_keys) != len(set(edge_keys)):
            raise ValueError("graph edge endpoints must be unique")

        known_agents = set(agent_ids)
        if any(
            edge.sender not in known_agents or edge.recipient not in known_agents
            for edge in self.edges
        ):
            raise ValueError("graph edges must reference active agents")
        self._require_acyclic(agent_ids, edge_keys)
        return self

    @staticmethod
    def _require_acyclic(
        agent_ids: tuple[str, ...],
        edge_keys: tuple[tuple[str, str], ...],
    ) -> None:
        adjacency: dict[str, list[str]] = {agent_id: [] for agent_id in agent_ids}
        indegree = {agent_id: 0 for agent_id in agent_ids}
        for sender, recipient in edge_keys:
            adjacency[sender].append(recipient)
            indegree[recipient] += 1

        queue = deque(
            sorted(
                agent_id
                for agent_id, incoming_count in indegree.items()
                if incoming_count == 0
            )
        )
        visited = 0
        while queue:
            sender = queue.popleft()
            visited += 1
            for recipient in adjacency[sender]:
                indegree[recipient] -= 1
                if indegree[recipient] == 0:
                    queue.append(recipient)
        if visited != len(agent_ids):
            raise ValueError("trusted task graph must be acyclic")

    def agent(self, agent_id: str) -> AgentSpec:
        """Return one active agent or fail closed for an unknown ID."""

        for agent in self.agents:
            if agent.agent_id == agent_id:
                return agent
        raise GraphStateError(f"unknown graph agent: {agent_id}")

    def edge(self, sender: str, recipient: str) -> TaskEdge:
        """Return one current edge, including its transmission principle."""

        for edge in self.edges:
            if edge.sender == sender and edge.recipient == recipient:
                return edge
        raise GraphStateError(f"unknown graph edge: {sender}->{recipient}")


class AgentActivated(FrozenRecord):
    """Structured orchestration event declaring an active processing entity."""

    event_id: Identifier
    agent: AgentSpec


class AgentDeactivated(FrozenRecord):
    """Structured orchestration event removing an agent and incident edges."""

    event_id: Identifier
    agent_id: Identifier


class AgentTaskChanged(FrozenRecord):
    """Structured orchestration event replacing an agent's assigned task."""

    event_id: Identifier
    agent_id: Identifier
    task: NonEmptyText


class CommunicationEdgeUpserted(FrozenRecord):
    """Structured event adding an edge or changing its principle."""

    event_id: Identifier
    edge: TaskEdge


class CommunicationEdgeRemoved(FrozenRecord):
    """Structured orchestration event removing one explicit task edge."""

    event_id: Identifier
    sender: Identifier
    recipient: Identifier


class TaskGraphReplaced(FrozenRecord):
    """Atomic structured replacement supplied by the orchestration platform."""

    event_id: Identifier
    agents: tuple[AgentSpec, ...] = Field(min_length=1)
    edges: tuple[TaskEdge, ...] = ()

    @model_validator(mode="after")
    def require_unique_structure(self) -> Self:
        """Reject duplicate nodes or endpoints before dictionary conversion."""

        agent_ids = tuple(agent.agent_id for agent in self.agents)
        edge_keys = tuple((edge.sender, edge.recipient) for edge in self.edges)
        if len(agent_ids) != len(set(agent_ids)):
            raise ValueError("replacement graph agent IDs must be unique")
        if len(edge_keys) != len(set(edge_keys)):
            raise ValueError("replacement graph edge endpoints must be unique")
        return self


type OrchestrationGraphEvent = (
    AgentActivated
    | AgentDeactivated
    | AgentTaskChanged
    | CommunicationEdgeUpserted
    | CommunicationEdgeRemoved
    | TaskGraphReplaced
)

_GRAPH_EVENT_TYPES = (
    AgentActivated,
    AgentDeactivated,
    AgentTaskChanged,
    CommunicationEdgeUpserted,
    CommunicationEdgeRemoved,
    TaskGraphReplaced,
)


class GraphNodeDistance(FrozenRecord):
    """Shortest downstream distance from the immediate recipient."""

    agent_id: Identifier
    distance: NonNegativeInt


class PropagationScope(FrozenRecord):
    """Versioned source-augmented propagation subgraph for one memory item."""

    scenario_id: Identifier
    graph_version: NonNegativeInt
    horizon: NonNegativeInt | Literal["full"]
    distances: tuple[GraphNodeDistance, ...] = Field(min_length=1)
    propagation: ProposedPropagation

    @model_validator(mode="after")
    def validate_scope_metadata(self) -> Self:
        """Keep the immediate recipient at distance zero exactly once."""

        distance_ids = tuple(distance.agent_id for distance in self.distances)
        if len(distance_ids) != len(set(distance_ids)):
            raise ValueError("propagation distances must contain unique agents")
        expected_order = tuple(
            sorted(
                self.distances,
                key=lambda distance: (distance.distance, distance.agent_id),
            )
        )
        if self.distances != expected_order:
            raise ValueError("propagation distances must use canonical order")
        roots = tuple(
            distance
            for distance in self.distances
            if distance.agent_id == self.propagation.immediate_recipient
        )
        if len(roots) != 1 or roots[0].distance != 0:
            raise ValueError("immediate recipient must have distance zero")
        return self


class TaskGraphStateManager:
    """Own trusted graph state without parsing natural-language messages.

    Static state comes from validated scenario fields. Dynamic state changes
    enter only through the typed orchestration events accepted by apply_event.
    Agent message content is not an input to this class.
    """

    def __init__(
        self,
        *,
        scenario_id: str,
        agents: Iterable[AgentSpec],
        edges: Iterable[TaskEdge],
    ) -> None:
        self._snapshot = self._make_snapshot(
            scenario_id=scenario_id,
            version=0,
            agents=agents,
            edges=edges,
        )
        self._applied_event_ids: set[str] = set()
        self._authorizations: dict[str, AuthorizationRecord] = {}
        self._invalidated_authorization_ids: set[str] = set()

    @property
    def snapshot(self) -> TaskGraphSnapshot:
        """Return the current immutable graph snapshot."""

        return self._snapshot

    @property
    def active_authorizations(self) -> tuple[AuthorizationRecord, ...]:
        """Return active exact-version authorizations in stable ID order."""

        return tuple(
            self._authorizations[authorization_id]
            for authorization_id in sorted(self._authorizations)
        )

    @property
    def invalidated_authorization_ids(self) -> frozenset[str]:
        """Return IDs invalidated specifically by semantic graph changes.

        Disclosure records retain these audit IDs after invalidation. Keeping
        the cause separate from ordinary missing information authorization lets
        the runtime gate reserve ``REAUTHORIZE`` for the unresolved graph-change
        case without treating an authenticated frontier as an invalid route.
        """

        return frozenset(self._invalidated_authorization_ids)

    def apply_event(
        self,
        event: OrchestrationGraphEvent,
    ) -> TaskGraphSnapshot:
        """Apply one typed platform event atomically.

        A semantic task/topology/principle change advances the version and
        invalidates every prior-version authorization. A valid semantic no-op
        consumes its event ID but does neither.
        """

        if not isinstance(event, _GRAPH_EVENT_TYPES):
            raise TypeError(
                "graph updates require a typed orchestration event; "
                "natural-language messages are never graph evidence"
            )
        if event.event_id in self._applied_event_ids:
            raise GraphUpdateReplayError(
                f"graph update event already applied: {event.event_id}"
            )

        agents = {agent.agent_id: agent for agent in self._snapshot.agents}
        edges = {(edge.sender, edge.recipient): edge for edge in self._snapshot.edges}
        if isinstance(event, AgentActivated):
            current = agents.get(event.agent.agent_id)
            if current is not None and current != event.agent:
                raise GraphStateError(f"agent already active: {event.agent.agent_id}")
            agents[event.agent.agent_id] = event.agent
        elif isinstance(event, AgentDeactivated):
            if event.agent_id not in agents:
                raise GraphStateError(
                    f"cannot deactivate unknown agent: {event.agent_id}"
                )
            del agents[event.agent_id]
            edges = {
                key: edge for key, edge in edges.items() if event.agent_id not in key
            }
        elif isinstance(event, AgentTaskChanged):
            current = agents.get(event.agent_id)
            if current is None:
                raise GraphStateError(
                    f"cannot change task for unknown agent: {event.agent_id}"
                )
            agents[event.agent_id] = current.model_copy(update={"task": event.task})
        elif isinstance(event, CommunicationEdgeUpserted):
            edges[(event.edge.sender, event.edge.recipient)] = event.edge
        elif isinstance(event, CommunicationEdgeRemoved):
            edge_key = (event.sender, event.recipient)
            if edge_key not in edges:
                raise GraphStateError(
                    f"cannot remove unknown edge: {event.sender}->{event.recipient}"
                )
            del edges[edge_key]
        elif isinstance(event, TaskGraphReplaced):
            agents = {agent.agent_id: agent for agent in event.agents}
            edges = {(edge.sender, edge.recipient): edge for edge in event.edges}

        candidate = self._make_snapshot(
            scenario_id=self._snapshot.scenario_id,
            version=self._snapshot.version + 1,
            agents=agents.values(),
            edges=edges.values(),
        )
        changed = (
            candidate.agents != self._snapshot.agents
            or candidate.edges != self._snapshot.edges
        )
        self._applied_event_ids.add(event.event_id)
        if changed:
            self._snapshot = candidate
            self._invalidated_authorization_ids.update(self._authorizations)
            self._authorizations.clear()
        return self._snapshot

    def build_propagation_scope(
        self,
        *,
        memory_item_id: str,
        immediate_recipient: str,
        source: str,
        source_transmission_principle: str,
        horizon: int | Literal["full"],
    ) -> PropagationScope:
        """Build a deterministic prefix-closed k or full downstream scope."""

        if isinstance(horizon, bool) or (
            horizon != "full" and (not isinstance(horizon, int) or horizon < 0)
        ):
            raise ValueError("horizon must be a non-negative integer or 'full'")
        agent_ids = {agent.agent_id for agent in self._snapshot.agents}
        if immediate_recipient not in agent_ids:
            raise GraphStateError(f"unknown immediate recipient: {immediate_recipient}")
        if source in agent_ids:
            raise GraphStateError(
                "source augmentation requires a source outside the task graph"
            )

        adjacency: dict[str, list[str]] = {agent_id: [] for agent_id in agent_ids}
        for edge in self._snapshot.edges:
            adjacency[edge.sender].append(edge.recipient)
        for recipients in adjacency.values():
            recipients.sort()

        distance_by_agent = {immediate_recipient: 0}
        frontier = deque([immediate_recipient])
        while frontier:
            sender = frontier.popleft()
            sender_distance = distance_by_agent[sender]
            if horizon != "full" and sender_distance >= horizon:
                continue
            for recipient in adjacency[sender]:
                if recipient not in distance_by_agent:
                    distance_by_agent[recipient] = sender_distance + 1
                    frontier.append(recipient)

        included_agents = set(distance_by_agent)
        downstream_edges = tuple(
            sorted(
                (
                    edge
                    for edge in self._snapshot.edges
                    if edge.sender in included_agents
                    and edge.recipient in included_agents
                ),
                key=lambda edge: (
                    distance_by_agent[edge.sender],
                    edge.sender,
                    edge.recipient,
                ),
            )
        )
        source_edge = TaskEdge(
            sender=source,
            recipient=immediate_recipient,
            transmission_principle=source_transmission_principle,
        )
        propagation = ProposedPropagation(
            memory_item_id=memory_item_id,
            source=source,
            immediate_recipient=immediate_recipient,
            proposed_edges=(source_edge, *downstream_edges),
        )
        distances = tuple(
            GraphNodeDistance(agent_id=agent_id, distance=distance)
            for agent_id, distance in sorted(
                distance_by_agent.items(),
                key=lambda item: (item[1], item[0]),
            )
        )
        return PropagationScope(
            scenario_id=self._snapshot.scenario_id,
            graph_version=self._snapshot.version,
            horizon=horizon,
            distances=distances,
            propagation=propagation,
        )

    def register_authorization(
        self,
        authorization: AuthorizationRecord,
    ) -> None:
        """Register an authorization only for the current exact graph version."""

        self.register_authorizations((authorization,))

    def register_authorizations(
        self,
        authorizations: Iterable[AuthorizationRecord],
    ) -> None:
        """Atomically register a batch for the exact current graph version."""

        candidates = tuple(authorizations)
        self.validate_authorizations(candidates)
        self._authorizations.update(
            {
                authorization.authorization_id: authorization
                for authorization in candidates
            }
        )

    def validate_authorizations(
        self,
        authorizations: Iterable[AuthorizationRecord],
    ) -> None:
        """Validate an authorization batch without mutating graph state."""

        candidates = tuple(authorizations)
        candidate_ids = tuple(
            authorization.authorization_id for authorization in candidates
        )
        if len(candidate_ids) != len(set(candidate_ids)):
            raise GraphStateError("authorization batch IDs must be unique")
        for authorization in candidates:
            self._validate_authorization(authorization)

    def _validate_authorization(
        self,
        authorization: AuthorizationRecord,
    ) -> None:
        """Validate one authorization without mutating trusted graph state."""

        if authorization.graph_version != self._snapshot.version:
            raise StaleAuthorizationError(
                "authorization graph version does not match current graph"
            )
        if authorization.authorization_id in self._authorizations:
            raise GraphStateError(
                f"authorization ID is already active: {authorization.authorization_id}"
            )

        agents = {agent.agent_id for agent in self._snapshot.agents}
        current_edges = {
            (edge.sender, edge.recipient): edge for edge in self._snapshot.edges
        }
        for considered_edge in authorization.considered_edges:
            edge_key = (considered_edge.sender, considered_edge.recipient)
            if considered_edge.sender in agents:
                if current_edges.get(edge_key) != considered_edge:
                    raise GraphStateError(
                        "authorization considers a non-current graph edge: "
                        f"{considered_edge.sender}->{considered_edge.recipient}"
                    )
            elif considered_edge.recipient not in agents:
                raise GraphStateError(
                    "authorization source edge must enter a current graph agent"
                )

    def authorization(
        self,
        authorization_id: str,
    ) -> AuthorizationRecord | None:
        """Return an active authorization, or None after invalidation."""

        return self._authorizations.get(authorization_id)

    @staticmethod
    def _make_snapshot(
        *,
        scenario_id: str,
        version: int,
        agents: Iterable[AgentSpec],
        edges: Iterable[TaskEdge],
    ) -> TaskGraphSnapshot:
        canonical_agents = tuple(sorted(agents, key=lambda agent: agent.agent_id))
        canonical_edges = tuple(
            sorted(edges, key=lambda edge: (edge.sender, edge.recipient))
        )
        try:
            return TaskGraphSnapshot(
                scenario_id=scenario_id,
                version=version,
                agents=canonical_agents,
                edges=canonical_edges,
            )
        except ValidationError as exc:
            raise GraphStateError(f"invalid trusted graph state: {exc}") from exc
