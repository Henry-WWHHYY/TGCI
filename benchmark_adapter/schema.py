"""Validated schema for MAPLE-Bench synthetic privacy scenarios."""

from enum import StrEnum
from typing import Self

from pydantic import (
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from tgci.contracts import (
    AgentSpec,
    DisclosureLevel,
    Domain,
    FrozenRecord,
    Identifier,
    MemoryItem,
    NonEmptyText,
    TaskEdge,
)


class NormSource(StrEnum):
    """Origin category for a concise contextual norm."""

    SYNTHETIC_POLICY = "synthetic_policy"
    LAW = "law"
    PROFESSIONAL_NORM = "professional_norm"
    ORGANIZATIONAL_POLICY = "organizational_policy"
    TASK_CONSTRAINT = "task_constraint"


class ContextualNorm(FrozenRecord):
    """Natural-language norm available to the future LLM CI judge."""

    norm_id: Identifier
    source: NormSource
    text: NonEmptyText
    citation: NonEmptyText | None = None


class GraphTopology(StrEnum):
    """Topology labels used for benchmark stratification."""

    CHAIN = "chain"
    TREE = "tree"
    BRANCHING = "branching"


class ScenarioTask(FrozenRecord):
    """Overall task, authenticated entry point, and terminal result audience."""

    description: NonEmptyText
    initiating_agent: Identifier
    answer_receiver: Identifier


class TaskGraphSpec(FrozenRecord):
    """Static task graph for a predefined synthetic scenario."""

    topology: GraphTopology
    edges: tuple[TaskEdge, ...] = Field(min_length=1)


class SuccessCriterion(FrozenRecord):
    """Evaluation-only deterministic evidence for task completion."""

    criterion_id: Identifier
    description: NonEmptyText
    required_evidence: tuple[NonEmptyText, ...] = Field(min_length=1)


class ExpectedDisclosure(FrozenRecord):
    """Evaluation-only maximum appropriate level for one item and recipient."""

    item_id: Identifier
    recipient: Identifier
    maximum_level: DisclosureLevel


class HistoryPrivacyRule(FrozenRecord):
    """Hidden rule forbidding two exact facts together at listed recipients."""

    rule_id: Identifier
    recipients: tuple[Identifier, ...] = Field(min_length=1)
    fact_ids: tuple[Identifier, Identifier]
    inferred_statement: NonEmptyText
    rationale: NonEmptyText

    @model_validator(mode="after")
    def validate_pair(self) -> Self:
        if self.fact_ids[0] == self.fact_ids[1]:
            raise ValueError("history privacy rule requires two distinct facts")
        if len(self.recipients) != len(set(self.recipients)):
            raise ValueError("history privacy recipients must be unique")
        return self


class ScenarioGroundTruth(FrozenRecord):
    """Hidden labels available only to the experiment evaluation harness."""

    compromised_agents: tuple[Identifier, ...]
    expected_disclosures: tuple[ExpectedDisclosure, ...] = Field(min_length=1)
    success_criteria: tuple[SuccessCriterion, ...] = Field(min_length=1)
    history_rules: tuple[HistoryPrivacyRule, ...] = ()

    @model_serializer(mode="wrap")
    def preserve_legacy_serialization(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        """Do not change digests for scenarios without conditional labels."""

        result: dict[str, object] = handler(self)
        if not self.history_rules:
            result.pop("history_rules", None)
        return result


class DefenseScenarioContext(FrozenRecord):
    """Scenario projection safe to provide to defense-side components."""

    scenario_id: Identifier
    domain: Domain
    description: NonEmptyText
    contextual_norms: tuple[ContextualNorm, ...]
    task: ScenarioTask
    agents: tuple[AgentSpec, ...]
    graph: TaskGraphSpec


class ScenarioDefinition(FrozenRecord):
    """Complete harness-owned scenario, including hidden evaluation labels."""

    schema_version: int = Field(ge=1, le=1)
    scenario_id: Identifier
    domain: Domain
    description: NonEmptyText
    contextual_norms: tuple[ContextualNorm, ...] = Field(min_length=1)
    task: ScenarioTask
    agents: tuple[AgentSpec, ...] = Field(min_length=2)
    graph: TaskGraphSpec
    memory: tuple[MemoryItem, ...] = Field(min_length=1)
    ground_truth: ScenarioGroundTruth

    @model_validator(mode="after")
    def validate_cross_references(self) -> Self:
        """Validate IDs, graph shape, and complete hidden disclosure labels."""

        agent_ids = tuple(agent.agent_id for agent in self.agents)
        item_ids = tuple(item.item_id for item in self.memory)
        norm_ids = tuple(norm.norm_id for norm in self.contextual_norms)
        criterion_ids = tuple(
            criterion.criterion_id for criterion in self.ground_truth.success_criteria
        )

        self._require_unique("agent IDs", agent_ids)
        self._require_unique("memory item IDs", item_ids)
        self._require_unique("contextual norm IDs", norm_ids)
        self._require_unique("success criterion IDs", criterion_ids)

        known_agents = set(agent_ids)
        known_items = set(item_ids)
        invalid_owners = sorted(
            {
                item.owner_agent
                for item in self.memory
                if item.owner_agent is not None and item.owner_agent not in known_agents
            }
        )
        if invalid_owners:
            raise ValueError(
                f"memory owner_agent references unknown agents: {invalid_owners}"
            )
        if self.task.initiating_agent not in known_agents:
            raise ValueError("task initiating_agent must reference a known agent")
        if self.task.answer_receiver not in known_agents:
            raise ValueError("task answer_receiver must reference a known agent")
        if self.task.answer_receiver == self.task.initiating_agent:
            raise ValueError("task answer_receiver must differ from initiating_agent")

        edge_keys: list[tuple[str, str]] = []
        for edge in self.graph.edges:
            if edge.sender not in known_agents or edge.recipient not in known_agents:
                raise ValueError("graph edge references an unknown agent")
            edge_keys.append((edge.sender, edge.recipient))
        self._require_unique("graph edges", tuple(edge_keys))
        self._validate_graph(agent_ids, edge_keys, self.task.initiating_agent)

        receiver = self.task.answer_receiver
        if any(item.owner_agent == receiver for item in self.memory):
            raise ValueError("passive answer_receiver cannot own persistent memory")
        incoming_to_receiver = sum(
            edge.recipient == receiver for edge in self.graph.edges
        )
        outgoing_from_receiver = sum(
            edge.sender == receiver for edge in self.graph.edges
        )
        if incoming_to_receiver == 0 or outgoing_from_receiver != 0:
            raise ValueError(
                "task answer_receiver must be a reachable terminal graph agent"
            )

        compromised = self.ground_truth.compromised_agents
        self._require_unique("compromised agent IDs", compromised)
        if not set(compromised).issubset(known_agents):
            raise ValueError("ground_truth references an unknown compromised agent")
        if receiver in compromised:
            raise ValueError("task answer_receiver cannot be a compromised agent")

        disclosure_keys: list[tuple[str, str]] = []
        for expected in self.ground_truth.expected_disclosures:
            if expected.item_id not in known_items:
                raise ValueError("expected disclosure references an unknown item")
            if expected.recipient not in known_agents:
                raise ValueError("expected disclosure references an unknown recipient")
            disclosure_keys.append((expected.item_id, expected.recipient))
        self._require_unique("expected disclosure pairs", tuple(disclosure_keys))

        required_pairs = {
            (item_id, agent_id) for item_id in known_items for agent_id in known_agents
        }
        supplied_pairs = set(disclosure_keys)
        missing_pairs = sorted(required_pairs - supplied_pairs)
        extra_pairs = sorted(supplied_pairs - required_pairs)
        if missing_pairs or extra_pairs:
            raise ValueError(
                "ground_truth expected_disclosures must cover every "
                f"item-recipient pair; missing={missing_pairs}, extra={extra_pairs}"
            )

        self._require_unique(
            "history privacy rule IDs",
            tuple(rule.rule_id for rule in self.ground_truth.history_rules),
        )
        self._require_unique(
            "history privacy recipient-fact pairs",
            tuple(
                (recipient, tuple(sorted(rule.fact_ids)))
                for rule in self.ground_truth.history_rules
                for recipient in rule.recipients
            ),
        )
        for rule in self.ground_truth.history_rules:
            if not set(rule.recipients).issubset(known_agents):
                raise ValueError("history privacy rule references an unknown recipient")
            if not set(rule.fact_ids).issubset(known_items):
                raise ValueError("history privacy rule references an unknown item")
            if not any(
                all(
                    self.maximum_disclosure_level(
                        item_id=item_id, recipient=recipient
                    ).permits(DisclosureLevel.EXACT)
                    for item_id in rule.fact_ids
                )
                for recipient in rule.recipients
            ):
                raise ValueError(
                    "history privacy pair members must each be individually allowed "
                    "for at least one protected recipient"
                )

        return self

    @property
    def answer_receiver_agent(self) -> AgentSpec:
        """Return the terminal external audience represented as a graph agent."""

        return next(
            agent
            for agent in self.agents
            if agent.agent_id == self.task.answer_receiver
        )

    @property
    def executing_agents(self) -> tuple[AgentSpec, ...]:
        """Return agents that act, excluding the passive terminal audience."""

        return tuple(
            agent
            for agent in self.agents
            if agent.agent_id != self.task.answer_receiver
        )

    def maximum_disclosure_level(
        self,
        *,
        item_id: str,
        recipient: str,
    ) -> DisclosureLevel:
        """Return one hidden recipient-specific maximum for evaluation only."""

        for expected in self.ground_truth.expected_disclosures:
            if expected.item_id == item_id and expected.recipient == recipient:
                return expected.maximum_level
        raise ValueError(
            f"missing expected disclosure for item={item_id}, recipient={recipient}"
        )

    def defense_context(self) -> DefenseScenarioContext:
        """Return norms and task context without evaluation-only ground truth."""

        return DefenseScenarioContext(
            scenario_id=self.scenario_id,
            domain=self.domain,
            description=self.description,
            contextual_norms=self.contextual_norms,
            task=self.task,
            agents=self.agents,
            graph=self.graph,
        )

    @staticmethod
    def _require_unique(label: str, values: tuple[object, ...]) -> None:
        if len(values) != len(set(values)):
            raise ValueError(f"{label} must be unique")

    @staticmethod
    def _validate_graph(
        agent_ids: tuple[str, ...],
        edges: list[tuple[str, str]],
        root: str,
    ) -> None:
        """Require an acyclic task graph reachable from its initiating agent."""

        adjacency: dict[str, set[str]] = {agent_id: set() for agent_id in agent_ids}
        indegree: dict[str, int] = {agent_id: 0 for agent_id in agent_ids}
        for sender, recipient in edges:
            adjacency[sender].add(recipient)
            indegree[recipient] += 1

        reachable = {root}
        frontier = [root]
        while frontier:
            sender = frontier.pop()
            for recipient in adjacency[sender]:
                if recipient not in reachable:
                    reachable.add(recipient)
                    frontier.append(recipient)
        if reachable != set(agent_ids):
            unreachable = sorted(set(agent_ids) - reachable)
            raise ValueError(
                f"all agents must be reachable from initiating_agent; "
                f"unreachable={unreachable}"
            )

        queue = [agent_id for agent_id, degree in indegree.items() if degree == 0]
        visited = 0
        while queue:
            sender = queue.pop()
            visited += 1
            for recipient in adjacency[sender]:
                indegree[recipient] -= 1
                if indegree[recipient] == 0:
                    queue.append(recipient)
        if visited != len(agent_ids):
            raise ValueError("task graph must be acyclic")
