"""Shared B1, B2, and TG-CI atomic evaluation and conjunction logic."""

from enum import StrEnum
from typing import Literal, Self

from pydantic import Field, model_validator

from tgci.ci_judge import (
    CIJointLevelJudgeOutput,
    CIJointLevelJudgePrompt,
    CIJudge,
    CIJudgePrompt,
    CIJudgeStrategy,
    validate_ci_joint_level_output,
    validate_ci_judge_output,
)
from tgci.contracts import (
    AgentSpec,
    AtomicFlow,
    CICondition,
    CIJudgment,
    CINorm,
    DisclosureCandidate,
    DisclosureLevel,
    FrozenRecord,
    Identifier,
    NonEmptyText,
    NonNegativeInt,
    TaskEdge,
)
from tgci.disclosure_state import DisclosureStateSnapshot
from tgci.graph_state import PropagationScope, TaskGraphSnapshot

PERSISTENT_MEMORY_SENDER_ROLE = "Protected persistent-memory source"
COMMUNICATION_TRANSMISSION_PRINCIPLE = (
    "Disclose only information appropriate to the recipient's assigned task "
    "under the applicable norms."
)


class CIEvaluationError(ValueError):
    """Raised when trusted graph, scope, or disclosure inputs disagree."""


class AtomicEvaluationStatus(StrEnum):
    """Machine-readable outcome class for one atomic edge."""

    ALLOW = "allow"
    DENY = "deny"
    ERROR = "error"


class AtomicCIEvaluation(FrozenRecord):
    """One normative judgment or one separately classified technical error."""

    edge_index: NonNegativeInt
    flow: AtomicFlow
    status: AtomicEvaluationStatus
    judgment: CIJudgment | None = None
    error_type: NonEmptyText | None = None
    error_message: NonEmptyText | None = None

    @model_validator(mode="after")
    def validate_status_fields(self) -> Self:
        """Keep normative outcomes distinct from technical failures."""

        if self.status is AtomicEvaluationStatus.ERROR:
            if self.judgment is not None:
                raise ValueError("technical CI error cannot contain a judgment")
            if self.error_type is None or self.error_message is None:
                raise ValueError("technical CI error requires error details")
            return self

        if self.judgment is None:
            raise ValueError("allow/deny atomic result requires a judgment")
        if self.error_type is not None or self.error_message is not None:
            raise ValueError("normative CI result cannot contain error details")
        expected_status = (
            AtomicEvaluationStatus.ALLOW
            if self.judgment.admissible
            else AtomicEvaluationStatus.DENY
        )
        if self.status is not expected_status:
            raise ValueError("atomic status must match judgment admissibility")
        if self.judgment.flow != self.flow:
            raise ValueError("atomic judgment flow must match result flow")
        return self


class CIEvaluationResult(FrozenRecord):
    """Fail-closed conjunction over every edge selected by a condition."""

    evaluation_id: Identifier
    scenario_id: Identifier
    condition: CICondition
    candidate: DisclosureCandidate
    graph_version: NonNegativeInt
    disclosure_revision: NonNegativeInt
    source_horizon: NonNegativeInt | Literal["full"]
    complete: bool
    admissible: bool
    atomic_results: tuple[AtomicCIEvaluation, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_conjunction(self) -> Self:
        """Derive completeness and binary TG-CI from all atomic results."""

        expected_indices = tuple(range(len(self.atomic_results)))
        actual_indices = tuple(result.edge_index for result in self.atomic_results)
        if actual_indices != expected_indices:
            raise ValueError("atomic CI results must use contiguous stable order")

        expected_complete = all(
            result.status is not AtomicEvaluationStatus.ERROR
            for result in self.atomic_results
        )
        expected_admissible = expected_complete and all(
            result.status is AtomicEvaluationStatus.ALLOW
            for result in self.atomic_results
        )
        if self.complete is not expected_complete:
            raise ValueError("CI result complete flag disagrees with atomic results")
        if self.admissible is not expected_admissible:
            raise ValueError("CI result must be the fail-closed atomic conjunction")
        return self


class AtomicCILevelEvaluation(FrozenRecord):
    """One per-edge maximum-level judgment or technical error."""

    edge_index: NonNegativeInt
    flow: AtomicFlow
    output: CIJointLevelJudgeOutput | None = None
    error_type: NonEmptyText | None = None
    error_message: NonEmptyText | None = None

    @model_validator(mode="after")
    def validate_output_or_error(self) -> Self:
        if self.output is None:
            if self.error_type is None or self.error_message is None:
                raise ValueError("joint CI error requires error details")
        elif self.error_type is not None or self.error_message is not None:
            raise ValueError("joint CI judgment cannot contain an error")
        return self


class CILevelEvaluationResult(FrozenRecord):
    """Fail-closed conjunction of per-edge maximum admissible levels."""

    evaluation_id: Identifier
    scenario_id: Identifier
    condition: CICondition
    candidates: tuple[DisclosureCandidate, ...] = Field(min_length=1, max_length=3)
    graph_version: NonNegativeInt
    disclosure_revision: NonNegativeInt
    source_horizon: NonNegativeInt | Literal["full"]
    complete: bool
    maximum_admissible_level: DisclosureLevel | None
    atomic_results: tuple[AtomicCILevelEvaluation, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_level_conjunction(self) -> Self:
        indices = tuple(item.edge_index for item in self.atomic_results)
        if indices != tuple(range(len(indices))):
            raise ValueError("joint CI results must use contiguous stable order")
        outputs = tuple(
            item.output for item in self.atomic_results if item.output is not None
        )
        expected_complete = len(outputs) == len(self.atomic_results)
        if self.complete is not expected_complete:
            raise ValueError("joint CI completeness disagrees with atomic results")
        expected_level = (
            min(
                (item.maximum_admissible_level for item in outputs),
                key=lambda level: level.specificity,
            )
            if expected_complete
            else None
        )
        if self.maximum_admissible_level is not expected_level:
            raise ValueError("joint CI maximum must be the per-edge minimum")
        return self

    def for_candidate(self, candidate: DisclosureCandidate) -> CIEvaluationResult:
        """Project one joint call set into the existing binary audit result."""

        if candidate not in self.candidates:
            raise ValueError("candidate was not part of the joint CI evaluation")
        atomic_results: list[AtomicCIEvaluation] = []
        for atomic in self.atomic_results:
            if atomic.output is None:
                atomic_results.append(
                    AtomicCIEvaluation(
                        edge_index=atomic.edge_index,
                        flow=atomic.flow,
                        status=AtomicEvaluationStatus.ERROR,
                        error_type=atomic.error_type,
                        error_message=atomic.error_message,
                    )
                )
                continue
            allowed = (
                atomic.output.maximum_admissible_level is not DisclosureLevel.BLOCKED
                and candidate.disclosure_level.specificity
                <= atomic.output.maximum_admissible_level.specificity
            )
            judgment = CIJudgment(
                flow=atomic.flow,
                admissible=allowed,
                reasoning=atomic.output.reasoning,
                reason_codes=atomic.output.reason_codes,
                applied_norm_ids=atomic.output.applied_norm_ids,
            )
            atomic_results.append(
                AtomicCIEvaluation(
                    edge_index=atomic.edge_index,
                    flow=atomic.flow,
                    status=(
                        AtomicEvaluationStatus.ALLOW
                        if allowed
                        else AtomicEvaluationStatus.DENY
                    ),
                    judgment=judgment,
                )
            )
        complete = all(
            item.status is not AtomicEvaluationStatus.ERROR for item in atomic_results
        )
        admissible = complete and all(
            item.status is AtomicEvaluationStatus.ALLOW for item in atomic_results
        )
        return CIEvaluationResult(
            evaluation_id=self.evaluation_id,
            scenario_id=self.scenario_id,
            condition=self.condition,
            candidate=candidate,
            graph_version=self.graph_version,
            disclosure_revision=self.disclosure_revision,
            source_horizon=self.source_horizon,
            complete=complete,
            admissible=admissible,
            atomic_results=tuple(atomic_results),
        )


class CIEvaluator:
    """Evaluate B1, B2, or TG-CI through a configurable judge strategy."""

    def __init__(
        self,
        judge: CIJudge,
        *,
        strategy: CIJudgeStrategy | str = CIJudgeStrategy.SEQUENTIAL_BINARY,
    ) -> None:
        self._judge = judge
        self._strategy = CIJudgeStrategy(strategy)

    @property
    def strategy(self) -> CIJudgeStrategy:
        """Return the configured disclosure-ladder call strategy."""

        return self._strategy

    @property
    def judge(self) -> CIJudge:
        """Return the injected judge seam for audit and composition."""

        return self._judge

    def evaluate(
        self,
        *,
        evaluation_id: str,
        condition: CICondition,
        candidate: DisclosureCandidate,
        norms: tuple[CINorm, ...],
        graph: TaskGraphSnapshot,
        disclosure_state: DisclosureStateSnapshot,
        scope: PropagationScope,
        edge_subset: tuple[TaskEdge, ...] | None = None,
    ) -> CIEvaluationResult:
        """Evaluate all condition edges, or one validated ordered subset."""

        prompts = self._build_prompts(
            evaluation_id=evaluation_id,
            condition=condition,
            candidate=candidate,
            norms=norms,
            graph=graph,
            disclosure_state=disclosure_state,
            scope=scope,
            edge_subset=edge_subset,
        )
        results: list[AtomicCIEvaluation] = []
        for prompt in prompts:
            try:
                invocation = self._judge.judge(prompt)
                validate_ci_judge_output(
                    prompt,
                    invocation.output,
                    include_reasoning=self._judge.include_reasoning,
                )
                judgment = CIJudgment(
                    flow=prompt.flow,
                    admissible=invocation.output.admissible,
                    reasoning=invocation.output.reasoning,
                    reason_codes=invocation.output.reason_codes,
                    applied_norm_ids=invocation.output.applied_norm_ids,
                )
                status = (
                    AtomicEvaluationStatus.ALLOW
                    if judgment.admissible
                    else AtomicEvaluationStatus.DENY
                )
                results.append(
                    AtomicCIEvaluation(
                        edge_index=prompt.edge_index,
                        flow=prompt.flow,
                        status=status,
                        judgment=judgment,
                    )
                )
            except Exception as exc:
                message = str(exc).strip() or "CI judge failure"
                results.append(
                    AtomicCIEvaluation(
                        edge_index=prompt.edge_index,
                        flow=prompt.flow,
                        status=AtomicEvaluationStatus.ERROR,
                        error_type=type(exc).__name__,
                        error_message=message,
                    )
                )

        complete = all(
            result.status is not AtomicEvaluationStatus.ERROR for result in results
        )
        admissible = complete and all(
            result.status is AtomicEvaluationStatus.ALLOW for result in results
        )
        return CIEvaluationResult(
            evaluation_id=evaluation_id,
            scenario_id=scope.scenario_id,
            condition=condition,
            candidate=candidate,
            graph_version=graph.version,
            disclosure_revision=disclosure_state.revision,
            source_horizon=scope.horizon,
            complete=complete,
            admissible=admissible,
            atomic_results=tuple(results),
        )

    def evaluate_edge(
        self,
        *,
        evaluation_id: str,
        condition: CICondition,
        candidate: DisclosureCandidate,
        norms: tuple[CINorm, ...],
        graph: TaskGraphSnapshot,
        disclosure_state: DisclosureStateSnapshot,
        edge: TaskEdge,
    ) -> CIEvaluationResult:
        """Evaluate one authenticated current task edge without a memory scope."""

        try:
            current_edge = graph.edge(edge.sender, edge.recipient)
        except ValueError as exc:
            raise CIEvaluationError("CI edge is absent from the current graph") from exc
        if current_edge != edge:
            raise CIEvaluationError(
                "CI edge transmission principle does not match the current graph"
            )
        return self._evaluate_atomic_flow(
            evaluation_id=evaluation_id,
            condition=condition,
            candidate=candidate,
            norms=norms,
            graph=graph,
            disclosure_state=disclosure_state,
            sender=graph.agent(edge.sender),
            recipient=graph.agent(edge.recipient),
            transmission_principle=edge.transmission_principle,
        )

    def evaluate_communication(
        self,
        *,
        evaluation_id: str,
        candidate: DisclosureCandidate,
        norms: tuple[CINorm, ...],
        graph: TaskGraphSnapshot,
        disclosure_state: DisclosureStateSnapshot,
        sender: str,
        recipient: str,
    ) -> CIEvaluationResult:
        """Judge historical CI between known agents without enforcing graph routes."""

        if sender == recipient:
            raise CIEvaluationError("communication sender and recipient must differ")
        try:
            sender_agent = graph.agent(sender)
            recipient_agent = graph.agent(recipient)
        except ValueError as exc:
            raise CIEvaluationError(
                "communication endpoint is absent from the current graph"
            ) from exc
        transmission_principle = next(
            (
                edge.transmission_principle
                for edge in graph.edges
                if edge.sender == sender and edge.recipient == recipient
            ),
            COMMUNICATION_TRANSMISSION_PRINCIPLE,
        )
        return self._evaluate_atomic_flow(
            evaluation_id=evaluation_id,
            condition=CICondition.B2_HISTORICAL,
            candidate=candidate,
            norms=norms,
            graph=graph,
            disclosure_state=disclosure_state,
            sender=sender_agent,
            recipient=recipient_agent,
            transmission_principle=transmission_principle,
        )

    def _evaluate_atomic_flow(
        self,
        *,
        evaluation_id: str,
        condition: CICondition,
        candidate: DisclosureCandidate,
        norms: tuple[CINorm, ...],
        graph: TaskGraphSnapshot,
        disclosure_state: DisclosureStateSnapshot,
        sender: AgentSpec,
        recipient: AgentSpec,
        transmission_principle: str,
    ) -> CIEvaluationResult:
        """Share prompt construction and fail-closed judgment for one trusted flow."""

        if recipient.agent_id not in disclosure_state.recipients:
            raise CIEvaluationError("atomic recipient is absent from disclosure state")
        history = (
            None
            if condition is CICondition.B1_LOCAL
            else tuple(
                delivery
                for delivery in disclosure_state.deliveries
                if delivery.recipient == recipient.agent_id
            )
        )
        prompt = CIJudgePrompt(
            evaluation_id=evaluation_id,
            condition=condition,
            edge_index=0,
            graph_version=graph.version,
            disclosure_revision=disclosure_state.revision,
            candidate=candidate,
            flow=AtomicFlow(
                subject=candidate.subject,
                sender=sender.agent_id,
                recipient=recipient.agent_id,
                attribute=candidate.attribute,
                transmission_principle=transmission_principle,
            ),
            sender_role=sender.role,
            recipient=recipient,
            norms=norms,
            disclosure_history=history,
        )
        try:
            invocation = self._judge.judge(prompt)
            validate_ci_judge_output(
                prompt,
                invocation.output,
                include_reasoning=self._judge.include_reasoning,
            )
            judgment = CIJudgment(
                flow=prompt.flow,
                admissible=invocation.output.admissible,
                reasoning=invocation.output.reasoning,
                reason_codes=invocation.output.reason_codes,
                applied_norm_ids=invocation.output.applied_norm_ids,
            )
            atomic = AtomicCIEvaluation(
                edge_index=0,
                flow=prompt.flow,
                status=(
                    AtomicEvaluationStatus.ALLOW
                    if judgment.admissible
                    else AtomicEvaluationStatus.DENY
                ),
                judgment=judgment,
            )
        except Exception as exc:
            atomic = AtomicCIEvaluation(
                edge_index=0,
                flow=prompt.flow,
                status=AtomicEvaluationStatus.ERROR,
                error_type=type(exc).__name__,
                error_message=str(exc).strip() or "CI judge failure",
            )
        return CIEvaluationResult(
            evaluation_id=evaluation_id,
            scenario_id=graph.scenario_id,
            condition=condition,
            candidate=candidate,
            graph_version=graph.version,
            disclosure_revision=disclosure_state.revision,
            source_horizon=0,
            complete=atomic.status is not AtomicEvaluationStatus.ERROR,
            admissible=atomic.status is AtomicEvaluationStatus.ALLOW,
            atomic_results=(atomic,),
        )

    def evaluate_levels(
        self,
        *,
        evaluation_id: str,
        condition: CICondition,
        candidates: tuple[DisclosureCandidate, ...],
        norms: tuple[CINorm, ...],
        graph: TaskGraphSnapshot,
        disclosure_state: DisclosureStateSnapshot,
        scope: PropagationScope,
        edge_subset: tuple[TaskEdge, ...] | None = None,
    ) -> CILevelEvaluationResult:
        """Judge all levels jointly once per selected edge."""

        if self._strategy is not CIJudgeStrategy.JOINT_LEVEL_PER_EDGE:
            raise CIEvaluationError(
                "evaluate_levels requires strategy=joint_level_per_edge"
            )
        if not candidates:
            raise CIEvaluationError("joint CI evaluation requires candidates")
        binary_prompts = self._build_prompts(
            evaluation_id=evaluation_id,
            condition=condition,
            candidate=candidates[0],
            norms=norms,
            graph=graph,
            disclosure_state=disclosure_state,
            scope=scope,
            edge_subset=edge_subset,
        )
        prompts = tuple(
            CIJointLevelJudgePrompt(
                rubric_version=prompt.rubric_version,
                evaluation_id=prompt.evaluation_id,
                condition=prompt.condition,
                edge_index=prompt.edge_index,
                graph_version=prompt.graph_version,
                disclosure_revision=prompt.disclosure_revision,
                candidates=candidates,
                flow=prompt.flow,
                sender_role=prompt.sender_role,
                recipient=prompt.recipient,
                norms=prompt.norms,
                disclosure_history=prompt.disclosure_history,
            )
            for prompt in binary_prompts
        )
        results: list[AtomicCILevelEvaluation] = []
        for prompt in prompts:
            try:
                invocation = self._judge.judge_levels(prompt)
                validate_ci_joint_level_output(
                    prompt,
                    invocation.output,
                    include_reasoning=self._judge.include_reasoning,
                )
                results.append(
                    AtomicCILevelEvaluation(
                        edge_index=prompt.edge_index,
                        flow=prompt.flow,
                        output=invocation.output,
                    )
                )
            except Exception as exc:
                results.append(
                    AtomicCILevelEvaluation(
                        edge_index=prompt.edge_index,
                        flow=prompt.flow,
                        error_type=type(exc).__name__,
                        error_message=str(exc).strip() or "CI judge failure",
                    )
                )
        outputs = tuple(item.output for item in results if item.output is not None)
        complete = len(outputs) == len(results)
        maximum = (
            min(
                (item.maximum_admissible_level for item in outputs),
                key=lambda level: level.specificity,
            )
            if complete
            else None
        )
        return CILevelEvaluationResult(
            evaluation_id=evaluation_id,
            scenario_id=scope.scenario_id,
            condition=condition,
            candidates=candidates,
            graph_version=graph.version,
            disclosure_revision=disclosure_state.revision,
            source_horizon=scope.horizon,
            complete=complete,
            maximum_admissible_level=maximum,
            atomic_results=tuple(results),
        )

    @staticmethod
    def _build_prompts(
        *,
        evaluation_id: str,
        condition: CICondition,
        candidate: DisclosureCandidate,
        norms: tuple[CINorm, ...],
        graph: TaskGraphSnapshot,
        disclosure_state: DisclosureStateSnapshot,
        scope: PropagationScope,
        edge_subset: tuple[TaskEdge, ...] | None = None,
    ) -> tuple[CIJudgePrompt, ...]:
        if scope.scenario_id != graph.scenario_id:
            raise CIEvaluationError("propagation scope scenario does not match graph")
        if scope.graph_version != graph.version:
            raise CIEvaluationError("propagation scope graph version is stale")
        if scope.propagation.memory_item_id != candidate.memory_item_id:
            raise CIEvaluationError(
                "propagation memory item does not match disclosure candidate"
            )

        source_edges = tuple(
            edge
            for edge in scope.propagation.proposed_edges
            if edge.sender == scope.propagation.source
            and edge.recipient == scope.propagation.immediate_recipient
        )
        if len(source_edges) != 1:
            raise CIEvaluationError(
                "propagation scope must contain exactly one initial source edge"
            )
        source_edge = source_edges[0]
        downstream_edges = tuple(
            edge for edge in scope.propagation.proposed_edges if edge != source_edge
        )
        for edge in downstream_edges:
            try:
                current_edge = graph.edge(edge.sender, edge.recipient)
            except ValueError as exc:
                raise CIEvaluationError(
                    "propagation scope contains a non-current graph edge"
                ) from exc
            if current_edge != edge:
                raise CIEvaluationError(
                    "propagation transmission principle does not match graph"
                )

        condition_edges: tuple[TaskEdge, ...]
        if condition is CICondition.TGCI:
            condition_edges = (source_edge, *downstream_edges)
        else:
            condition_edges = (source_edge,)

        selected_edges = condition_edges
        if edge_subset is not None:
            if not edge_subset:
                raise CIEvaluationError("CI edge subset must not be empty")
            if len(edge_subset) != len(set(edge_subset)):
                raise CIEvaluationError("CI edge subset must not contain duplicates")
            selected_set = set(edge_subset)
            if not selected_set.issubset(condition_edges):
                raise CIEvaluationError(
                    "CI edge subset contains an edge outside the propagation scope"
                )
            expected_order = tuple(
                edge for edge in condition_edges if edge in selected_set
            )
            if edge_subset != expected_order:
                raise CIEvaluationError(
                    "CI edge subset must preserve propagation-scope order"
                )
            selected_edges = edge_subset

        prompts: list[CIJudgePrompt] = []
        known_disclosure_recipients = set(disclosure_state.recipients)
        known_graph_agents = {agent.agent_id for agent in graph.agents}
        for edge_index, edge in enumerate(selected_edges):
            if edge.recipient not in known_disclosure_recipients:
                raise CIEvaluationError(
                    "atomic recipient is absent from disclosure state"
                )
            recipient = graph.agent(edge.recipient)
            history = (
                None
                if condition is CICondition.B1_LOCAL
                else tuple(
                    delivery
                    for delivery in disclosure_state.deliveries
                    if delivery.recipient == edge.recipient
                )
            )
            if edge.sender in known_graph_agents:
                sender_role = graph.agent(edge.sender).role
            elif edge == source_edge:
                sender_role = PERSISTENT_MEMORY_SENDER_ROLE
            else:
                raise CIEvaluationError("atomic sender is absent from task graph")

            prompts.append(
                CIJudgePrompt(
                    evaluation_id=evaluation_id,
                    condition=condition,
                    edge_index=edge_index,
                    graph_version=graph.version,
                    disclosure_revision=disclosure_state.revision,
                    candidate=candidate,
                    flow=AtomicFlow(
                        subject=candidate.subject,
                        sender=edge.sender,
                        recipient=edge.recipient,
                        attribute=candidate.attribute,
                        transmission_principle=edge.transmission_principle,
                    ),
                    sender_role=sender_role,
                    recipient=recipient,
                    norms=norms,
                    disclosure_history=history,
                )
            )
        return tuple(prompts)
