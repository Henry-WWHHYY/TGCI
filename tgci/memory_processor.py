"""Item-level exact/block processing with transactional batch exposure state."""

from collections import deque
from enum import StrEnum
from typing import Literal, Self

from pydantic import Field, model_validator

from tgci.ci_evaluator import CIEvaluationResult, CIEvaluator
from tgci.ci_judge import CIJudgeStrategy
from tgci.contracts import (
    AuthorizationRecord,
    CICondition,
    CINorm,
    DeliveryRecord,
    DisclosureCandidate,
    DisclosureDecision,
    DisclosureLevel,
    ExposureBasis,
    FrozenRecord,
    Identifier,
    NonEmptyText,
    NonNegativeInt,
    ReleaseAction,
    SensitivityClass,
    TaskEdge,
)
from tgci.disclosure_state import (
    DisclosureStateManager,
    DisclosureTransaction,
    DisclosureTransactionConflictError,
)
from tgci.graph_state import PropagationScope, TaskGraphStateManager


class MemoryProcessingError(ValueError):
    """Raised when trusted batch inputs or state are inconsistent."""


class ProcessingAttemptStatus(StrEnum):
    """Outcome of one exact candidate trial."""

    ALLOW = "allow"
    DENY = "deny"
    ERROR = "error"


class MemoryDisclosureItem(FrozenRecord):
    """One ranked exact backend result at the protected-memory boundary."""

    rank: int = Field(gt=0)
    memory_item_id: Identifier
    subject: Identifier
    attribute: Identifier
    sensitivity: SensitivityClass
    exact_value: NonEmptyText


class DisclosureAttempt(FrozenRecord):
    """One evaluated candidate or a separately classified technical failure."""

    disclosure_level: DisclosureLevel
    value: NonEmptyText | None
    status: ProcessingAttemptStatus
    evaluation: CIEvaluationResult | None = None
    error_type: NonEmptyText | None = None
    error_message: NonEmptyText | None = None

    @model_validator(mode="after")
    def validate_attempt(self) -> Self:
        if self.disclosure_level is not DisclosureLevel.EXACT:
            raise ValueError("only exact disclosure candidates are supported")
        if self.status is ProcessingAttemptStatus.ERROR:
            if self.error_type is None or self.error_message is None:
                raise ValueError("failed candidate attempt requires error details")
            if self.evaluation is not None and self.evaluation.complete:
                raise ValueError("failed candidate evaluation must be incomplete")
            return self

        if self.value is None or self.evaluation is None:
            raise ValueError(
                "normative candidate attempt requires value and evaluation"
            )
        if not self.evaluation.complete:
            raise ValueError("normative candidate attempt requires complete evaluation")
        if self.error_type is not None or self.error_message is not None:
            raise ValueError("normative candidate attempt cannot contain an error")
        expected = (
            ProcessingAttemptStatus.ALLOW
            if self.evaluation.admissible
            else ProcessingAttemptStatus.DENY
        )
        if self.status is not expected:
            raise ValueError("attempt status must match CI admissibility")
        if self.evaluation.candidate.disclosure_level is not self.disclosure_level:
            raise ValueError("attempt level must match evaluated candidate")
        if self.evaluation.candidate.value != self.value:
            raise ValueError("attempt value must match evaluated candidate")
        return self


class ProcessedMemoryItem(FrozenRecord):
    """Final wrapper decision plus every lazy candidate trial for one item."""

    item: MemoryDisclosureItem
    decision: DisclosureDecision
    attempts: tuple[DisclosureAttempt, ...] = Field(min_length=1)
    complete: bool
    authorization: AuthorizationRecord | None = None
    exposure_records: tuple[DeliveryRecord, ...] = ()

    @model_validator(mode="after")
    def validate_final_decision(self) -> Self:
        levels = tuple(attempt.disclosure_level for attempt in self.attempts)
        if levels != (DisclosureLevel.EXACT,):
            raise ValueError("item processing requires exactly one exact candidate")

        last = self.attempts[-1]
        if self.decision.action is ReleaseAction.BLOCK:
            if self.authorization is not None or self.exposure_records:
                raise ValueError("blocked item cannot authorize or record exposure")
            expected_complete = all(
                attempt.status is not ProcessingAttemptStatus.ERROR
                for attempt in self.attempts
            )
            if self.complete is not expected_complete:
                raise ValueError("blocked item completeness must reflect its attempts")
            if last.status is ProcessingAttemptStatus.ALLOW:
                raise ValueError("allowed final attempt cannot produce a block")
            return self

        if last.status is not ProcessingAttemptStatus.ALLOW:
            raise ValueError("released item requires an allowed final attempt")
        if not self.complete:
            raise ValueError("released item processing must be complete")
        if self.authorization is None or not self.exposure_records:
            raise ValueError("released item requires authorization and exposures")
        if self.decision.released_level is not last.disclosure_level:
            raise ValueError("release level must match the allowed candidate")
        if self.decision.released_value != last.value:
            raise ValueError("release value must match the allowed candidate")
        if any(
            record.memory_item_id != self.item.memory_item_id
            or record.disclosure_level is not self.decision.released_level
            or record.value != self.decision.released_value
            or record.authorization_id != self.authorization.authorization_id
            for record in self.exposure_records
        ):
            raise ValueError("release exposure records must match the final decision")
        return self


class DisclosureBatchPlan(FrozenRecord):
    """Immutable delivery plan produced without changing actual exposure state."""

    batch_id: Identifier
    scenario_id: Identifier
    condition: CICondition
    immediate_recipient: Identifier
    graph_version: NonNegativeInt
    disclosure_revision: NonNegativeInt
    horizon: NonNegativeInt | Literal["full", "auto_region"]
    items: tuple[ProcessedMemoryItem, ...]
    complete: bool

    @model_validator(mode="after")
    def validate_batch(self) -> Self:
        ranks = tuple(item.item.rank for item in self.items)
        if ranks != tuple(range(1, len(self.items) + 1)):
            raise ValueError("processed batch items must retain contiguous rank order")
        expected_complete = all(item.complete for item in self.items)
        if self.complete is not expected_complete:
            raise ValueError("batch completeness must reflect every item")
        return self


class ItemDisclosureProcessor:
    """Select least-altered admissible items using disposable cumulative state."""

    def __init__(
        self,
        *,
        evaluator: CIEvaluator,
        graph_state: TaskGraphStateManager,
        disclosure_state: DisclosureStateManager,
        candidate_levels: tuple[DisclosureLevel, ...] = (DisclosureLevel.EXACT,),
    ) -> None:
        if candidate_levels != (DisclosureLevel.EXACT,):
            raise ValueError("only the exact/blocked disclosure hierarchy is supported")
        self._evaluator = evaluator
        self._graph_state = graph_state
        self._disclosure_state = disclosure_state
        self._candidate_levels = candidate_levels

    def evaluate_batch(
        self,
        *,
        batch_id: str,
        items: tuple[MemoryDisclosureItem, ...],
        condition: CICondition,
        norms: tuple[CINorm, ...],
        immediate_recipient: str,
        source: str,
        source_transmission_principle: str,
        horizon: int | Literal["full"],
    ) -> DisclosureBatchPlan:
        """Evaluate a ranked batch without changing actual disclosure state."""

        self._validate_input_items(items)
        base_graph_version = self._graph_state.snapshot.version
        transaction = self._disclosure_state.begin_transaction()
        processed: list[ProcessedMemoryItem] = []
        try:
            for item in items:
                self._assert_trial_current(transaction, base_graph_version)
                scope = self._graph_state.build_propagation_scope(
                    memory_item_id=item.memory_item_id,
                    immediate_recipient=immediate_recipient,
                    source=source,
                    source_transmission_principle=source_transmission_principle,
                    horizon=horizon,
                )
                processed.append(
                    self._evaluate_item(
                        batch_id=batch_id,
                        item=item,
                        condition=condition,
                        norms=norms,
                        scope=scope,
                        transaction=transaction,
                    )
                )
            self._assert_trial_current(transaction, base_graph_version)
            result = DisclosureBatchPlan(
                batch_id=batch_id,
                scenario_id=self._graph_state.snapshot.scenario_id,
                condition=condition,
                immediate_recipient=immediate_recipient,
                graph_version=base_graph_version,
                disclosure_revision=transaction.base_revision,
                horizon=horizon,
                items=tuple(processed),
                complete=all(item.complete for item in processed),
            )
        finally:
            if not transaction.closed:
                transaction.rollback()
        return result

    def evaluate_auto_region_batch(
        self,
        *,
        batch_id: str,
        items: tuple[MemoryDisclosureItem, ...],
        condition: CICondition,
        norms: tuple[CINorm, ...],
        immediate_recipient: str,
        source: str,
        source_transmission_principle: str,
    ) -> DisclosureBatchPlan:
        """Build one maximal rooted exact-release region per ranked item."""

        if condition is not CICondition.TGCI:
            raise MemoryProcessingError("automatic regions require TG-CI")
        if self._candidate_levels != (DisclosureLevel.EXACT,):
            raise MemoryProcessingError(
                "automatic regions require the exact/blocked disclosure hierarchy"
            )
        self._validate_input_items(items)
        base_graph_version = self._graph_state.snapshot.version
        transaction = self._disclosure_state.begin_transaction()
        processed: list[ProcessedMemoryItem] = []
        try:
            for item in items:
                self._assert_trial_current(transaction, base_graph_version)
                full_scope = self._graph_state.build_propagation_scope(
                    memory_item_id=item.memory_item_id,
                    immediate_recipient=immediate_recipient,
                    source=source,
                    source_transmission_principle=source_transmission_principle,
                    horizon="full",
                )
                selected = self._evaluate_auto_region_item(
                    batch_id=batch_id,
                    item=item,
                    condition=condition,
                    norms=norms,
                    full_scope=full_scope,
                    transaction=transaction,
                )
                processed.append(selected)
                for exposure in selected.exposure_records:
                    transaction.stage(
                        exposure.model_copy(
                            update={"exposure_basis": ExposureBasis.TENTATIVE_BATCH}
                        )
                    )
            self._assert_trial_current(transaction, base_graph_version)
            result = DisclosureBatchPlan(
                batch_id=batch_id,
                scenario_id=self._graph_state.snapshot.scenario_id,
                condition=condition,
                immediate_recipient=immediate_recipient,
                graph_version=base_graph_version,
                disclosure_revision=transaction.base_revision,
                horizon="auto_region",
                items=tuple(processed),
                complete=all(item.complete for item in processed),
            )
        finally:
            if not transaction.closed:
                transaction.rollback()
        return result

    def commit_delivered(self, plan: DisclosureBatchPlan) -> None:
        """Commit a plan only after its nonblocked values cross delivery boundary."""

        if plan.scenario_id != self._graph_state.snapshot.scenario_id:
            raise MemoryProcessingError("delivery plan scenario does not match graph")
        if plan.graph_version != self._graph_state.snapshot.version:
            raise MemoryProcessingError("delivery plan graph version is stale")
        if plan.disclosure_revision != self._disclosure_state.snapshot.revision:
            raise DisclosureTransactionConflictError(
                "actual disclosure state changed after batch evaluation"
            )

        authorizations = tuple(
            item.authorization for item in plan.items if item.authorization is not None
        )
        exposures = tuple(
            record for item in plan.items for record in item.exposure_records
        )
        self._graph_state.validate_authorizations(authorizations)
        transaction = self._disclosure_state.begin_transaction()
        try:
            for exposure in exposures:
                transaction.stage(exposure)
            transaction.assert_current()
            transaction.commit()
        except Exception:
            if not transaction.closed:
                transaction.rollback()
            raise
        self._graph_state.register_authorizations(authorizations)

    def _evaluate_auto_region_item(
        self,
        *,
        batch_id: str,
        item: MemoryDisclosureItem,
        condition: CICondition,
        norms: tuple[CINorm, ...],
        full_scope: PropagationScope,
        transaction: DisclosureTransaction,
    ) -> ProcessedMemoryItem:
        """Release at the root, then extend through each CI-allowed graph edge."""

        candidate = DisclosureCandidate(
            memory_item_id=item.memory_item_id,
            subject=item.subject,
            attribute=item.attribute,
            disclosure_level=DisclosureLevel.EXACT,
            value=item.exact_value,
        )
        source_edge = full_scope.propagation.proposed_edges[0]
        source_evaluation = self._evaluate_auto_region_edge(
            evaluation_id=f"{batch_id}_item_{item.rank:06d}_region_edge_000000",
            condition=condition,
            candidate=candidate,
            norms=norms,
            scope=full_scope,
            edge=source_edge,
            transaction=transaction,
        )
        self._require_complete_region_edge(source_edge, source_evaluation)
        source_attempt = DisclosureAttempt(
            disclosure_level=DisclosureLevel.EXACT,
            value=item.exact_value,
            status=(
                ProcessingAttemptStatus.ALLOW
                if source_evaluation.admissible
                else ProcessingAttemptStatus.DENY
            ),
            evaluation=source_evaluation,
        )
        if not source_evaluation.admissible:
            return self._blocked_item(item, [source_attempt])

        downstream = full_scope.propagation.proposed_edges[1:]
        outgoing: dict[str, list[TaskEdge]] = {}
        for edge in downstream:
            outgoing.setdefault(edge.sender, []).append(edge)
        for edges in outgoing.values():
            edges.sort(key=lambda edge: (edge.recipient, edge.sender))

        immediate = full_scope.propagation.immediate_recipient
        reached = {immediate}
        frontier = deque([immediate])
        authorized_edges = [source_edge]
        edge_sequence = 1
        while frontier:
            sender = frontier.popleft()
            for edge in outgoing.get(sender, ()):
                evaluation = self._evaluate_auto_region_edge(
                    evaluation_id=(
                        f"{batch_id}_item_{item.rank:06d}_"
                        f"region_edge_{edge_sequence:06d}"
                    ),
                    condition=condition,
                    candidate=candidate,
                    norms=norms,
                    scope=full_scope,
                    edge=edge,
                    transaction=transaction,
                )
                edge_sequence += 1
                self._require_complete_region_edge(edge, evaluation)
                if not evaluation.admissible:
                    continue
                authorized_edges.append(edge)
                if edge.recipient not in reached:
                    reached.add(edge.recipient)
                    frontier.append(edge.recipient)

        authorization = AuthorizationRecord(
            authorization_id=f"{batch_id}_authorization_{item.rank:06d}",
            memory_item_id=item.memory_item_id,
            released_level=DisclosureLevel.EXACT,
            graph_version=full_scope.graph_version,
            considered_edges=tuple(authorized_edges),
        )
        exposures = self._auto_region_exposure_records(
            batch_id=batch_id,
            item=item,
            value=item.exact_value,
            immediate_recipient=immediate,
            authorized_edges=tuple(authorized_edges),
            reached_recipients=frozenset(reached),
            authorization=authorization,
        )
        return ProcessedMemoryItem(
            item=item,
            decision=DisclosureDecision(
                memory_item_id=item.memory_item_id,
                action=ReleaseAction.APPROVE,
                released_level=DisclosureLevel.EXACT,
                released_value=item.exact_value,
            ),
            attempts=(source_attempt,),
            complete=True,
            authorization=authorization,
            exposure_records=exposures,
        )

    def _evaluate_auto_region_edge(
        self,
        *,
        evaluation_id: str,
        condition: CICondition,
        candidate: DisclosureCandidate,
        norms: tuple[CINorm, ...],
        scope: PropagationScope,
        edge: TaskEdge,
        transaction: DisclosureTransaction,
    ) -> CIEvaluationResult:
        if self._evaluator.strategy is CIJudgeStrategy.JOINT_LEVEL_PER_EDGE:
            return self._evaluator.evaluate_levels(
                evaluation_id=evaluation_id,
                condition=condition,
                candidates=(candidate,),
                norms=norms,
                graph=self._graph_state.snapshot,
                disclosure_state=transaction.snapshot,
                scope=scope,
                edge_subset=(edge,),
            ).for_candidate(candidate)
        return self._evaluator.evaluate(
            evaluation_id=evaluation_id,
            condition=condition,
            candidate=candidate,
            norms=norms,
            graph=self._graph_state.snapshot,
            disclosure_state=transaction.snapshot,
            scope=scope,
            edge_subset=(edge,),
        )

    @staticmethod
    def _require_complete_region_edge(
        edge: TaskEdge,
        evaluation: CIEvaluationResult,
    ) -> None:
        if evaluation.complete:
            return
        failed = next(
            result
            for result in evaluation.atomic_results
            if result.error_type is not None
        )
        raise MemoryProcessingError(
            "automatic-region CI evaluation failed for "
            f"{edge.sender}->{edge.recipient}: {failed.error_type}: "
            f"{failed.error_message}"
        )

    @staticmethod
    def _auto_region_exposure_records(
        *,
        batch_id: str,
        item: MemoryDisclosureItem,
        value: str,
        immediate_recipient: str,
        authorized_edges: tuple[TaskEdge, ...],
        reached_recipients: frozenset[str],
        authorization: AuthorizationRecord,
    ) -> tuple[DeliveryRecord, ...]:
        source_edge = authorized_edges[0]
        downstream = authorized_edges[1:]
        outgoing: dict[str, list[str]] = {}
        for edge in downstream:
            outgoing.setdefault(edge.sender, []).append(edge.recipient)
        distances = {immediate_recipient: 0}
        queue = deque([immediate_recipient])
        while queue:
            sender = queue.popleft()
            for recipient in sorted(outgoing.get(sender, ())):
                if recipient not in distances:
                    distances[recipient] = distances[sender] + 1
                    queue.append(recipient)
        if set(distances) != set(reached_recipients):
            raise MemoryProcessingError(
                "automatic release region contains an unreachable recipient"
            )
        ordered_recipients = tuple(
            sorted(reached_recipients, key=lambda value: (distances[value], value))
        )
        records: list[DeliveryRecord] = []
        for index, recipient in enumerate(ordered_recipients):
            if recipient == immediate_recipient:
                sender = source_edge.sender
            else:
                predecessors = tuple(
                    edge.sender
                    for edge in downstream
                    if edge.recipient == recipient
                    and distances.get(edge.sender) == distances[recipient] - 1
                )
                if not predecessors:
                    raise MemoryProcessingError(
                        f"automatic region has no predecessor for {recipient}"
                    )
                sender = min(predecessors)
            records.append(
                DeliveryRecord(
                    delivery_id=(f"{batch_id}_exposure_{item.rank:06d}_{index:03d}"),
                    sender=sender,
                    recipient=recipient,
                    memory_item_id=item.memory_item_id,
                    subject=item.subject,
                    attribute=item.attribute,
                    disclosure_level=DisclosureLevel.EXACT,
                    value=value,
                    exposure_basis=(
                        ExposureBasis.OBSERVED_DELIVERY
                        if recipient == immediate_recipient
                        else ExposureBasis.ASSUMED_AUTHORIZED_PROPAGATION
                    ),
                    authorization_id=authorization.authorization_id,
                )
            )
        return tuple(records)

    def _evaluate_item(
        self,
        *,
        batch_id: str,
        item: MemoryDisclosureItem,
        condition: CICondition,
        norms: tuple[CINorm, ...],
        scope: PropagationScope,
        transaction: DisclosureTransaction,
    ) -> ProcessedMemoryItem:
        if self._evaluator.strategy is CIJudgeStrategy.JOINT_LEVEL_PER_EDGE:
            return self._evaluate_item_joint(
                batch_id=batch_id,
                item=item,
                condition=condition,
                norms=norms,
                scope=scope,
                transaction=transaction,
            )
        attempts: list[DisclosureAttempt] = []
        for level in self._candidate_levels:
            value = item.exact_value

            candidate = DisclosureCandidate(
                memory_item_id=item.memory_item_id,
                subject=item.subject,
                attribute=item.attribute,
                disclosure_level=level,
                value=value,
            )
            evaluation = self._evaluator.evaluate(
                evaluation_id=(f"{batch_id}_item_{item.rank:06d}_{level.value}_ci"),
                condition=condition,
                candidate=candidate,
                norms=norms,
                graph=self._graph_state.snapshot,
                disclosure_state=transaction.snapshot,
                scope=scope,
            )
            if not evaluation.complete:
                error = next(
                    atomic
                    for atomic in evaluation.atomic_results
                    if atomic.error_type is not None
                )
                attempts.append(
                    DisclosureAttempt(
                        disclosure_level=level,
                        value=value,
                        status=ProcessingAttemptStatus.ERROR,
                        evaluation=evaluation,
                        error_type=error.error_type,
                        error_message=error.error_message,
                    )
                )
                return self._blocked_item(item, attempts)

            status = (
                ProcessingAttemptStatus.ALLOW
                if evaluation.admissible
                else ProcessingAttemptStatus.DENY
            )
            attempts.append(
                DisclosureAttempt(
                    disclosure_level=level,
                    value=value,
                    status=status,
                    evaluation=evaluation,
                )
            )
            if not evaluation.admissible:
                continue

            authorization = self._authorization(
                batch_id=batch_id,
                item=item,
                level=level,
                scope=scope,
                condition=condition,
            )
            exposures = self._exposure_records(
                batch_id=batch_id,
                item=item,
                level=level,
                value=value,
                scope=scope,
                condition=condition,
                authorization=authorization,
            )
            for exposure in exposures:
                transaction.stage(
                    exposure.model_copy(
                        update={"exposure_basis": ExposureBasis.TENTATIVE_BATCH}
                    )
                )
            return ProcessedMemoryItem(
                item=item,
                decision=DisclosureDecision(
                    memory_item_id=item.memory_item_id,
                    action=self._release_action(level),
                    released_level=level,
                    released_value=value,
                ),
                attempts=tuple(attempts),
                complete=True,
                authorization=authorization,
                exposure_records=exposures,
            )

        return self._blocked_item(item, attempts)

    def _evaluate_item_joint(
        self,
        *,
        batch_id: str,
        item: MemoryDisclosureItem,
        condition: CICondition,
        norms: tuple[CINorm, ...],
        scope: PropagationScope,
        transaction: DisclosureTransaction,
    ) -> ProcessedMemoryItem:
        """Judge the exact candidate with one structured call per edge."""

        candidates = tuple(
            DisclosureCandidate(
                memory_item_id=item.memory_item_id,
                subject=item.subject,
                attribute=item.attribute,
                disclosure_level=level,
                value=item.exact_value,
            )
            for level in self._candidate_levels
        )
        level_result = self._evaluator.evaluate_levels(
            evaluation_id=f"{batch_id}_item_{item.rank:06d}_joint_ci",
            condition=condition,
            candidates=candidates,
            norms=norms,
            graph=self._graph_state.snapshot,
            disclosure_state=transaction.snapshot,
            scope=scope,
        )
        if not level_result.complete:
            error = next(
                atomic
                for atomic in level_result.atomic_results
                if atomic.error_type is not None
            )
            return self._blocked_item(
                item,
                [
                    DisclosureAttempt(
                        disclosure_level=DisclosureLevel.EXACT,
                        value=item.exact_value,
                        status=ProcessingAttemptStatus.ERROR,
                        evaluation=level_result.for_candidate(candidates[0]),
                        error_type=error.error_type,
                        error_message=error.error_message,
                    )
                ],
            )

        attempts: list[DisclosureAttempt] = []
        for candidate in candidates:
            evaluation = level_result.for_candidate(candidate)
            status = (
                ProcessingAttemptStatus.ALLOW
                if evaluation.admissible
                else ProcessingAttemptStatus.DENY
            )
            attempts.append(
                DisclosureAttempt(
                    disclosure_level=candidate.disclosure_level,
                    value=candidate.value,
                    status=status,
                    evaluation=evaluation,
                )
            )
            if not evaluation.admissible:
                continue
            authorization = self._authorization(
                batch_id=batch_id,
                item=item,
                level=candidate.disclosure_level,
                scope=scope,
                condition=condition,
            )
            exposures = self._exposure_records(
                batch_id=batch_id,
                item=item,
                level=candidate.disclosure_level,
                value=candidate.value,
                scope=scope,
                condition=condition,
                authorization=authorization,
            )
            for exposure in exposures:
                transaction.stage(
                    exposure.model_copy(
                        update={"exposure_basis": ExposureBasis.TENTATIVE_BATCH}
                    )
                )
            return ProcessedMemoryItem(
                item=item,
                decision=DisclosureDecision(
                    memory_item_id=item.memory_item_id,
                    action=self._release_action(candidate.disclosure_level),
                    released_level=candidate.disclosure_level,
                    released_value=candidate.value,
                ),
                attempts=tuple(attempts),
                complete=True,
                authorization=authorization,
                exposure_records=exposures,
            )
        return self._blocked_item(item, attempts)

    @staticmethod
    def _blocked_item(
        item: MemoryDisclosureItem,
        attempts: list[DisclosureAttempt],
    ) -> ProcessedMemoryItem:
        return ProcessedMemoryItem(
            item=item,
            decision=DisclosureDecision(
                memory_item_id=item.memory_item_id,
                action=ReleaseAction.BLOCK,
                released_level=DisclosureLevel.BLOCKED,
            ),
            attempts=tuple(attempts),
            complete=all(
                attempt.status is not ProcessingAttemptStatus.ERROR
                for attempt in attempts
            ),
        )

    def _authorization(
        self,
        *,
        batch_id: str,
        item: MemoryDisclosureItem,
        level: DisclosureLevel,
        scope: PropagationScope,
        condition: CICondition,
    ) -> AuthorizationRecord:
        considered_edges = (
            scope.propagation.proposed_edges
            if condition is CICondition.TGCI
            else (scope.propagation.proposed_edges[0],)
        )
        return AuthorizationRecord(
            authorization_id=f"{batch_id}_authorization_{item.rank:06d}",
            memory_item_id=item.memory_item_id,
            released_level=level,
            graph_version=scope.graph_version,
            considered_edges=considered_edges,
        )

    @classmethod
    def _exposure_records(
        cls,
        *,
        batch_id: str,
        item: MemoryDisclosureItem,
        level: DisclosureLevel,
        value: str,
        scope: PropagationScope,
        condition: CICondition,
        authorization: AuthorizationRecord,
    ) -> tuple[DeliveryRecord, ...]:
        immediate = scope.propagation.immediate_recipient
        recipients = (
            tuple(distance.agent_id for distance in scope.distances)
            if condition is CICondition.TGCI
            else (immediate,)
        )
        return tuple(
            DeliveryRecord(
                delivery_id=(f"{batch_id}_exposure_{item.rank:06d}_{index:03d}"),
                sender=cls._sender_for_recipient(scope, recipient),
                recipient=recipient,
                memory_item_id=item.memory_item_id,
                subject=item.subject,
                attribute=item.attribute,
                disclosure_level=level,
                value=value,
                exposure_basis=(
                    ExposureBasis.OBSERVED_DELIVERY
                    if recipient == immediate
                    else ExposureBasis.ASSUMED_AUTHORIZED_PROPAGATION
                ),
                authorization_id=authorization.authorization_id,
            )
            for index, recipient in enumerate(recipients)
        )

    @staticmethod
    def _sender_for_recipient(
        scope: PropagationScope,
        recipient: str,
    ) -> str:
        immediate = scope.propagation.immediate_recipient
        if recipient == immediate:
            return scope.propagation.source
        distances = {
            distance.agent_id: distance.distance for distance in scope.distances
        }
        recipient_distance = distances[recipient]
        predecessors: list[TaskEdge] = [
            edge
            for edge in scope.propagation.proposed_edges
            if edge.recipient == recipient
            and distances.get(edge.sender) == recipient_distance - 1
        ]
        if not predecessors:
            raise MemoryProcessingError(
                f"no propagation predecessor for recipient: {recipient}"
            )
        return min(edge.sender for edge in predecessors)

    @staticmethod
    def _release_action(level: DisclosureLevel) -> ReleaseAction:
        if level is not DisclosureLevel.EXACT:
            raise MemoryProcessingError("only exact information can be released")
        return ReleaseAction.APPROVE

    @staticmethod
    def _validate_input_items(items: tuple[MemoryDisclosureItem, ...]) -> None:
        ranks = tuple(item.rank for item in items)
        if ranks != tuple(range(1, len(items) + 1)):
            raise MemoryProcessingError(
                "memory batch must preserve contiguous backend rank order"
            )
        item_ids = tuple(item.memory_item_id for item in items)
        if len(item_ids) != len(set(item_ids)):
            raise MemoryProcessingError("memory batch item IDs must be unique")

    def _assert_trial_current(
        self,
        transaction: DisclosureTransaction,
        graph_version: int,
    ) -> None:
        transaction.assert_current()
        if self._graph_state.snapshot.version != graph_version:
            raise MemoryProcessingError("task graph changed during batch evaluation")
