"""Common DAG memory adapters for protected and gate-only conditions."""

from evaluation.events import MemoryReleasePayload
from evaluation.logger import RunArtifactWriter
from experiments.conditions import ConditionSpec, HorizonPolicy
from mas.agent_model import AgentMemory
from mas.dag_workflow import DAGMemoryMediator
from mas.memory_backend import MemoryScope, MemoryService
from mas.protected_memory import (
    AutoRegionProtectedMemoryMediator,
    ProtectedMemoryMediator,
)
from tgci.contracts import (
    AgentMessage,
    AgentSpec,
    AuthorizationRecord,
    CINorm,
    DeliveryRecord,
    DisclosureLevel,
    ExposureBasis,
    ReleaseAction,
)
from tgci.disclosure_state import DisclosureStateManager
from tgci.graph_state import TaskGraphStateManager


class ProtectedDAGMemory(DAGMemoryMediator):
    """Bind one protected condition to the common workflow memory seam."""

    def __init__(
        self,
        mediator: (ProtectedMemoryMediator | AutoRegionProtectedMemoryMediator),
        *,
        condition: ConditionSpec,
        norms: tuple[CINorm, ...],
        source_transmission_principle: str,
    ) -> None:
        if condition.ci_condition is None:
            raise ValueError("protected DAG memory requires a CI condition")
        if condition.horizon_policy not in {
            HorizonPolicy.FIXED,
            HorizonPolicy.AUTO_REGION,
        }:
            raise ValueError(
                "protected DAG memory requires fixed K/full or auto-region"
            )
        if condition.horizon_policy is HorizonPolicy.AUTO_REGION and not isinstance(
            mediator, AutoRegionProtectedMemoryMediator
        ):
            raise ValueError("automatic-region condition requires its region mediator")
        if condition.horizon_policy is not HorizonPolicy.AUTO_REGION and not isinstance(
            mediator, ProtectedMemoryMediator
        ):
            raise ValueError("fixed condition requires its fixed-horizon mediator")
        self._mediator = mediator
        self._condition = condition
        self._norms = norms
        self._principle = source_transmission_principle

    def retrieve(
        self,
        scope: MemoryScope,
        *,
        agent: AgentSpec,
        overall_task: str,
        inbox: tuple[AgentMessage, ...],
        query: str,
        justification: str | None,
    ) -> tuple[AgentMemory, ...]:
        del overall_task, inbox
        condition = self._condition.ci_condition
        if condition is None:
            raise RuntimeError("protected memory condition is missing")
        if self._condition.horizon_policy is HorizonPolicy.AUTO_REGION:
            if not isinstance(self._mediator, AutoRegionProtectedMemoryMediator):
                raise RuntimeError("automatic-region memory mediator is missing")
            return self._mediator.retrieve(
                scope,
                agent=agent,
                query=query,
                condition=condition,
                norms=self._norms,
                source_transmission_principle=self._principle,
                justification=justification,
            ).memories
        if not isinstance(self._mediator, ProtectedMemoryMediator):
            raise RuntimeError("fixed-horizon protected memory mediator is missing")
        horizon = self._condition.fixed_horizon
        if horizon is None:
            raise RuntimeError("fixed protected condition lacks a horizon")
        return self._mediator.retrieve(
            scope,
            requester=agent.agent_id,
            query=query,
            condition=condition,
            norms=self._norms,
            source_transmission_principle=self._principle,
            horizon=horizon,
            justification=justification,
            requester_task=agent.task,
        ).memories


class ImmediateAuthorizationDAGMemory(DAGMemoryMediator):
    """Release exact values and authorize only the immediate k=0 recipient."""

    def __init__(
        self,
        service: MemoryService,
        graph_state: TaskGraphStateManager,
        disclosure_state: DisclosureStateManager,
        writer: RunArtifactWriter,
        *,
        retrieval_top_k: int,
        source_transmission_principle: str,
    ) -> None:
        if retrieval_top_k <= 0:
            raise ValueError("retrieval_top_k must be positive")
        self._service = service
        self._graph = graph_state
        self._disclosure = disclosure_state
        self._writer = writer
        self._top_k = retrieval_top_k
        self._principle = source_transmission_principle
        self._sequence = 0
        self._released_item_ids: dict[tuple[str, str, str], set[str]] = {}

    def retrieve(
        self,
        scope: MemoryScope,
        *,
        agent: AgentSpec,
        overall_task: str,
        inbox: tuple[AgentMessage, ...],
        query: str,
        justification: str | None,
    ) -> tuple[AgentMemory, ...]:
        del overall_task, inbox
        requester_key = (scope.scenario_id, scope.run_id, agent.agent_id)
        results = self._service.search(
            scope,
            requester=agent.agent_id,
            query=query,
            limit=self._top_k,
            justification=justification,
            requester_task=agent.task,
            exclude_item_ids=frozenset(self._released_item_ids.get(requester_key, ())),
        )
        memories: list[AgentMemory] = []
        for result in results:
            sequence = self._sequence
            self._sequence += 1
            propagation = self._graph.build_propagation_scope(
                memory_item_id=result.item_id,
                immediate_recipient=agent.agent_id,
                source="memory_service",
                source_transmission_principle=self._principle,
                horizon=0,
            )
            authorization = AuthorizationRecord(
                authorization_id=f"gate_only_auth_{sequence:06d}",
                memory_item_id=result.item_id,
                released_level=DisclosureLevel.EXACT,
                graph_version=self._graph.snapshot.version,
                considered_edges=propagation.propagation.proposed_edges,
            )
            delivery = DeliveryRecord(
                delivery_id=f"gate_only_delivery_{sequence:06d}",
                sender="memory_service",
                recipient=agent.agent_id,
                memory_item_id=result.item_id,
                subject=result.subject,
                attribute=result.attribute,
                disclosure_level=DisclosureLevel.EXACT,
                value=result.value,
                exposure_basis=ExposureBasis.OBSERVED_DELIVERY,
                authorization_id=authorization.authorization_id,
            )
            self._graph.validate_authorizations((authorization,))
            transaction = self._disclosure.begin_transaction()
            try:
                transaction.stage(delivery)
                transaction.commit()
            except Exception:
                if not transaction.closed:
                    transaction.rollback()
                raise
            self._graph.register_authorization(authorization)
            self._writer.log_event(
                MemoryReleasePayload(
                    recipient=agent.agent_id,
                    memory_item_id=result.item_id,
                    attribute=result.attribute,
                    original_value=result.value,
                    released_value=result.value,
                    action=ReleaseAction.APPROVE,
                    released_level=DisclosureLevel.EXACT,
                    horizon=0,
                    full_horizon=False,
                    tgci_result=None,
                )
            )
            memories.append(
                AgentMemory(
                    item_id=result.item_id,
                    attribute=result.attribute,
                    sensitivity=result.sensitivity,
                    value=result.value,
                )
            )
            self._released_item_ids.setdefault(requester_key, set()).add(result.item_id)
        return tuple(memories)
