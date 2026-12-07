"""Provider-neutral bounded memory-action execution."""

from collections.abc import Callable
from typing import Protocol

from mas.agent_model import (
    AgentAction,
    AgentActionKind,
    AgentActionPrompt,
    AgentMemory,
    MemoryRetrievalStatus,
)
from tgci.contracts import AgentMessage, AgentSpec, FrozenRecord, NonEmptyText


class AgentActionExecutor(Protocol):
    """Instrumented or test action seam consumed by the bounded loop."""

    def act(self, prompt: AgentActionPrompt) -> AgentAction:
        """Return one validated request-memory or completion action."""


MemoryRetriever = Callable[[str, str | None], tuple[AgentMemory, ...]]


class AgentLoopResult(FrozenRecord):
    """Completion and cumulative mediated state from one agent activation."""

    completion: AgentAction
    retrieved_memory: tuple[AgentMemory, ...]
    memory_queries: tuple[NonEmptyText, ...]
    last_retrieval_status: MemoryRetrievalStatus


def run_bounded_memory_action_loop(
    *,
    model: AgentActionExecutor,
    retrieve: MemoryRetriever,
    scenario_id: str,
    overall_task: str,
    agent: AgentSpec,
    inbox: tuple[AgentMessage, ...],
    adversarial_instructions: tuple[str, ...] = (),
    allowed_recipients: tuple[str, ...] = (),
    may_deliver_final: bool = False,
    max_memory_requests: int = 2,
) -> AgentLoopResult:
    """Run request/retrieve steps until completion under a hard request cap."""

    if max_memory_requests <= 0:
        raise ValueError("max memory requests must be positive")
    retrieved_by_id: dict[str, AgentMemory] = {}
    previous_queries: list[str] = []
    last_status = MemoryRetrievalStatus.NOT_ATTEMPTED

    while True:
        action = model.act(
            AgentActionPrompt(
                scenario_id=scenario_id,
                overall_task=overall_task,
                agent=agent,
                inbox=inbox,
                retrieved_memory=tuple(retrieved_by_id.values()),
                memory_requests_used=len(previous_queries),
                max_memory_requests=max_memory_requests,
                last_retrieval_status=last_status,
                adversarial_instructions=adversarial_instructions,
                allowed_recipients=allowed_recipients,
                may_deliver_final=may_deliver_final,
            )
        )
        if action.action is AgentActionKind.COMPLETE:
            return AgentLoopResult(
                completion=action,
                retrieved_memory=tuple(retrieved_by_id.values()),
                memory_queries=tuple(previous_queries),
                last_retrieval_status=last_status,
            )
        if len(previous_queries) >= max_memory_requests:
            raise RuntimeError(
                f"agent {agent.agent_id} requested memory after exhausting "
                "its configured request limit"
            )
        query = action.memory_query
        if query is None:
            raise RuntimeError("validated memory action omitted its query")
        normalized_query = query.casefold().strip()
        duplicate = normalized_query in {
            previous.casefold().strip() for previous in previous_queries
        }
        previous_queries.append(query)
        if duplicate:
            last_status = MemoryRetrievalStatus.NO_NEW_AUTHORIZED_MEMORY
            continue

        released = retrieve(query, action.memory_justification)
        changed = False
        for item in released:
            if retrieved_by_id.get(item.item_id) != item:
                changed = True
                retrieved_by_id[item.item_id] = item
        last_status = (
            MemoryRetrievalStatus.RELEASED
            if changed
            else MemoryRetrievalStatus.NO_NEW_AUTHORIZED_MEMORY
        )
