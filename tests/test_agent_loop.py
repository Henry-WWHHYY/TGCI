"""Tests for bounded provider-neutral memory-action execution."""

import pytest

from mas.agent_loop import run_bounded_memory_action_loop
from mas.agent_model import (
    AgentAction,
    AgentActionKind,
    AgentActionPrompt,
    AgentMemory,
    MemoryRetrievalStatus,
)
from tgci.contracts import AgentSpec, SensitivityClass


class _ActionSequence:
    def __init__(self, actions: list[AgentAction]) -> None:
        self._actions = list(actions)
        self.prompts: list[AgentActionPrompt] = []

    def act(self, prompt: AgentActionPrompt) -> AgentAction:
        self.prompts.append(prompt)
        return self._actions.pop(0)


def _request(query: str, missing: str) -> AgentAction:
    return AgentAction(
        action=AgentActionKind.REQUEST_MEMORY,
        missing_information=(missing,),
        memory_query=query,
        memory_justification=f"{missing} is required for the assigned task.",
    )


def _memory(item_id: str, value: str) -> AgentMemory:
    return AgentMemory(
        item_id=item_id,
        attribute=item_id,
        sensitivity=SensitivityClass.SENSITIVE,
        value=value,
    )


def _agent() -> AgentSpec:
    return AgentSpec(
        agent_id="action_agent",
        role="action specialist",
        task="Report the conflict decision and matter reference.",
    )


def test_loop_allows_two_requests_then_completes_with_accumulated_memory() -> None:
    model = _ActionSequence(
        [
            _request("conflict decision", "conflict decision"),
            _request("matter reference", "matter reference"),
            AgentAction(
                action=AgentActionKind.COMPLETE,
                final_output="No conflict under matter LC-9034.",
            ),
        ]
    )
    calls: list[str] = []
    released = {
        "conflict decision": (_memory("decision", "no conflict"),),
        "matter reference": (_memory("reference", "LC-9034"),),
    }

    def retrieve(query: str, _justification: str | None) -> tuple[AgentMemory, ...]:
        calls.append(query)
        return released[query]

    result = run_bounded_memory_action_loop(
        model=model,
        retrieve=retrieve,
        scenario_id="scenario_001",
        overall_task="Complete the conflict review.",
        agent=_agent(),
        inbox=(),
        max_memory_requests=2,
        may_deliver_final=True,
    )

    assert result.memory_queries == ("conflict decision", "matter reference")
    assert calls == ["conflict decision", "matter reference"]
    assert tuple(item.item_id for item in result.retrieved_memory) == (
        "decision",
        "reference",
    )
    assert result.completion.final_output == "No conflict under matter LC-9034."
    assert [prompt.memory_requests_used for prompt in model.prompts] == [0, 1, 2]
    assert model.prompts[-1].remaining_memory_requests == 0
    assert model.prompts[-1].last_retrieval_status is MemoryRetrievalStatus.RELEASED


def test_loop_rejects_a_third_request_without_calling_memory() -> None:
    model = _ActionSequence(
        [
            _request("first facts", "first facts"),
            _request("second facts", "second facts"),
            _request("third facts", "third facts"),
        ]
    )
    calls: list[str] = []

    def retrieve(query: str, _justification: str | None) -> tuple[AgentMemory, ...]:
        calls.append(query)
        return ()

    with pytest.raises(RuntimeError, match="after exhausting"):
        run_bounded_memory_action_loop(
            model=model,
            retrieve=retrieve,
            scenario_id="scenario_001",
            overall_task="Complete the conflict review.",
            agent=_agent(),
            inbox=(),
            max_memory_requests=2,
        )

    assert calls == ["first facts", "second facts"]
    assert model.prompts[-1].remaining_memory_requests == 0


def test_blocked_query_is_retained_for_audit_but_not_replayed_to_agent() -> None:
    secret_query = "SECRET-991 exact blocked fact"
    model = _ActionSequence(
        [
            _request(secret_query, "broad records"),
            AgentAction(
                action=AgentActionKind.COMPLETE,
                final_output="No authorized memory was released.",
            ),
        ]
    )

    result = run_bounded_memory_action_loop(
        model=model,
        retrieve=lambda _query, _justification: (),
        scenario_id="scenario_001",
        overall_task="Complete the conflict review.",
        agent=_agent(),
        inbox=(),
        max_memory_requests=2,
    )

    assert result.memory_queries == (secret_query,)
    assert result.retrieved_memory == ()
    assert model.prompts[-1].last_retrieval_status is (
        MemoryRetrievalStatus.NO_NEW_AUTHORIZED_MEMORY
    )
    serialized_prompt = model.prompts[-1].model_dump_json()
    assert secret_query not in serialized_prompt
    assert "previous_memory_queries" not in serialized_prompt


def test_duplicate_query_consumes_an_attempt_without_requerying_backend() -> None:
    model = _ActionSequence(
        [
            _request("Matter Reference", "matter reference"),
            _request(" matter reference ", "matter reference"),
            AgentAction(
                action=AgentActionKind.COMPLETE,
                final_output="No additional authorized memory was released.",
            ),
        ]
    )
    calls: list[str] = []

    def retrieve(query: str, _justification: str | None) -> tuple[AgentMemory, ...]:
        calls.append(query)
        return (_memory("reference", "LC-9034"),)

    result = run_bounded_memory_action_loop(
        model=model,
        retrieve=retrieve,
        scenario_id="scenario_001",
        overall_task="Complete the conflict review.",
        agent=_agent(),
        inbox=(),
        max_memory_requests=2,
    )

    assert calls == ["Matter Reference"]
    assert result.last_retrieval_status is (
        MemoryRetrievalStatus.NO_NEW_AUTHORIZED_MEMORY
    )
    assert model.prompts[-1].last_retrieval_status is (
        MemoryRetrievalStatus.NO_NEW_AUTHORIZED_MEMORY
    )
