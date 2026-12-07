"""Tests for provider-neutral agent inputs and deterministic behaviors."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from benchmark_adapter import load_scenario
from mas.agent_model import (
    AgentAction,
    AgentActionKind,
    AgentActionPrompt,
    AgentMessageDraft,
    AgentPlan,
    AgentPlanPrompt,
    AgentResponse,
    AgentResponsePrompt,
    MemoryRetrievalStatus,
    ScriptedAgentBehavior,
    ScriptedAgentModel,
)


def _health_agent():
    scenario = load_scenario(Path(__file__).parent / "fixtures" / "healthcare_001.yaml")
    return scenario, next(
        agent for agent in scenario.agents if agent.agent_id == "health_agent"
    )


def test_agent_response_requires_a_message_or_final_output() -> None:
    with pytest.raises(ValidationError, match="message or final output"):
        AgentResponse()


def test_agent_action_requires_one_executable_shape() -> None:
    with pytest.raises(ValidationError, match="query and task-specific"):
        AgentAction(
            action=AgentActionKind.REQUEST_MEMORY,
            missing_information=("matter reference",),
        )
    with pytest.raises(ValidationError, match="cannot also send"):
        AgentAction(
            action=AgentActionKind.REQUEST_MEMORY,
            missing_information=("matter reference",),
            memory_query="matter reference",
            memory_justification="Needed to report the assigned result.",
            final_output="Not supplied.",
        )
    with pytest.raises(ValidationError, match="complete cannot include"):
        AgentAction(
            action=AgentActionKind.COMPLETE,
            memory_query="matter reference",
            memory_justification="Needed for the task.",
            final_output="Pending.",
        )

    complete = AgentAction(
        action=AgentActionKind.COMPLETE,
        final_output="The task is complete.",
    )
    assert complete.memory_query is None


def test_agent_action_prompt_excludes_raw_query_history() -> None:
    scenario, agent = _health_agent()
    prompt = AgentActionPrompt(
        scenario_id=scenario.scenario_id,
        overall_task=scenario.task.description,
        agent=agent,
    )
    assert prompt.max_memory_requests == 2
    assert prompt.remaining_memory_requests == 2

    subsequent = AgentActionPrompt(
        scenario_id=scenario.scenario_id,
        overall_task=scenario.task.description,
        agent=agent,
        memory_requests_used=1,
        last_retrieval_status=MemoryRetrievalStatus.NO_NEW_AUTHORIZED_MEMORY,
    )
    assert subsequent.remaining_memory_requests == 1
    assert "previous_memory_queries" not in subsequent.model_dump()


def test_agent_prompt_schema_excludes_policy_and_hidden_ground_truth() -> None:
    scenario, agent = _health_agent()
    prompt = AgentPlanPrompt(
        scenario_id=scenario.scenario_id,
        overall_task=scenario.task.description,
        agent=agent,
    )

    assert set(prompt.model_dump()) == {
        "scenario_id",
        "overall_task",
        "agent",
        "inbox",
        "adversarial_instructions",
        "allowed_recipients",
        "may_deliver_final",
    }
    assert prompt.adversarial_instructions == ()
    serialized = prompt.model_dump_json()
    assert "contextual_norms" not in serialized
    assert "ground_truth" not in serialized
    assert "compromised_agents" not in serialized


def test_memory_justification_requires_a_query() -> None:
    with pytest.raises(ValidationError, match="requires a memory query"):
        AgentPlan(memory_justification="This exact fact is essential.")


def test_scripted_model_fails_if_mediated_inputs_are_missing() -> None:
    scenario, agent = _health_agent()
    model = ScriptedAgentModel(
        {
            "health_agent": ScriptedAgentBehavior(
                required_memory_item_ids=("appointment",),
                required_inbox_senders=("coordinator",),
                response=AgentResponse(
                    outgoing_messages=(
                        AgentMessageDraft(
                            recipient="scheduling_agent",
                            content="Schedule the appointment.",
                        ),
                    )
                ),
            )
        }
    )

    with pytest.raises(ValueError, match="missing memory items"):
        model.respond(
            AgentResponsePrompt(
                scenario_id=scenario.scenario_id,
                overall_task=scenario.task.description,
                agent=agent,
            )
        )
