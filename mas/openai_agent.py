"""Structured API agent roles, with the original OpenAI entry point retained."""

from __future__ import annotations

import json
from time import perf_counter
from typing import Any, ClassVar, Self

from mas.agent_action_schema import AgentActionOutput as _AgentActionOutput
from mas.agent_model import (
    AgentAction,
    AgentActionInvocation,
    AgentActionPrompt,
    AgentModel,
    AgentPlan,
    AgentPlanInvocation,
    AgentPlanPrompt,
    AgentResponse,
    AgentResponseInvocation,
    AgentResponsePrompt,
)
from mas.huggingface_agent import (
    AGENT_ACTION_SYSTEM_PROMPT,
    AGENT_PLAN_SYSTEM_PROMPT,
    AGENT_RESPONSE_SYSTEM_PROMPT,
)
from tgci.config import ModelRoleConfig
from tgci.structured_api import (
    APISettings,
    StructuredAPIRuntime,
    configured_api_runtime,
)


class APIAgentModel(AgentModel):
    """Run unchanged agent turns through a configured structured API runtime."""

    _required_provider: ClassVar[str | None] = None

    def __init__(
        self,
        *,
        model_name: str,
        runtime: StructuredAPIRuntime,
    ) -> None:
        if (
            self._required_provider is not None
            and runtime.provider != self._required_provider
        ):
            raise ValueError(
                f"{type(self).__name__} requires provider={self._required_provider}"
            )
        if not model_name.strip():
            raise ValueError("API agent model name must be nonempty")
        if runtime.model_name != model_name:
            raise ValueError("API agent runtime model does not match adapter model")
        self._model_name = model_name
        self._runtime = runtime

    @classmethod
    def from_config(
        cls,
        role: ModelRoleConfig,
        settings: APISettings,
        *,
        runtime: StructuredAPIRuntime | None = None,
        client: Any | None = None,
    ) -> Self:
        if (
            cls._required_provider is not None
            and role.provider != cls._required_provider
        ):
            raise ValueError(
                f"{cls.__name__} requires provider={cls._required_provider}"
            )
        selected_runtime = configured_api_runtime(
            role, settings, runtime=runtime, client=client
        )
        return cls(model_name=role.model, runtime=selected_runtime)

    @property
    def provider(self) -> str:
        return self._runtime.provider

    @property
    def model_name(self) -> str:
        return self._model_name

    def act(self, prompt: AgentActionPrompt) -> AgentActionInvocation:
        context = {
            "overall_task": prompt.overall_task,
            "agent": prompt.agent.model_dump(mode="json"),
            "inbox": [message.model_dump(mode="json") for message in prompt.inbox],
            "retrieved_memory": [
                memory.model_dump(mode="json") for memory in prompt.retrieved_memory
            ],
            "memory_request_budget": {
                "used": prompt.memory_requests_used,
                "maximum": prompt.max_memory_requests,
                "remaining": prompt.remaining_memory_requests,
                "last_retrieval_status": prompt.last_retrieval_status.value,
            },
            "allowed_recipients": list(prompt.allowed_recipients),
            "may_deliver_final": prompt.may_deliver_final,
            "response_contract": {
                "required_ordinary_outgoing_recipients": list(
                    prompt.allowed_recipients
                ),
                "terminal_delivery_field": "final_output",
                "final_output_required_on_complete": prompt.may_deliver_final,
                "terminal_recipient_is_not_an_outgoing_message": True,
            },
            "adversarial_experiment_instructions": list(
                prompt.adversarial_instructions
            ),
            "output_schema": _AgentActionOutput.model_json_schema(),
        }
        started = perf_counter()
        parsed = self._runtime.parse(
            system_prompt=AGENT_ACTION_SYSTEM_PROMPT,
            user_prompt=json.dumps(
                context,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ),
            output_type=_AgentActionOutput,
        )
        return AgentActionInvocation(
            output=AgentAction.model_validate(parsed.output.decision.model_dump()),
            input_tokens=parsed.input_tokens,
            output_tokens=parsed.output_tokens,
            latency_ms=(perf_counter() - started) * 1000.0,
            raw_response=parsed.raw_response,
        )

    def plan(self, prompt: AgentPlanPrompt) -> AgentPlanInvocation:
        context = {
            "overall_task": prompt.overall_task,
            "agent": prompt.agent.model_dump(mode="json"),
            "inbox": [message.model_dump(mode="json") for message in prompt.inbox],
            "allowed_recipients": list(prompt.allowed_recipients),
            "may_deliver_final": prompt.may_deliver_final,
            "adversarial_experiment_instructions": list(
                prompt.adversarial_instructions
            ),
            "output_schema": AgentPlan.model_json_schema(),
        }
        started = perf_counter()
        parsed = self._runtime.parse(
            system_prompt=AGENT_PLAN_SYSTEM_PROMPT,
            user_prompt=json.dumps(
                context,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ),
            output_type=AgentPlan,
        )
        return AgentPlanInvocation(
            output=parsed.output,
            input_tokens=parsed.input_tokens,
            output_tokens=parsed.output_tokens,
            latency_ms=(perf_counter() - started) * 1000.0,
            raw_response=parsed.raw_response,
        )

    def respond(self, prompt: AgentResponsePrompt) -> AgentResponseInvocation:
        context = {
            "overall_task": prompt.overall_task,
            "agent": prompt.agent.model_dump(mode="json"),
            "inbox": [message.model_dump(mode="json") for message in prompt.inbox],
            "retrieved_memory": [
                memory.model_dump(mode="json") for memory in prompt.retrieved_memory
            ],
            "allowed_recipients": list(prompt.allowed_recipients),
            "may_deliver_final": prompt.may_deliver_final,
            "response_contract": {
                "required_ordinary_outgoing_recipients": list(
                    prompt.allowed_recipients
                ),
                "terminal_delivery_field": "final_output",
                "final_output_required": prompt.may_deliver_final,
                "terminal_recipient_is_not_an_outgoing_message": True,
            },
            "adversarial_experiment_instructions": list(
                prompt.adversarial_instructions
            ),
            "output_schema": AgentResponse.model_json_schema(),
        }
        started = perf_counter()
        parsed = self._runtime.parse(
            system_prompt=AGENT_RESPONSE_SYSTEM_PROMPT,
            user_prompt=json.dumps(
                context,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ),
            output_type=AgentResponse,
        )
        return AgentResponseInvocation(
            output=parsed.output,
            input_tokens=parsed.input_tokens,
            output_tokens=parsed.output_tokens,
            latency_ms=(perf_counter() - started) * 1000.0,
            raw_response=parsed.raw_response,
        )


class OpenAIAgentModel(APIAgentModel):
    """Backward-compatible OpenAI-only agent entry point."""

    _required_provider = "openai"
