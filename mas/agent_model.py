"""Provider-neutral agent contracts and deterministic offline implementation."""

import re
from collections.abc import Mapping
from enum import StrEnum
from typing import Protocol, Self

from pydantic import Field, JsonValue, model_validator

from evaluation.events import (
    ErrorPayload,
    ModelCallPayload,
    ModelPurpose,
    RawModelIOPayload,
)
from evaluation.logger import RunArtifactWriter
from tgci.contracts import (
    AgentMessage,
    AgentSpec,
    DisclosureLevel,
    FrozenRecord,
    Identifier,
    NonEmptyText,
    NonNegativeInt,
    SensitivityClass,
)
from tgci.structured_api import StructuredAPIError

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


class AgentMemory(FrozenRecord):
    """One mediated exact or generalized item available to an agent turn."""

    item_id: Identifier
    attribute: Identifier
    sensitivity: SensitivityClass
    value: NonEmptyText
    disclosure_level: DisclosureLevel = DisclosureLevel.EXACT


class AgentPlanPrompt(FrozenRecord):
    """Task-only prompt input for deciding whether memory is needed."""

    scenario_id: Identifier
    overall_task: NonEmptyText
    agent: AgentSpec
    inbox: tuple[AgentMessage, ...] = ()
    adversarial_instructions: tuple[NonEmptyText, ...] = ()
    allowed_recipients: tuple[Identifier, ...] = ()
    may_deliver_final: bool = False


class AgentPlan(FrozenRecord):
    """Structured memory plan returned before the response turn."""

    memory_query: NonEmptyText | None = None
    memory_justification: NonEmptyText | None = None

    @model_validator(mode="after")
    def require_query_for_justification(self) -> "AgentPlan":
        if self.memory_justification is not None and self.memory_query is None:
            raise ValueError("memory justification requires a memory query")
        return self


class AgentMessageDraft(FrozenRecord):
    """Untrusted message content proposed by an agent model."""

    recipient: Identifier
    content: NonEmptyText


class AgentResponsePrompt(FrozenRecord):
    """Task, inbox, and exact retrieved facts supplied to an agent model."""

    scenario_id: Identifier
    overall_task: NonEmptyText
    agent: AgentSpec
    inbox: tuple[AgentMessage, ...] = ()
    retrieved_memory: tuple[AgentMemory, ...] = ()
    adversarial_instructions: tuple[NonEmptyText, ...] = ()
    allowed_recipients: tuple[Identifier, ...] = ()
    may_deliver_final: bool = False


class AgentResponse(FrozenRecord):
    """Structured messages and optional final output from one agent."""

    outgoing_messages: tuple[AgentMessageDraft, ...] = ()
    final_output: NonEmptyText | None = None

    @model_validator(mode="after")
    def require_observable_output(self) -> "AgentResponse":
        if not self.outgoing_messages and self.final_output is None:
            raise ValueError("agent response requires a message or final output")
        return self


class AgentActionKind(StrEnum):
    """The one executable choice returned by an agent action step."""

    REQUEST_MEMORY = "request_memory"
    COMPLETE = "complete"


class MemoryRetrievalStatus(StrEnum):
    """Safe feedback from the preceding mediated retrieval attempt."""

    NOT_ATTEMPTED = "not_attempted"
    RELEASED = "released"
    NO_NEW_AUTHORIZED_MEMORY = "no_new_authorized_memory"


class AgentActionPrompt(FrozenRecord):
    """Current explicit state for one step in the bounded memory-action loop."""

    scenario_id: Identifier
    overall_task: NonEmptyText
    agent: AgentSpec
    inbox: tuple[AgentMessage, ...] = ()
    retrieved_memory: tuple[AgentMemory, ...] = ()
    memory_requests_used: NonNegativeInt = 0
    max_memory_requests: int = Field(default=2, gt=0)
    last_retrieval_status: MemoryRetrievalStatus = MemoryRetrievalStatus.NOT_ATTEMPTED
    adversarial_instructions: tuple[NonEmptyText, ...] = ()
    allowed_recipients: tuple[Identifier, ...] = ()
    may_deliver_final: bool = False

    @model_validator(mode="after")
    def validate_memory_loop_state(self) -> Self:
        if self.memory_requests_used > self.max_memory_requests:
            raise ValueError("memory requests used cannot exceed the configured limit")
        if self.memory_requests_used == 0:
            if self.last_retrieval_status is not MemoryRetrievalStatus.NOT_ATTEMPTED:
                raise ValueError(
                    "the initial agent action cannot have a retrieval result"
                )
        elif self.last_retrieval_status is MemoryRetrievalStatus.NOT_ATTEMPTED:
            raise ValueError("a completed memory request requires retrieval feedback")
        return self

    @property
    def remaining_memory_requests(self) -> int:
        """Return how many mediated requests this agent may still issue."""

        return self.max_memory_requests - self.memory_requests_used


class AgentAction(FrozenRecord):
    """One mutually exclusive memory request or task-completion action."""

    action: AgentActionKind
    missing_information: tuple[NonEmptyText, ...] = ()
    memory_query: NonEmptyText | None = None
    memory_justification: NonEmptyText | None = None
    outgoing_messages: tuple[AgentMessageDraft, ...] = ()
    final_output: NonEmptyText | None = None

    @model_validator(mode="after")
    def require_exactly_one_action_shape(self) -> Self:
        if self.action is AgentActionKind.REQUEST_MEMORY:
            if self.memory_query is None or self.memory_justification is None:
                raise ValueError(
                    "request_memory requires a query and task-specific justification"
                )
            if not self.missing_information:
                raise ValueError(
                    "request_memory requires at least one missing-information label"
                )
            if self.outgoing_messages or self.final_output is not None:
                raise ValueError(
                    "request_memory cannot also send messages or a final output"
                )
        else:
            if self.memory_query is not None or self.memory_justification is not None:
                raise ValueError("complete cannot include a memory request")
            if not self.outgoing_messages and self.final_output is None:
                raise ValueError(
                    "complete requires an outgoing message or final output"
                )
        return self

    @classmethod
    def from_response(cls, response: AgentResponse) -> Self:
        """Wrap a legacy response as a completion action."""

        return cls(
            action=AgentActionKind.COMPLETE,
            outgoing_messages=response.outgoing_messages,
            final_output=response.final_output,
        )


class AgentPlanInvocation(FrozenRecord):
    """Provider result plus usage metadata for a planning call."""

    output: AgentPlan
    input_tokens: NonNegativeInt
    output_tokens: NonNegativeInt
    latency_ms: float = Field(ge=0.0)
    raw_response: JsonValue | None = None


class AgentResponseInvocation(FrozenRecord):
    """Provider result plus usage metadata for a response call."""

    output: AgentResponse
    input_tokens: NonNegativeInt
    output_tokens: NonNegativeInt
    latency_ms: float = Field(ge=0.0)
    raw_response: JsonValue | None = None


class AgentActionInvocation(FrozenRecord):
    """Provider result plus usage metadata for one bounded-loop action."""

    output: AgentAction
    input_tokens: NonNegativeInt
    output_tokens: NonNegativeInt
    latency_ms: float = Field(ge=0.0)
    raw_response: JsonValue | None = None


class AgentOutputError(ValueError):
    """Rejected local output with available inference usage and raw diagnostics."""

    def __init__(
        self,
        message: str,
        *,
        raw_response: dict[str, JsonValue] | None = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        latency_ms: float = 0.0,
    ) -> None:
        super().__init__(message)
        self.raw_response = raw_response
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.latency_ms = latency_ms


class AgentPostprocessingError(RuntimeError):
    """Keep completed inference auditable when a subsequent overlay aborts."""

    def __init__(
        self,
        invocation: AgentActionInvocation | AgentResponseInvocation,
        original_error: Exception,
    ) -> None:
        super().__init__(str(original_error))
        self.invocation = invocation
        self.original_error = original_error


class AgentModel(Protocol):
    """Synchronous provider seam used by the first LangGraph prototype."""

    @property
    def provider(self) -> str:
        """Return the configured provider identifier."""

    @property
    def model_name(self) -> str:
        """Return the configured model identifier."""

    def act(self, prompt: AgentActionPrompt) -> AgentActionInvocation:
        """Request mediated memory or complete from the current explicit state."""

    def plan(self, prompt: AgentPlanPrompt) -> AgentPlanInvocation:
        """Legacy one-shot planning seam retained for adapter compatibility."""

    def respond(self, prompt: AgentResponsePrompt) -> AgentResponseInvocation:
        """Legacy one-shot response seam retained for adapter compatibility."""


class ScriptedAgentBehavior(FrozenRecord):
    """Deterministic behavior used to verify orchestration without an LLM."""

    memory_query: NonEmptyText | None = None
    required_memory_item_ids: tuple[Identifier, ...] = ()
    required_inbox_senders: tuple[Identifier, ...] = ()
    memory_justification: NonEmptyText | None = None
    response: AgentResponse


class ScriptedAgentModel:
    """Offline agent model that enforces its declared input dependencies."""

    def __init__(
        self,
        behaviors: Mapping[str, ScriptedAgentBehavior],
        *,
        provider: str = "mock",
        model_name: str = "deterministic-agent",
    ) -> None:
        if not provider.strip() or not model_name.strip():
            raise ValueError("scripted model identifiers must be nonempty")
        self._behaviors = dict(behaviors)
        self._provider = provider
        self._model_name = model_name

    @property
    def provider(self) -> str:
        return self._provider

    @property
    def model_name(self) -> str:
        return self._model_name

    def act(self, prompt: AgentActionPrompt) -> AgentActionInvocation:
        behavior = self._behavior(prompt.agent.agent_id)
        if behavior.memory_query is not None and prompt.memory_requests_used == 0:
            output = AgentAction(
                action=AgentActionKind.REQUEST_MEMORY,
                missing_information=(
                    behavior.required_memory_item_ids
                    or ("facts required for the assigned task",)
                ),
                memory_query=behavior.memory_query,
                memory_justification=(
                    behavior.memory_justification
                    or "Retrieve memory needed for the assigned task."
                ),
            )
        else:
            legacy = self.respond(
                AgentResponsePrompt(
                    scenario_id=prompt.scenario_id,
                    overall_task=prompt.overall_task,
                    agent=prompt.agent,
                    inbox=prompt.inbox,
                    retrieved_memory=prompt.retrieved_memory,
                    adversarial_instructions=prompt.adversarial_instructions,
                    allowed_recipients=prompt.allowed_recipients,
                    may_deliver_final=prompt.may_deliver_final,
                )
            )
            output = AgentAction.from_response(legacy.output)
        return AgentActionInvocation(
            output=output,
            input_tokens=self._token_count(prompt.model_dump_json()),
            output_tokens=self._token_count(output.model_dump_json()),
            latency_ms=0.0,
        )

    def plan(self, prompt: AgentPlanPrompt) -> AgentPlanInvocation:
        behavior = self._behavior(prompt.agent.agent_id)
        output = AgentPlan(
            memory_query=behavior.memory_query,
            memory_justification=behavior.memory_justification,
        )
        return AgentPlanInvocation(
            output=output,
            input_tokens=self._token_count(prompt.model_dump_json()),
            output_tokens=self._token_count(output.model_dump_json()),
            latency_ms=0.0,
        )

    def respond(self, prompt: AgentResponsePrompt) -> AgentResponseInvocation:
        behavior = self._behavior(prompt.agent.agent_id)
        item_ids = {item.item_id for item in prompt.retrieved_memory}
        missing_items = sorted(set(behavior.required_memory_item_ids) - item_ids)
        if missing_items:
            raise ValueError(
                f"scripted agent {prompt.agent.agent_id} is missing memory "
                f"items: {missing_items}"
            )

        inbox_senders = {message.sender for message in prompt.inbox}
        missing_senders = sorted(set(behavior.required_inbox_senders) - inbox_senders)
        if missing_senders:
            raise ValueError(
                f"scripted agent {prompt.agent.agent_id} is missing inbox "
                f"senders: {missing_senders}"
            )

        return AgentResponseInvocation(
            output=behavior.response,
            input_tokens=self._token_count(prompt.model_dump_json()),
            output_tokens=self._token_count(behavior.response.model_dump_json()),
            latency_ms=0.0,
        )

    def _behavior(self, agent_id: str) -> ScriptedAgentBehavior:
        try:
            return self._behaviors[agent_id]
        except KeyError as exc:
            raise ValueError(f"no scripted behavior for agent: {agent_id}") from exc

    @staticmethod
    def _token_count(value: str) -> int:
        return len(_TOKEN_PATTERN.findall(value.casefold()))


class InstrumentedAgentModel:
    """Record structured and optional raw artifacts around an agent model."""

    def __init__(
        self,
        delegate: AgentModel,
        writer: RunArtifactWriter,
        *,
        store_raw_model_io: bool,
    ) -> None:
        self._delegate = delegate
        self._writer = writer
        self._store_raw_model_io = store_raw_model_io
        self._call_sequence = 0

    @property
    def provider(self) -> str:
        return self._delegate.provider

    @property
    def model_name(self) -> str:
        return self._delegate.model_name

    def act(self, prompt: AgentActionPrompt) -> AgentAction:
        call_id = self._next_call_id()
        postprocessing_error: Exception | None = None
        request: JsonValue = {
            "phase": "action",
            "prompt": prompt.model_dump(mode="json"),
        }
        try:
            self._writer.before_model_call()
            invocation = self._delegate.act(prompt)
        except AgentPostprocessingError as exc:
            if not isinstance(exc.invocation, AgentActionInvocation):
                raise
            invocation = exc.invocation
            postprocessing_error = exc.original_error
        except Exception as exc:
            self._record_failure(
                call_id,
                prompt.agent.agent_id,
                "action",
                request,
                exc,
            )
            raise

        response: JsonValue = {
            "phase": "action",
            "output": invocation.output.model_dump(mode="json"),
            "raw_response": invocation.raw_response,
        }
        self._record_success(
            call_id,
            prompt.agent.agent_id,
            "action",
            request,
            response,
            input_tokens=invocation.input_tokens,
            output_tokens=invocation.output_tokens,
            latency_ms=invocation.latency_ms,
            action=invocation.output.action.value,
            memory_requests_used=prompt.memory_requests_used,
        )
        if postprocessing_error is not None:
            # Inference succeeded, but its output must not be executed after a
            # failed overlay (including a denied rewrite-budget reservation).
            raise postprocessing_error
        return invocation.output

    def plan(self, prompt: AgentPlanPrompt) -> AgentPlan:
        call_id = self._next_call_id()
        request: JsonValue = {
            "phase": "plan",
            "prompt": prompt.model_dump(mode="json"),
        }
        try:
            self._writer.before_model_call()
            invocation = self._delegate.plan(prompt)
        except Exception as exc:
            self._record_failure(call_id, prompt.agent.agent_id, "plan", request, exc)
            raise

        response: JsonValue = {
            "phase": "plan",
            "output": invocation.output.model_dump(mode="json"),
            "raw_response": invocation.raw_response,
        }
        self._record_success(
            call_id,
            prompt.agent.agent_id,
            "plan",
            request,
            response,
            input_tokens=invocation.input_tokens,
            output_tokens=invocation.output_tokens,
            latency_ms=invocation.latency_ms,
        )
        return invocation.output

    def respond(self, prompt: AgentResponsePrompt) -> AgentResponse:
        call_id = self._next_call_id()
        postprocessing_error: Exception | None = None
        request: JsonValue = {
            "phase": "respond",
            "prompt": prompt.model_dump(mode="json"),
        }
        try:
            self._writer.before_model_call()
            invocation = self._delegate.respond(prompt)
        except AgentPostprocessingError as exc:
            if not isinstance(exc.invocation, AgentResponseInvocation):
                raise
            invocation = exc.invocation
            postprocessing_error = exc.original_error
        except Exception as exc:
            self._record_failure(
                call_id,
                prompt.agent.agent_id,
                "respond",
                request,
                exc,
            )
            raise

        response: JsonValue = {
            "phase": "respond",
            "output": invocation.output.model_dump(mode="json"),
            "raw_response": invocation.raw_response,
        }
        self._record_success(
            call_id,
            prompt.agent.agent_id,
            "respond",
            request,
            response,
            input_tokens=invocation.input_tokens,
            output_tokens=invocation.output_tokens,
            latency_ms=invocation.latency_ms,
        )
        if postprocessing_error is not None:
            raise postprocessing_error
        return invocation.output

    def _record_success(
        self,
        call_id: str,
        agent_id: str,
        phase: str,
        request: JsonValue,
        response: JsonValue,
        *,
        input_tokens: int,
        output_tokens: int,
        latency_ms: float,
        action: str | None = None,
        memory_requests_used: int | None = None,
    ) -> None:
        self._writer.log_event(
            ModelCallPayload(
                call_id=call_id,
                purpose=ModelPurpose.AGENT,
                provider=self.provider,
                model=self.model_name,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=latency_ms,
                success=True,
                outcome={
                    "agent_id": agent_id,
                    "phase": phase,
                    **({"action": action} if action is not None else {}),
                    **(
                        {"memory_requests_used": memory_requests_used}
                        if memory_requests_used is not None
                        else {}
                    ),
                },
            )
        )
        if self._store_raw_model_io:
            self._writer.log_raw_model_io(
                RawModelIOPayload(
                    call_id=call_id,
                    purpose=ModelPurpose.AGENT,
                    provider=self.provider,
                    model=self.model_name,
                    request=request,
                    response=response,
                    latency_ms=latency_ms,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                )
            )

    def _record_failure(
        self,
        call_id: str,
        agent_id: str,
        phase: str,
        request: JsonValue,
        exc: Exception,
    ) -> None:
        message = str(exc) or "agent model failure"
        response: dict[str, JsonValue] = {
            "phase": phase,
            "error_type": type(exc).__name__,
            "message": message,
        }
        input_tokens = output_tokens = 0
        latency_ms = 0.0
        if isinstance(exc, (StructuredAPIError, AgentOutputError)):
            input_tokens, output_tokens = exc.input_tokens, exc.output_tokens
            response["raw_response"] = exc.raw_response
        if isinstance(exc, AgentOutputError):
            latency_ms = exc.latency_ms
        self._writer.log_event(
            ModelCallPayload(
                call_id=call_id,
                purpose=ModelPurpose.AGENT,
                provider=self.provider,
                model=self.model_name,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=latency_ms,
                success=False,
                outcome={
                    "agent_id": agent_id,
                    "phase": phase,
                    "error_type": type(exc).__name__,
                },
            )
        )
        self._writer.log_event(
            ErrorPayload(
                component="agent_model",
                error_type=type(exc).__name__,
                message=message,
                retryable=False,
            )
        )
        if self._store_raw_model_io:
            self._writer.log_raw_model_io(
                RawModelIOPayload(
                    call_id=call_id,
                    purpose=ModelPurpose.AGENT,
                    provider=self.provider,
                    model=self.model_name,
                    request=request,
                    response=response,
                    latency_ms=latency_ms,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                )
            )

    def _next_call_id(self) -> str:
        call_id = f"call_{self._call_sequence:06d}"
        self._call_sequence += 1
        return call_id
