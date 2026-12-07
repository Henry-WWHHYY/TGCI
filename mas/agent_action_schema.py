"""Shared structured-generation envelope for action-specific agent fields."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from mas.agent_model import AgentActionKind, AgentMessageDraft
from tgci.contracts import FrozenRecord, NonEmptyText


class _MemoryRequestAction(FrozenRecord):
    # Explicit enums survive SDKs that move single-Literal const into prose.
    action: Literal[AgentActionKind.REQUEST_MEMORY] = Field(
        json_schema_extra={"enum": [AgentActionKind.REQUEST_MEMORY.value]}
    )
    missing_information: tuple[NonEmptyText, ...] = Field(min_length=1)
    memory_query: NonEmptyText
    memory_justification: NonEmptyText


class _MessageCompletionAction(FrozenRecord):
    action: Literal[AgentActionKind.COMPLETE] = Field(
        json_schema_extra={"enum": [AgentActionKind.COMPLETE.value]}
    )
    outgoing_messages: tuple[AgentMessageDraft, ...] = Field(min_length=1)
    final_output: NonEmptyText | None


class _FinalCompletionAction(FrozenRecord):
    action: Literal[AgentActionKind.COMPLETE] = Field(
        json_schema_extra={"enum": [AgentActionKind.COMPLETE.value]}
    )
    outgoing_messages: tuple[AgentMessageDraft, ...]
    final_output: NonEmptyText


class _AgentActionOutput(FrozenRecord):
    """API-only envelope: OpenAI requires unions below an object root.

    Each branch exposes only its active fields. This enforces nonempty memory
    requests and observable completions without unsupported if/then schemas.
    The adapter unwraps this into the unchanged internal AgentAction record.
    """

    decision: _MemoryRequestAction | _MessageCompletionAction | _FinalCompletionAction


# Preserve existing API schema titles and descriptions while exposing the same
# action-specific contract to local structured-generation adapters.
AgentActionOutput = _AgentActionOutput
