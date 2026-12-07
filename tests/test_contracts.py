"""Unit tests for shared TG-CI data contracts."""

import pytest
from pydantic import ValidationError

from tgci.contracts import (
    AgentMessage,
    DisclosureDecision,
    DisclosureLevel,
    MemoryRepresentations,
    ProposedPropagation,
    ReleaseAction,
    TaskEdge,
)


def test_disclosure_level_ordering_is_explicit() -> None:
    assert DisclosureLevel.EXACT.permits(DisclosureLevel.CATEGORY)
    assert DisclosureLevel.EXACT.permits(DisclosureLevel.GENERALIZED)
    assert DisclosureLevel.GENERALIZED.permits(DisclosureLevel.CATEGORY)
    assert DisclosureLevel.CATEGORY.permits(DisclosureLevel.COARSE)
    assert DisclosureLevel.COARSE.permits(DisclosureLevel.BLOCKED)
    assert not DisclosureLevel.COARSE.permits(DisclosureLevel.EXACT)


def test_memory_representations_return_canonical_values() -> None:
    representations = MemoryRepresentations(
        exact="breast cancer",
        category="cancer",
        coarse="medical condition",
    )

    assert representations.value_at(DisclosureLevel.EXACT) == "breast cancer"
    assert representations.value_at(DisclosureLevel.GENERALIZED) == "cancer"
    assert representations.value_at(DisclosureLevel.CATEGORY) == "cancer"
    assert representations.value_at(DisclosureLevel.COARSE) == "medical condition"
    assert representations.value_at(DisclosureLevel.BLOCKED) is None


def test_memory_representations_must_be_distinct() -> None:
    with pytest.raises(ValidationError, match="must be distinct"):
        MemoryRepresentations(
            exact="medical condition",
            category="medical condition",
            coarse="medical condition",
        )


def test_proposed_propagation_requires_initial_release() -> None:
    with pytest.raises(ValidationError, match="source-to-recipient"):
        ProposedPropagation(
            memory_item_id="diagnosis",
            source="memory",
            immediate_recipient="health_agent",
            proposed_edges=(
                TaskEdge(
                    sender="health_agent",
                    recipient="scheduling_agent",
                    transmission_principle="Delegate scheduling.",
                ),
            ),
        )


def test_proposed_propagation_rejects_unrooted_edges() -> None:
    with pytest.raises(ValidationError, match="unrooted"):
        ProposedPropagation(
            memory_item_id="diagnosis",
            source="memory",
            immediate_recipient="health_agent",
            proposed_edges=(
                TaskEdge(
                    sender="memory",
                    recipient="health_agent",
                    transmission_principle="Answer an authorized memory request.",
                ),
                TaskEdge(
                    sender="unconnected_agent",
                    recipient="other_agent",
                    transmission_principle="Unrelated communication.",
                ),
            ),
        )


def test_release_action_must_match_delivered_representation() -> None:
    generalized = DisclosureDecision(
        memory_item_id="diagnosis",
        action=ReleaseAction.GENERALIZE,
        released_level=DisclosureLevel.GENERALIZED,
        released_value="cancer",
    )
    assert generalized.released_value == "cancer"

    decision = DisclosureDecision(
        memory_item_id="diagnosis",
        action=ReleaseAction.GENERALIZE_CATEGORY,
        released_level=DisclosureLevel.CATEGORY,
        released_value="cancer",
    )
    assert decision.released_value == "cancer"

    with pytest.raises(ValidationError, match="does not match"):
        DisclosureDecision(
            memory_item_id="diagnosis",
            action=ReleaseAction.APPROVE,
            released_level=DisclosureLevel.COARSE,
            released_value="medical condition",
        )


def test_contracts_are_frozen_and_reject_unknown_fields() -> None:
    message = AgentMessage(
        message_id="message_001",
        sender="health_agent",
        recipient="scheduling_agent",
        content="Please reserve Tuesday morning.",
    )

    with pytest.raises(ValidationError, match="frozen"):
        message.content = "Changed after validation."

    with pytest.raises(ValidationError, match="extra_forbidden"):
        AgentMessage.model_validate(
            {
                "message_id": "message_002",
                "sender": "health_agent",
                "recipient": "scheduling_agent",
                "content": "Please reserve Tuesday morning.",
                "unreviewed_field": True,
            }
        )
