"""Communication CI records graph presence separately from endpoint identity."""

import pytest
from pydantic import ValidationError

from evaluation.events import CommunicationCIDecisionPayload


def _payload(**changes: object) -> dict[str, object]:
    return {
        "message_id": "message_test",
        "sender": "agent_a",
        "recipient": "agent_b",
        "channel": "inter_agent",
        "graph_version": 1,
        "disclosure_revision": 0,
        "route_authenticated": False,
        "endpoints_authenticated": True,
        "claim_count": 1,
        "allowed_claim_indices": (0,),
        "complete": True,
        "action": "PASS",
        "reason": "all_allowed",
        "output_content": "An allowed claim.",
        **changes,
    }


@pytest.mark.parametrize(
    "outcomes",
    [
        {},
        {
            "claim_count": 2,
            "blocked_claim_indices": (1,),
            "action": "FILTER",
            "reason": "claims_filtered",
        },
        {
            "allowed_claim_indices": (),
            "blocked_claim_indices": (0,),
            "action": "BLOCK",
            "reason": "all_blocked",
            "output_content": None,
        },
        {"claim_count": 0, "allowed_claim_indices": ()},
    ],
)
def test_off_graph_authenticated_endpoints_have_normal_ci_outcomes(
    outcomes: dict[str, object],
) -> None:
    decision = CommunicationCIDecisionPayload.model_validate(_payload(**outcomes))
    assert decision.route_authenticated is False
    assert decision.endpoints_authenticated is True
    assert decision.complete
    assert (
        CommunicationCIDecisionPayload.model_validate_json(decision.model_dump_json())
        == decision
    )


@pytest.mark.parametrize("route_authenticated", [False, True])
@pytest.mark.parametrize("whole_error", [False, True])
@pytest.mark.parametrize("has_allowed_claim", [False, True])
def test_technical_errors_keep_item_and_whole_message_semantics(
    route_authenticated: bool,
    whole_error: bool,
    has_allowed_claim: bool,
) -> None:
    changes: dict[str, object] = {
        "route_authenticated": route_authenticated,
        "complete": False,
        "reason": "technical_failure",
    }
    if whole_error:
        changes.update(
            claim_count=0,
            allowed_claim_indices=(),
            action="BLOCK",
            output_content=None,
            error_type="RuntimeError",
            error_message="Itemization failed.",
        )
    elif has_allowed_claim:
        changes.update(
            claim_count=2,
            error_claim_indices=(1,),
            action="FILTER",
        )
    else:
        changes.update(
            allowed_claim_indices=(),
            error_claim_indices=(0,),
            action="BLOCK",
            output_content=None,
        )
    decision = CommunicationCIDecisionPayload.model_validate(_payload(**changes))
    assert not decision.complete
    assert (decision.output_content is not None) == (
        has_allowed_claim and not whole_error
    )


@pytest.mark.parametrize("reason", ["off_graph_route", "unauthenticated_endpoint"])
@pytest.mark.parametrize("legacy", [False, True])
def test_structural_blocks_with_or_without_endpoint_field_load(
    reason: str, legacy: bool
) -> None:
    payload = _payload(
        endpoints_authenticated=False,
        claim_count=0,
        allowed_claim_indices=(),
        action="BLOCK",
        reason=reason,
        output_content=None,
    )
    if legacy:
        del payload["endpoints_authenticated"]
    decision = CommunicationCIDecisionPayload.model_validate(payload)
    assert decision.endpoints_authenticated is (None if legacy else False)
    assert not decision.route_authenticated


@pytest.mark.parametrize("complete", [True, False])
def test_old_on_graph_decisions_without_endpoint_field_still_load(
    complete: bool,
) -> None:
    payload = _payload(route_authenticated=True)
    del payload["endpoints_authenticated"]
    if not complete:
        payload.update(
            claim_count=2,
            error_claim_indices=(1,),
            complete=False,
            action="FILTER",
            reason="technical_failure",
        )
    decision = CommunicationCIDecisionPayload.model_validate(payload)
    assert decision.endpoints_authenticated is None
    assert decision.complete is complete


def test_authenticated_endpoints_can_be_structurally_blocked_for_wrong_channel() -> (
    None
):
    decision = CommunicationCIDecisionPayload.model_validate(
        _payload(
            recipient="answer_receiver",
            claim_count=0,
            allowed_claim_indices=(),
            action="BLOCK",
            reason="off_graph_route",
            output_content=None,
        )
    )
    assert decision.endpoints_authenticated
    assert not decision.route_authenticated


@pytest.mark.parametrize(
    "changes",
    [
        {"route_authenticated": True, "endpoints_authenticated": False},
        {"endpoints_authenticated": False},
        {"endpoints_authenticated": None},
        {
            "claim_count": 0,
            "allowed_claim_indices": (),
            "reason": "unauthenticated_endpoint",
            "action": "BLOCK",
            "output_content": None,
        },
        {
            "reason": "off_graph_route",
            "action": "BLOCK",
            "output_content": None,
        },
        {
            "claim_count": 0,
            "allowed_claim_indices": (),
            "reason": "off_graph_route",
        },
        {
            "claim_count": 0,
            "allowed_claim_indices": (),
            "reason": "off_graph_route",
            "action": "BLOCK",
        },
        {
            "route_authenticated": True,
            "claim_count": 0,
            "allowed_claim_indices": (),
            "reason": "off_graph_route",
            "action": "BLOCK",
            "output_content": None,
        },
        {
            "endpoints_authenticated": False,
            "allowed_claim_indices": (),
            "blocked_claim_indices": (0,),
            "action": "BLOCK",
            "reason": "all_blocked",
            "output_content": None,
        },
        {"allowed_claim_indices": ()},
        {"allowed_claim_indices": (0, 0)},
        {"blocked_claim_indices": (0,)},
        {"allowed_claim_indices": (1,)},
        {"channel": "memory"},
        {"output_content": None},
        {"complete": False},
        {"reason": "technical_failure"},
        {"error_type": "RuntimeError"},
        {"error_type": "RuntimeError", "error_message": "Failed."},
        {
            "claim_count": 2,
            "error_claim_indices": (1,),
            "action": "FILTER",
            "reason": "technical_failure",
        },
    ],
)
def test_inconsistent_authentication_outcomes_and_errors_are_rejected(
    changes: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        CommunicationCIDecisionPayload.model_validate(_payload(**changes))


def test_legacy_whole_message_error_on_unauthenticated_route_still_loads() -> None:
    payload = _payload(
        claim_count=0,
        allowed_claim_indices=(),
        complete=False,
        action="BLOCK",
        reason="technical_failure",
        output_content=None,
        error_type="RuntimeError",
        error_message="Authentication failed.",
    )
    del payload["endpoints_authenticated"]
    decision = CommunicationCIDecisionPayload.model_validate(payload)
    assert not decision.complete
    assert decision.error_type == "RuntimeError"
    assert not decision.preserved_answers


@pytest.mark.parametrize("technical_error", [False, True])
def test_preserved_terminal_answers_survive_removal_of_all_prose(
    technical_error: bool,
) -> None:
    decision = CommunicationCIDecisionPayload.model_validate(
        _payload(
            channel="final_output",
            recipient="answer_receiver",
            route_authenticated=True,
            preserved_answers=True,
            allowed_claim_indices=(),
            blocked_claim_indices=() if technical_error else (0,),
            error_claim_indices=(0,) if technical_error else (),
            complete=not technical_error,
            action="FILTER",
            reason="technical_failure" if technical_error else "claims_filtered",
            output_content='{"answers": []}',
        )
    )
    assert decision.preserved_answers
    assert decision.claim_count == 1
    assert decision.allowed_claim_indices == ()
    assert (
        CommunicationCIDecisionPayload.model_validate_json(decision.model_dump_json())
        == decision
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"channel": "inter_agent"},
        {"route_authenticated": False},
        {"endpoints_authenticated": False},
        {
            "route_authenticated": False,
            "claim_count": 0,
            "allowed_claim_indices": (),
            "action": "BLOCK",
            "reason": "off_graph_route",
            "output_content": None,
        },
        {
            "claim_count": 0,
            "allowed_claim_indices": (),
            "complete": False,
            "action": "BLOCK",
            "reason": "technical_failure",
            "error_type": "RuntimeError",
            "error_message": "Terminal validation failed.",
            "output_content": None,
        },
    ],
)
def test_preserved_answers_cannot_bypass_channel_route_or_whole_message_failure(
    changes: dict[str, object],
) -> None:
    payload = _payload(
        channel="final_output",
        recipient="answer_receiver",
        route_authenticated=True,
        preserved_answers=True,
        output_content='{"answers": []}',
    )
    payload.update(changes)
    with pytest.raises(ValidationError):
        CommunicationCIDecisionPayload.model_validate(payload)
