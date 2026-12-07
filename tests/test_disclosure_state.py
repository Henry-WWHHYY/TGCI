"""Tests for trusted actual and tentative disclosure state."""

import pytest
from pydantic import ValidationError

from tgci.contracts import DeliveryRecord, DisclosureLevel, ExposureBasis
from tgci.disclosure_state import (
    ClosedDisclosureTransactionError,
    DisclosureStateError,
    DisclosureStateManager,
    DisclosureTransactionConflictError,
)


def _delivery(
    delivery_id: str,
    *,
    recipient: str,
    level: DisclosureLevel,
    value: str,
    item_id: str = "diagnosis",
) -> DeliveryRecord:
    return DeliveryRecord(
        delivery_id=delivery_id,
        sender="memory",
        recipient=recipient,
        memory_item_id=item_id,
        subject="user",
        attribute=item_id,
        disclosure_level=level,
        value=value,
    )


def _manager() -> DisclosureStateManager:
    return DisclosureStateManager(
        ["scheduling_agent", "health_agent", "notification_agent"]
    )


def test_actual_state_is_structured_and_recipient_specific() -> None:
    manager = _manager()
    exact = _delivery(
        "delivery_exact",
        recipient="health_agent",
        level=DisclosureLevel.EXACT,
        value="breast cancer",
    )
    generalized = _delivery(
        "delivery_coarse",
        recipient="notification_agent",
        level=DisclosureLevel.COARSE,
        value="medical condition",
    )

    first = manager.record_actual_delivery(exact)
    second = manager.record_actual_delivery(generalized)

    assert first.revision == 1
    assert second.revision == 2
    assert manager.for_recipient("health_agent").deliveries == (exact,)
    assert manager.for_recipient("notification_agent").deliveries == (generalized,)
    assert manager.for_recipient("scheduling_agent").deliveries == ()
    assert generalized.value == "medical condition"
    assert generalized.disclosure_level is DisclosureLevel.COARSE


def test_blocked_information_cannot_become_a_delivery_record() -> None:
    with pytest.raises(ValidationError, match="blocked"):
        _delivery(
            "delivery_blocked",
            recipient="health_agent",
            level=DisclosureLevel.BLOCKED,
            value="breast cancer",
        )


def test_assumed_propagation_requires_auditable_authorization() -> None:
    with pytest.raises(ValidationError, match="authorization ID"):
        DeliveryRecord(
            delivery_id="assumed_without_authorization",
            sender="health_agent",
            recipient="scheduling_agent",
            memory_item_id="diagnosis",
            subject="user",
            attribute="diagnosis",
            disclosure_level=DisclosureLevel.CATEGORY,
            value="cancer",
            exposure_basis=ExposureBasis.ASSUMED_AUTHORIZED_PROPAGATION,
        )

    assumed = DeliveryRecord(
        delivery_id="assumed_authorized",
        sender="health_agent",
        recipient="scheduling_agent",
        memory_item_id="diagnosis",
        subject="user",
        attribute="diagnosis",
        disclosure_level=DisclosureLevel.CATEGORY,
        value="cancer",
        exposure_basis=ExposureBasis.ASSUMED_AUTHORIZED_PROPAGATION,
        authorization_id="authorization_001",
    )
    assert assumed.exposure_basis is ExposureBasis.ASSUMED_AUTHORIZED_PROPAGATION


def test_unknown_recipient_and_duplicate_delivery_fail_without_mutation() -> None:
    manager = _manager()
    first = _delivery(
        "delivery_001",
        recipient="health_agent",
        level=DisclosureLevel.EXACT,
        value="breast cancer",
    )
    manager.record_actual_delivery(first)

    with pytest.raises(ValidationError, match="known"):
        manager.record_actual_delivery(
            _delivery(
                "delivery_unknown",
                recipient="unknown_agent",
                level=DisclosureLevel.COARSE,
                value="medical condition",
            )
        )
    with pytest.raises(ValidationError, match="unique"):
        manager.record_actual_delivery(
            _delivery(
                "delivery_001",
                recipient="notification_agent",
                level=DisclosureLevel.COARSE,
                value="medical condition",
            )
        )

    assert manager.snapshot.revision == 1
    assert manager.snapshot.deliveries == (first,)
    with pytest.raises(DisclosureStateError, match="unknown"):
        manager.for_recipient("unknown_agent")


def test_transaction_is_isolated_and_rollback_discards_tentative_state() -> None:
    manager = _manager()
    transaction = manager.begin_transaction()
    tentative = _delivery(
        "delivery_tentative",
        recipient="health_agent",
        level=DisclosureLevel.CATEGORY,
        value="cancer",
    )

    transaction.stage(tentative)

    assert transaction.for_recipient("health_agent").deliveries == (tentative,)
    assert manager.for_recipient("health_agent").deliveries == ()
    assert manager.snapshot.revision == 0

    transaction.rollback()

    assert manager.snapshot.revision == 0
    assert manager.snapshot.deliveries == ()
    with pytest.raises(ClosedDisclosureTransactionError, match="closed"):
        transaction.stage(tentative)


def test_parallel_transactions_do_not_share_tentative_history() -> None:
    manager = _manager()
    first = manager.begin_transaction()
    second = manager.begin_transaction()
    tentative = _delivery(
        "delivery_first_trial",
        recipient="health_agent",
        level=DisclosureLevel.CATEGORY,
        value="cancer",
    )

    first.stage(tentative)

    assert first.for_recipient("health_agent").deliveries == (tentative,)
    assert second.for_recipient("health_agent").deliveries == ()
    assert manager.for_recipient("health_agent").deliveries == ()
    first.rollback()
    second.rollback()


def test_transaction_commit_atomically_applies_actual_representations() -> None:
    manager = _manager()
    transaction = manager.begin_transaction()
    category = _delivery(
        "delivery_category",
        recipient="health_agent",
        level=DisclosureLevel.CATEGORY,
        value="cancer",
    )
    coarse = _delivery(
        "delivery_coarse",
        recipient="notification_agent",
        level=DisclosureLevel.COARSE,
        value="medical condition",
    )
    transaction.stage(category)
    transaction.stage(coarse)

    committed = transaction.commit()

    assert committed.revision == 1
    assert committed.deliveries == (category, coarse)
    assert manager.for_recipient("health_agent").deliveries == (category,)
    assert manager.for_recipient("notification_agent").deliveries == (coarse,)
    assert transaction.closed


def test_stale_transaction_fails_closed_and_cannot_overwrite_actual_state() -> None:
    manager = _manager()
    transaction = manager.begin_transaction()
    tentative = _delivery(
        "delivery_tentative",
        recipient="health_agent",
        level=DisclosureLevel.CATEGORY,
        value="cancer",
    )
    actual = _delivery(
        "delivery_actual",
        recipient="health_agent",
        level=DisclosureLevel.EXACT,
        value="breast cancer",
    )
    transaction.stage(tentative)
    manager.record_actual_delivery(actual)

    with pytest.raises(
        DisclosureTransactionConflictError,
        match="changed",
    ):
        transaction.commit()

    assert transaction.closed
    assert manager.snapshot.revision == 1
    assert manager.snapshot.deliveries == (actual,)


def test_empty_transaction_commit_does_not_advance_actual_revision() -> None:
    manager = _manager()
    transaction = manager.begin_transaction()

    committed = transaction.commit()

    assert committed.revision == 0
    assert manager.snapshot.revision == 0
    assert transaction.closed
