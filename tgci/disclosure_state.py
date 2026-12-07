"""Trusted recipient-specific actual and tentative disclosure state."""

from collections.abc import Iterable
from typing import Self

from pydantic import Field, model_validator

from tgci.contracts import (
    DeliveryRecord,
    FrozenRecord,
    Identifier,
    NonNegativeInt,
)


class DisclosureStateError(ValueError):
    """Raised when a disclosure-state operation violates trusted invariants."""


class DisclosureTransactionConflictError(DisclosureStateError):
    """Raised when actual state changed after a transaction began."""


class ClosedDisclosureTransactionError(DisclosureStateError):
    """Raised when a completed transaction is used again."""


class DisclosureStateSnapshot(FrozenRecord):
    """Immutable structured history for all known recipients."""

    revision: NonNegativeInt
    recipients: tuple[Identifier, ...] = Field(min_length=1)
    deliveries: tuple[DeliveryRecord, ...] = ()

    @model_validator(mode="after")
    def validate_history(self) -> Self:
        """Require canonical recipients and unique, recipient-scoped records."""

        if self.recipients != tuple(sorted(self.recipients)):
            raise ValueError("disclosure recipients must use canonical order")
        if len(self.recipients) != len(set(self.recipients)):
            raise ValueError("disclosure recipients must be unique")

        known_recipients = set(self.recipients)
        delivery_ids = tuple(delivery.delivery_id for delivery in self.deliveries)
        if len(delivery_ids) != len(set(delivery_ids)):
            raise ValueError("delivery IDs must be unique in disclosure state")
        if any(
            delivery.recipient not in known_recipients for delivery in self.deliveries
        ):
            raise ValueError("delivery recipient must be known to disclosure state")
        return self


class RecipientDisclosureState(FrozenRecord):
    """Lossless judge-facing projection for exactly one recipient."""

    revision: NonNegativeInt
    recipient: Identifier
    deliveries: tuple[DeliveryRecord, ...] = ()

    @model_validator(mode="after")
    def require_recipient_isolation(self) -> Self:
        """Reject records belonging to any other recipient."""

        if any(delivery.recipient != self.recipient for delivery in self.deliveries):
            raise ValueError(
                "recipient disclosure projection contains another recipient"
            )
        return self


class DisclosureStateManager:
    """Own actual disclosure state updated only from delivery records.

    The trusted mediator calls record_actual_delivery after a real release.
    Hypothetical batch evaluation uses begin_transaction instead.
    """

    def __init__(self, recipients: Iterable[str]) -> None:
        self._snapshot = DisclosureStateSnapshot(
            revision=0,
            recipients=tuple(sorted(recipients)),
        )

    @property
    def snapshot(self) -> DisclosureStateSnapshot:
        """Return the current immutable actual state."""

        return self._snapshot

    def for_recipient(self, recipient: str) -> RecipientDisclosureState:
        """Return only the structured history actually delivered to recipient."""

        return self._project_recipient(self._snapshot, recipient)

    def record_actual_delivery(
        self,
        delivery: DeliveryRecord,
    ) -> DisclosureStateSnapshot:
        """Record one delivery after the trusted mediator actually releases it."""

        self._snapshot = DisclosureStateSnapshot(
            revision=self._snapshot.revision + 1,
            recipients=self._snapshot.recipients,
            deliveries=(*self._snapshot.deliveries, delivery),
        )
        return self._snapshot

    def begin_transaction(self) -> "DisclosureTransaction":
        """Create a disposable copy-on-write view at the current revision."""

        return DisclosureTransaction(self, self._snapshot)

    def _commit_transaction(
        self,
        *,
        base_revision: int,
        staged_deliveries: tuple[DeliveryRecord, ...],
    ) -> DisclosureStateSnapshot:
        if self._snapshot.revision != base_revision:
            raise DisclosureTransactionConflictError(
                "actual disclosure state changed after transaction began"
            )
        if not staged_deliveries:
            return self._snapshot
        self._snapshot = DisclosureStateSnapshot(
            revision=self._snapshot.revision + 1,
            recipients=self._snapshot.recipients,
            deliveries=(*self._snapshot.deliveries, *staged_deliveries),
        )
        return self._snapshot

    @staticmethod
    def _project_recipient(
        snapshot: DisclosureStateSnapshot,
        recipient: str,
    ) -> RecipientDisclosureState:
        if recipient not in snapshot.recipients:
            raise DisclosureStateError(
                f"unknown disclosure-state recipient: {recipient}"
            )
        return RecipientDisclosureState(
            revision=snapshot.revision,
            recipient=recipient,
            deliveries=tuple(
                delivery
                for delivery in snapshot.deliveries
                if delivery.recipient == recipient
            ),
        )


class DisclosureTransaction:
    """Isolated tentative disclosure history for one evaluation trial."""

    def __init__(
        self,
        manager: DisclosureStateManager,
        base_snapshot: DisclosureStateSnapshot,
    ) -> None:
        self._manager = manager
        self._base_snapshot = base_snapshot
        self._staged_deliveries: tuple[DeliveryRecord, ...] = ()
        self._closed = False

    @property
    def base_revision(self) -> int:
        """Return the actual-state revision captured at transaction start."""

        return self._base_snapshot.revision

    @property
    def closed(self) -> bool:
        """Return whether the transaction was committed or rolled back."""

        return self._closed

    @property
    def snapshot(self) -> DisclosureStateSnapshot:
        """Return the isolated base-plus-tentative structured view."""

        self._ensure_open()
        return DisclosureStateSnapshot(
            revision=self._base_snapshot.revision,
            recipients=self._base_snapshot.recipients,
            deliveries=(
                *self._base_snapshot.deliveries,
                *self._staged_deliveries,
            ),
        )

    def for_recipient(self, recipient: str) -> RecipientDisclosureState:
        """Return one recipient's base-plus-tentative history."""

        return DisclosureStateManager._project_recipient(
            self.snapshot,
            recipient,
        )

    def stage(self, delivery: DeliveryRecord) -> DisclosureStateSnapshot:
        """Add a hypothetical delivered representation to this view only."""

        self._ensure_open()
        candidate = DisclosureStateSnapshot(
            revision=self._base_snapshot.revision,
            recipients=self._base_snapshot.recipients,
            deliveries=(
                *self._base_snapshot.deliveries,
                *self._staged_deliveries,
                delivery,
            ),
        )
        self._staged_deliveries = (
            *self._staged_deliveries,
            delivery,
        )
        return candidate

    def assert_current(self) -> None:
        """Fail if actual exposure state changed after this trial began."""

        self._ensure_open()
        if self._manager.snapshot.revision != self._base_snapshot.revision:
            raise DisclosureTransactionConflictError(
                "actual disclosure state changed after transaction began"
            )

    def commit(self) -> DisclosureStateSnapshot:
        """Atomically commit staged records after their actual release.

        Calling commit is reserved for the trusted mediator after delivery.
        Evaluation-only trials must call rollback or simply discard the
        transaction.
        """

        self._ensure_open()
        try:
            return self._manager._commit_transaction(
                base_revision=self._base_snapshot.revision,
                staged_deliveries=self._staged_deliveries,
            )
        finally:
            self._closed = True

    def rollback(self) -> None:
        """Discard all tentative records without changing actual state."""

        self._ensure_open()
        self._staged_deliveries = ()
        self._closed = True

    def _ensure_open(self) -> None:
        if self._closed:
            raise ClosedDisclosureTransactionError(
                "disclosure transaction is already closed"
            )
