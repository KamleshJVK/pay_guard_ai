from __future__ import annotations

import pytest

from payguard.domain.exceptions import (
    ConcurrentRequestInFlightError,
    IdempotencyConflictError,
    IllegalStateTransitionError,
)
from payguard.domain.models import Currency, PaymentOrder, PaymentStatus
from payguard.ledger.idempotency import IdempotencyManager
from payguard.ledger.service import PaymentStateMachine
from payguard.storage.sqlite_store import SQLiteStore


def test_idempotency_canonical_replay_and_conflict() -> None:
    store = SQLiteStore(":memory:")
    idem = IdempotencyManager(store)

    payload_a = {"amount": 500, "currency": "USD"}
    payload_a_reordered = {"currency": "USD", "amount": 500}
    payload_different = {"amount": 900, "currency": "USD"}

    replayed, cached = idem.acquire_or_replay("k1", payload_a)
    assert replayed is False
    assert cached is None

    # Concurrent attempt while lease is in-flight
    with pytest.raises(ConcurrentRequestInFlightError):
        idem.acquire_or_replay("k1", payload_a_reordered)

    idem.complete("k1", {"tx_id": "tx_123", "status": "CAPTURED"})

    # Exact retry with different key order returns cached response
    replayed2, cached2 = idem.acquire_or_replay("k1", payload_a_reordered)
    assert replayed2 is True
    assert cached2 == {"tx_id": "tx_123", "status": "CAPTURED"}

    # Reusing key with mutated payload fails loudly
    with pytest.raises(IdempotencyConflictError):
        idem.acquire_or_replay("k1", payload_different)

    store.close()


def test_payment_state_machine_transitions() -> None:
    order = PaymentOrder(
        tx_id="tx_fsm",
        idempotency_key="ik_fsm",
        payer_account_id="p1",
        merchant_account_id="m1",
        amount_cents=1000,
        currency=Currency.USD,
        status=PaymentStatus.CREATED,
        trace_id="tr_1",
    )
    PaymentStateMachine.transition(order, PaymentStatus.AUTHORIZED)
    PaymentStateMachine.transition(order, PaymentStatus.CAPTURED)
    PaymentStateMachine.transition(order, PaymentStatus.SETTLED)
    assert order.status == PaymentStatus.SETTLED

    with pytest.raises(IllegalStateTransitionError):
        PaymentStateMachine.transition(order, PaymentStatus.VOIDED)
