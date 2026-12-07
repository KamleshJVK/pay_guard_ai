from __future__ import annotations

from payguard.api.dependencies import build_container
from payguard.config import Settings
from payguard.domain.models import Currency, PaymentStatus, PSPWebhookEvent
from payguard.routing.psp_simulator import SimulatedPSP


def test_outbox_duplicate_webhook_and_reconciliation_breaks() -> None:
    mismatch_psp = SimulatedPSP(
        name="MismatchPSP",
        fee_bps=100,
        base_auth_rate=1.0,
        base_latency_ms=20.0,
        failure_mode="mismatch",
    )
    container = build_container(
        Settings(payguard_db_path=":memory:", payguard_llm_mode="mock"),
        providers=[mismatch_psp],
    )
    orch = container.orchestrator
    orch.create_account("p_rec", Currency.USD, initial_cents=100_000)
    orch.create_account("m_rec", Currency.USD, initial_cents=0)

    res, _ = orch.checkout(
        idempotency_key="ik_rec_1",
        payer_account_id="p_rec",
        merchant_account_id="m_rec",
        amount_cents=10_000,
        currency=Currency.USD,
        card_fingerprint="c1",
        device_id="d1",
    )
    tx_id = str(res["tx_id"])

    # Outbox event created atomically during capture
    dispatched = orch.reconciler.dispatch_outbox()
    assert len(dispatched) == 1
    assert dispatched[0]["event_type"] == "PAYMENT_CAPTURED"
    assert orch.reconciler.dispatch_outbox() == []

    # Before webhook arrives -> MISSING_SETTLEMENT_WEBHOOK break
    rec1 = orch.reconciler.reconcile()
    assert len(rec1["breaks"]) == 1
    assert rec1["breaks"][0]["break_type"] == "MISSING_SETTLEMENT_WEBHOOK"

    # Webhook reports mismatched settled amount -> AMOUNT_MISMATCH break
    wh_first = orch.ingest_webhook(
        PSPWebhookEvent(
            webhook_id="wh_dup_1",
            tx_id=tx_id,
            provider="MismatchPSP",
            event_type="SETTLED",
            reported_amount_cents=9_900,
            currency=Currency.USD,
        )
    )
    wh_dup = orch.ingest_webhook(
        PSPWebhookEvent(
            webhook_id="wh_dup_1",
            tx_id=tx_id,
            provider="MismatchPSP",
            event_type="SETTLED",
            reported_amount_cents=9_900,
            currency=Currency.USD,
        )
    )
    assert wh_first["duplicate"] is False
    assert wh_dup["duplicate"] is True

    rec2 = orch.reconciler.reconcile()
    assert rec2["breaks"][0]["break_type"] == "AMOUNT_MISMATCH"
    assert orch.store.get_payment_order(tx_id).status == PaymentStatus.CAPTURED
    container.store.close()
