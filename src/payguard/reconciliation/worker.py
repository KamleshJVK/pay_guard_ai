from __future__ import annotations

from payguard.domain.models import PaymentStatus, ReconciliationBreak
from payguard.ledger.service import PaymentStateMachine
from payguard.storage.sqlite_store import SQLiteStore


class ReconciliationService:
    """Outbox dispatcher and T+1 settlement reconciliation break detector."""

    def __init__(self, store: SQLiteStore) -> None:
        self._store = store

    def dispatch_outbox(self) -> list[dict[str, object]]:
        """Publish pending transactional outbox events idempotently."""
        pending = self._store.fetch_pending_outbox_events()
        dispatched: list[dict[str, object]] = []
        for event in pending:
            self._store.mark_outbox_published(str(event["event_id"]))
            dispatched.append(event)
        return dispatched

    def reconcile(self) -> dict[str, object]:
        """Compare internal PaymentOrders against received PSP settlement webhooks."""
        orders = self._store.list_payment_orders()
        breaks: list[ReconciliationBreak] = []
        auto_settled: list[str] = []

        for order in orders:
            if order.status not in {PaymentStatus.CAPTURED, PaymentStatus.SETTLED, PaymentStatus.AUTHORIZED}:
                continue

            webhooks = self._store.get_webhooks_for_tx(order.tx_id)
            settled_hooks = [wh for wh in webhooks if wh.event_type == "SETTLED"]

            if order.status == PaymentStatus.AUTHORIZED and not settled_hooks:
                breaks.append(
                    ReconciliationBreak(
                        tx_id=order.tx_id,
                        break_type="STALE_AUTHORIZED",
                        expected_cents=order.amount_cents,
                        actual_cents=0,
                        details="Transaction authorized locally but not captured or settled.",
                    )
                )
                continue

            if order.status == PaymentStatus.CAPTURED and not settled_hooks:
                breaks.append(
                    ReconciliationBreak(
                        tx_id=order.tx_id,
                        break_type="MISSING_SETTLEMENT_WEBHOOK",
                        expected_cents=order.amount_cents,
                        actual_cents=0,
                        details=f"No SETTLED webhook received from {order.psp_provider}.",
                    )
                )
                continue

            if settled_hooks:
                latest = settled_hooks[-1]
                if latest.reported_amount_cents != order.amount_cents or latest.currency != order.currency:
                    breaks.append(
                        ReconciliationBreak(
                            tx_id=order.tx_id,
                            break_type="AMOUNT_MISMATCH",
                            expected_cents=order.amount_cents,
                            actual_cents=latest.reported_amount_cents,
                            details=(
                                f"Ledger expected {order.amount_cents} {order.currency.value}, "
                                f"PSP reported {latest.reported_amount_cents} {latest.currency.value}."
                            ),
                        )
                    )
                    continue

                if order.status == PaymentStatus.CAPTURED:
                    PaymentStateMachine.transition(order, PaymentStatus.SETTLED)
                    self._store.save_payment_order(order)
                    auto_settled.append(order.tx_id)

        return {
            "checked_orders": len(orders),
            "auto_settled_tx_ids": auto_settled,
            "breaks": [b.model_dump(mode="json") for b in breaks],
        }
