from __future__ import annotations

import uuid

from payguard.copilot.agent import DisputeCopilot
from payguard.domain.exceptions import (
    IllegalStateTransitionError,
    PolicyViolationError,
    TransactionNotFoundError,
)
from payguard.domain.models import (
    Account,
    Currency,
    DisputeCase,
    DisputeRecommendation,
    InvestigationPacket,
    PaymentOrder,
    PaymentStatus,
    PSPWebhookEvent,
    RiskAction,
    utc_now,
)
from payguard.ledger.idempotency import IdempotencyManager
from payguard.ledger.service import LedgerService, PaymentStateMachine
from payguard.reconciliation.worker import ReconciliationService
from payguard.risk.engine import RiskEngine
from payguard.routing.bandit_router import ThompsonBanditRouter
from payguard.storage.sqlite_store import SQLiteStore


class PaymentOrchestrator:
    """Coordinates checkout, webhooks, HITL dispute resolution, and audit traces."""

    def __init__(
        self,
        store: SQLiteStore,
        ledger: LedgerService,
        idempotency: IdempotencyManager,
        risk_engine: RiskEngine,
        router: ThompsonBanditRouter,
        reconciler: ReconciliationService,
        copilot: DisputeCopilot,
    ) -> None:
        self.store = store
        self.ledger = ledger
        self.idempotency = idempotency
        self.risk_engine = risk_engine
        self.router = router
        self.reconciler = reconciler
        self.copilot = copilot

    def create_account(
        self,
        account_id: str,
        currency: Currency,
        initial_cents: int = 0,
    ) -> Account:
        return self.ledger.create_account(
            account_id=account_id,
            currency=currency,
            initial_cents=initial_cents,
        )

    def checkout(
        self,
        *,
        idempotency_key: str,
        payer_account_id: str,
        merchant_account_id: str,
        amount_cents: int,
        currency: Currency,
        card_fingerprint: str,
        device_id: str,
        geo_country: str = "US",
        step_up_verified: bool = False,
    ) -> tuple[dict[str, object], bool]:
        """Run idempotent checkout: Risk Gate -> Bandit PSP -> Double-Entry Ledger -> Trace."""
        request_payload = {
            "payer_account_id": payer_account_id,
            "merchant_account_id": merchant_account_id,
            "amount_cents": amount_cents,
            "currency": currency.value,
            "card_fingerprint": card_fingerprint,
            "device_id": device_id,
            "geo_country": geo_country,
            "step_up_verified": step_up_verified,
        }
        is_replay, cached = self.idempotency.acquire_or_replay(idempotency_key, request_payload)
        if is_replay and cached is not None:
            return cached, True

        tx_id = f"tx_{uuid.uuid4().hex[:14]}"
        trace_id = f"tr_{uuid.uuid4().hex[:14]}"
        try:
            # Validate accounts exist & share currency before charging upstream PSP.
            payer = self.ledger.get_account(payer_account_id)
            merchant = self.ledger.get_account(merchant_account_id)
            if payer.currency != currency or merchant.currency != currency:
                raise PolicyViolationError("Payer, merchant, and request currency must match.", http_status=422)

            assessment = self.risk_engine.assess(
                account_id=payer_account_id,
                amount_cents=amount_cents,
                card_fingerprint=card_fingerprint,
                device_id=device_id,
                geo_country=geo_country,
                record=True,
            )
            self.store.append_trace(
                trace_id=trace_id,
                tx_id=tx_id,
                stage="RISK_ASSESSMENT",
                payload=assessment.model_dump(mode="json"),
            )

            order = PaymentOrder(
                tx_id=tx_id,
                idempotency_key=idempotency_key,
                payer_account_id=payer_account_id,
                merchant_account_id=merchant_account_id,
                amount_cents=amount_cents,
                currency=currency,
                status=PaymentStatus.CREATED,
                risk_score=assessment.score,
                risk_action=assessment.action,
                trace_id=trace_id,
            )

            if assessment.action == RiskAction.BLOCK:
                PaymentStateMachine.transition(order, PaymentStatus.FAILED)
                self.store.save_payment_order(order)
                response = {
                    "tx_id": tx_id,
                    "trace_id": trace_id,
                    "status": order.status.value,
                    "risk": assessment.model_dump(mode="json"),
                    "psp": None,
                    "attempted_psps": [],
                }
                self.idempotency.complete(idempotency_key, response)
                return response, False

            if assessment.action == RiskAction.HOLD_REVIEW or (
                assessment.action == RiskAction.STEP_UP_3DS and not step_up_verified
            ):
                # Hold in CREATED/AUTHORIZED-pending state until 3DS or human approval rather than failing.
                self.store.save_payment_order(order)
                response = {
                    "tx_id": tx_id,
                    "trace_id": trace_id,
                    "status": order.status.value,
                    "requires_action": assessment.action.value,
                    "risk": assessment.model_dump(mode="json"),
                    "psp": None,
                    "attempted_psps": [],
                }
                self.idempotency.complete(idempotency_key, response)
                return response, False

            outcome, attempted = self.router.route_and_charge(
                tx_id=tx_id, amount_cents=amount_cents, currency=currency
            )
            order.psp_provider = outcome.provider
            order.psp_reference = outcome.psp_reference
            self.store.append_trace(
                trace_id=trace_id,
                tx_id=tx_id,
                stage="PSP_ROUTING",
                payload={"outcome": outcome.model_dump(mode="json"), "attempted": attempted},
            )

            if not outcome.approved:
                PaymentStateMachine.transition(order, PaymentStatus.FAILED)
                self.store.save_payment_order(order)
                response = {
                    "tx_id": tx_id,
                    "trace_id": trace_id,
                    "status": order.status.value,
                    "risk": assessment.model_dump(mode="json"),
                    "psp": outcome.model_dump(mode="json"),
                    "attempted_psps": attempted,
                }
                self.idempotency.complete(idempotency_key, response)
                return response, False

            PaymentStateMachine.transition(order, PaymentStatus.AUTHORIZED)
            self.ledger.transfer(
                tx_id=tx_id,
                from_id=payer_account_id,
                to_id=merchant_account_id,
                amount_cents=amount_cents,
                currency=currency,
                outbox_event_type="PAYMENT_CAPTURED",
            )
            PaymentStateMachine.transition(order, PaymentStatus.CAPTURED)
            self.store.save_payment_order(order)
            self.store.append_trace(
                trace_id=trace_id,
                tx_id=tx_id,
                stage="LEDGER_CAPTURED",
                payload={"amount_cents": amount_cents, "currency": currency.value},
            )

            response = {
                "tx_id": tx_id,
                "trace_id": trace_id,
                "status": order.status.value,
                "risk": assessment.model_dump(mode="json"),
                "psp": outcome.model_dump(mode="json"),
                "attempted_psps": attempted,
            }
            self.idempotency.complete(idempotency_key, response)
            return response, False
        except Exception:
            self.idempotency.abort(idempotency_key)
            raise

    def ingest_webhook(self, event: PSPWebhookEvent) -> dict[str, object]:
        """Record an upstream PSP webhook idempotently and update settlement state if valid."""
        order = self.store.get_payment_order(event.tx_id)
        if order is None:
            raise TransactionNotFoundError(f"Transaction '{event.tx_id}' not found.")

        inserted = self.store.record_webhook(event)
        if not inserted:
            return {"duplicate": True, "tx_id": event.tx_id, "status": order.status.value}

        if (
            event.event_type == "SETTLED"
            and event.reported_amount_cents == order.amount_cents
            and order.status == PaymentStatus.CAPTURED
        ):
            PaymentStateMachine.transition(order, PaymentStatus.SETTLED)
            self.store.save_payment_order(order)

        self.store.append_trace(
            trace_id=order.trace_id,
            tx_id=order.tx_id,
            stage="PSP_WEBHOOK",
            payload=event.model_dump(mode="json"),
        )
        return {"duplicate": False, "tx_id": order.tx_id, "status": order.status.value}

    def open_and_investigate_dispute(
        self,
        *,
        tx_id: str,
        reason_code: str,
        customer_claim: str,
        merchant_note: str = "",
    ) -> InvestigationPacket:
        """Mark transaction disputed (if eligible) and run grounded AI investigation."""
        order = self.store.get_payment_order(tx_id)
        if order is None:
            raise TransactionNotFoundError(f"Transaction '{tx_id}' not found.")

        if order.status in {PaymentStatus.CAPTURED, PaymentStatus.SETTLED}:
            PaymentStateMachine.transition(order, PaymentStatus.DISPUTED)
            self.store.save_payment_order(order)

        existing = self.store.get_dispute_by_tx(tx_id)
        dispute = DisputeCase(
            dispute_id=existing.dispute_id if existing else f"dsp_{uuid.uuid4().hex[:12]}",
            tx_id=tx_id,
            reason_code=reason_code,
            customer_claim=customer_claim,
            merchant_note=merchant_note,
            status="OPEN",
        )
        self.store.save_dispute(dispute)
        return self.copilot.investigate(dispute)

    def approve_dispute_action(
        self,
        *,
        tx_id: str,
        analyst_id: str,
        decision: DisputeRecommendation,
    ) -> dict[str, object]:
        """Deterministic HITL execution gate: only explicit human sign-off moves refund funds."""
        if not analyst_id.strip():
            raise PolicyViolationError("Explicit analyst_id is required for HITL sign-off.")

        order = self.store.get_payment_order(tx_id)
        if order is None:
            raise TransactionNotFoundError(f"Transaction '{tx_id}' not found.")
        if order.status not in {PaymentStatus.DISPUTED, PaymentStatus.CAPTURED, PaymentStatus.SETTLED}:
            raise IllegalStateTransitionError(
                f"Cannot resolve dispute on tx '{tx_id}' in state {order.status.value}."
            )

        refund_tx_id: str | None = None
        if decision == DisputeRecommendation.APPROVE_REFUND:
            refund_tx_id = f"ref_{tx_id}"
            self.ledger.transfer(
                tx_id=refund_tx_id,
                from_id=order.merchant_account_id,
                to_id=order.payer_account_id,
                amount_cents=order.amount_cents,
                currency=order.currency,
                outbox_event_type="DISPUTE_REFUNDED",
            )
            PaymentStateMachine.transition(order, PaymentStatus.REFUNDED)
        elif decision == DisputeRecommendation.CONTEST_CHARGEBACK:
            if order.status == PaymentStatus.DISPUTED:
                PaymentStateMachine.transition(order, PaymentStatus.SETTLED)
        else:
            raise PolicyViolationError(
                "ESCALATE_HUMAN leaves the dispute open for senior compliance review."
            )

        self.store.save_payment_order(order)
        dispute = self.store.get_dispute_by_tx(tx_id)
        if dispute is not None:
            dispute.status = f"RESOLVED_{decision.value}"
            self.store.save_dispute(dispute)

        self.store.append_trace(
            trace_id=order.trace_id,
            tx_id=order.tx_id,
            stage="HITL_RESOLUTION",
            payload={
                "analyst_id": analyst_id,
                "decision": decision.value,
                "refund_tx_id": refund_tx_id,
                "resolved_at": utc_now().isoformat(),
            },
        )
        return {
            "tx_id": tx_id,
            "status": order.status.value,
            "decision": decision.value,
            "analyst_id": analyst_id,
            "refund_tx_id": refund_tx_id,
        }
