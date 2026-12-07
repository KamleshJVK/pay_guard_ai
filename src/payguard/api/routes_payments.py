from __future__ import annotations

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field

from payguard.api.auth import require_auth
from payguard.api.dependencies import get_orchestrator
from payguard.domain.models import Currency, PSPWebhookEvent
from payguard.orchestrator import PaymentOrchestrator

router = APIRouter(tags=["payments"])


class CreateAccountRequest(BaseModel):
    account_id: str = Field(min_length=1)
    currency: Currency
    initial_cents: int = Field(default=0, ge=0)


class TransferRequest(BaseModel):
    tx_id: str = Field(min_length=1)
    from_id: str = Field(min_length=1)
    to_id: str = Field(min_length=1)
    amount_cents: int = Field(gt=0)
    currency: Currency


class CheckoutRequest(BaseModel):
    payer_account_id: str = Field(min_length=1)
    merchant_account_id: str = Field(min_length=1)
    amount_cents: int = Field(gt=0)
    currency: Currency
    card_fingerprint: str = Field(min_length=1)
    device_id: str = Field(min_length=1)
    geo_country: str = Field(default="US", min_length=2, max_length=16)
    step_up_verified: bool = False


class WebhookRequest(BaseModel):
    webhook_id: str = Field(min_length=1)
    tx_id: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    event_type: str = Field(min_length=1)
    reported_amount_cents: int = Field(ge=0)
    currency: Currency


@router.post("/accounts", status_code=201, dependencies=[Depends(require_auth)])
def create_account(
    body: CreateAccountRequest,
    orchestrator: PaymentOrchestrator = Depends(get_orchestrator),
) -> dict[str, object]:
    account = orchestrator.create_account(
        account_id=body.account_id,
        currency=body.currency,
        initial_cents=body.initial_cents,
    )
    return account.model_dump(mode="json")


@router.get("/accounts", dependencies=[Depends(require_auth)])
def list_accounts(
    include_clearing: bool = False,
    orchestrator: PaymentOrchestrator = Depends(get_orchestrator),
) -> list[dict[str, object]]:
    accounts = orchestrator.store.list_accounts()
    if not include_clearing:
        accounts = [a for a in accounts if not a.account_id.startswith("__CLEARING_")]
    return [a.model_dump(mode="json") for a in accounts]


@router.get("/accounts/{account_id}", dependencies=[Depends(require_auth)])
def get_account(
    account_id: str,
    orchestrator: PaymentOrchestrator = Depends(get_orchestrator),
) -> dict[str, object]:
    return orchestrator.ledger.get_account(account_id).model_dump(mode="json")


@router.post("/ledger/transfer", dependencies=[Depends(require_auth)])
def direct_transfer(
    body: TransferRequest,
    orchestrator: PaymentOrchestrator = Depends(get_orchestrator),
) -> dict[str, object]:
    debit, credit = orchestrator.ledger.transfer(
        tx_id=body.tx_id,
        from_id=body.from_id,
        to_id=body.to_id,
        amount_cents=body.amount_cents,
        currency=body.currency,
    )
    return {
        "tx_id": body.tx_id,
        "debit": debit.model_dump(mode="json"),
        "credit": credit.model_dump(mode="json"),
    }


@router.post("/payments/checkout", dependencies=[Depends(require_auth)])
def checkout(
    body: CheckoutRequest,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    orchestrator: PaymentOrchestrator = Depends(get_orchestrator),
) -> dict[str, object]:
    if not idempotency_key:
        raise HTTPException(status_code=400, detail="Missing Idempotency-Key header.")
    result, replayed = orchestrator.checkout(
        idempotency_key=idempotency_key,
        payer_account_id=body.payer_account_id,
        merchant_account_id=body.merchant_account_id,
        amount_cents=body.amount_cents,
        currency=body.currency,
        card_fingerprint=body.card_fingerprint,
        device_id=body.device_id,
        geo_country=body.geo_country,
        step_up_verified=body.step_up_verified,
    )
    return {"idempotent_replay": replayed, **result}


@router.post("/webhooks/psp")
def psp_webhook(
    body: WebhookRequest,
    orchestrator: PaymentOrchestrator = Depends(get_orchestrator),
) -> dict[str, object]:
    event = PSPWebhookEvent(
        webhook_id=body.webhook_id,
        tx_id=body.tx_id,
        provider=body.provider,
        event_type=body.event_type,
        reported_amount_cents=body.reported_amount_cents,
        currency=body.currency,
    )
    return orchestrator.ingest_webhook(event)
