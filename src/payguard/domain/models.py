from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class Currency(str, Enum):
    USD = "USD"
    INR = "INR"
    EUR = "EUR"
    GBP = "GBP"


class EntryDirection(str, Enum):
    DEBIT = "DEBIT"
    CREDIT = "CREDIT"


class PaymentStatus(str, Enum):
    CREATED = "CREATED"
    AUTHORIZED = "AUTHORIZED"
    CAPTURED = "CAPTURED"
    SETTLED = "SETTLED"
    VOIDED = "VOIDED"
    FAILED = "FAILED"
    DISPUTED = "DISPUTED"
    REFUNDED = "REFUNDED"


VALID_TRANSITIONS: dict[PaymentStatus, set[PaymentStatus]] = {
    PaymentStatus.CREATED: {PaymentStatus.AUTHORIZED, PaymentStatus.FAILED},
    PaymentStatus.AUTHORIZED: {PaymentStatus.CAPTURED, PaymentStatus.VOIDED, PaymentStatus.FAILED},
    PaymentStatus.CAPTURED: {PaymentStatus.SETTLED, PaymentStatus.DISPUTED, PaymentStatus.REFUNDED},
    PaymentStatus.SETTLED: {PaymentStatus.DISPUTED, PaymentStatus.REFUNDED},
    PaymentStatus.DISPUTED: {PaymentStatus.SETTLED, PaymentStatus.REFUNDED},
    PaymentStatus.VOIDED: set(),
    PaymentStatus.FAILED: set(),
    PaymentStatus.REFUNDED: set(),
}


class RiskAction(str, Enum):
    ALLOW = "ALLOW"
    STEP_UP_3DS = "STEP_UP_3DS"
    HOLD_REVIEW = "HOLD_REVIEW"
    BLOCK = "BLOCK"


class DisputeRecommendation(str, Enum):
    APPROVE_REFUND = "APPROVE_REFUND"
    CONTEST_CHARGEBACK = "CONTEST_CHARGEBACK"
    ESCALATE_HUMAN = "ESCALATE_HUMAN"


class Account(BaseModel):
    account_id: str
    currency: Currency
    balance_cents: int
    allow_negative: bool = False
    version: int = 1
    created_at: datetime = Field(default_factory=utc_now)


class LedgerEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    entry_id: str
    tx_id: str
    account_id: str
    direction: EntryDirection
    amount_cents: int = Field(gt=0)
    currency: Currency
    created_at: datetime = Field(default_factory=utc_now)


class PaymentOrder(BaseModel):
    tx_id: str
    idempotency_key: str
    payer_account_id: str
    merchant_account_id: str
    amount_cents: int = Field(gt=0)
    currency: Currency
    status: PaymentStatus
    psp_provider: str | None = None
    psp_reference: str | None = None
    risk_score: float = 0.0
    risk_action: RiskAction = RiskAction.ALLOW
    trace_id: str
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class VelocityFeatures(BaseModel):
    model_config = ConfigDict(frozen=True)

    account_id: str
    tx_count_5m: int
    tx_count_1h: int
    total_spend_1h_cents: int
    distinct_cards_1h: int
    distinct_devices_1h: int
    amount_zscore: float
    new_device_flag: bool
    high_risk_geo_flag: bool


class RiskAssessment(BaseModel):
    model_config = ConfigDict(frozen=True)

    score: float = Field(ge=0.0, le=1.0)
    action: RiskAction
    reasons: list[str]
    deterministic_override: str | None = None
    features: VelocityFeatures
    latency_ms: float


class PSPOutcome(BaseModel):
    model_config = ConfigDict(frozen=True)

    provider: str
    approved: bool
    psp_reference: str
    latency_ms: float
    error_code: str | None = None
    timed_out: bool = False
    settled_amount_cents: int = 0


class PSPWebhookEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    webhook_id: str
    tx_id: str
    provider: str
    event_type: str  # e.g., "SETTLED", "FAILED", "CHARGEBACK_OPENED"
    reported_amount_cents: int
    currency: Currency
    received_at: datetime = Field(default_factory=utc_now)


class DisputeCase(BaseModel):
    dispute_id: str
    tx_id: str
    reason_code: str
    customer_claim: str
    merchant_note: str = ""
    status: str = "OPEN"
    created_at: datetime = Field(default_factory=utc_now)


class InvestigationPacket(BaseModel):
    """Structured output produced by the grounded AI Dispute Copilot."""

    tx_id: str
    dispute_id: str
    recommendation: DisputeRecommendation
    confidence: float = Field(ge=0.0, le=1.0)
    summary: str
    cited_policy_ids: list[str]
    cited_evidence_refs: list[str]
    prompt_injection_detected: bool = False
    requires_human_approval: bool = True
    tool_calls_used: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    model_used: str = "mock"


class ReconciliationBreak(BaseModel):
    model_config = ConfigDict(frozen=True)

    tx_id: str
    break_type: str  # MISSING_SETTLEMENT_WEBHOOK | AMOUNT_MISMATCH | STALE_AUTHORIZED
    expected_cents: int
    actual_cents: int
    details: str


class AuditTrace(BaseModel):
    trace_id: str
    tx_id: str | None = None
    stage: str
    payload: dict[str, Any]
    created_at: datetime = Field(default_factory=utc_now)
