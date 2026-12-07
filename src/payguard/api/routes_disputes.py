from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from payguard.api.auth import require_auth
from payguard.api.dependencies import get_orchestrator
from payguard.domain.models import DisputeRecommendation
from payguard.orchestrator import PaymentOrchestrator

router = APIRouter(
    prefix="/disputes",
    tags=["disputes"],
    dependencies=[Depends(require_auth)],
)


class InvestigateDisputeRequest(BaseModel):
    reason_code: str = Field(min_length=1)
    customer_claim: str = Field(min_length=1)
    merchant_note: str = ""


class ApproveDisputeActionRequest(BaseModel):
    analyst_id: str = Field(min_length=1)
    decision: DisputeRecommendation


@router.post("/{tx_id}/investigate")
async def investigate_dispute(
    tx_id: str,
    body: InvestigateDisputeRequest,
    orchestrator: PaymentOrchestrator = Depends(get_orchestrator),
) -> dict[str, object]:
    # Offload sync LLM / DB work to a worker thread so the async event loop stays non-blocking.
    packet = await asyncio.to_thread(
        orchestrator.open_and_investigate_dispute,
        tx_id=tx_id,
        reason_code=body.reason_code,
        customer_claim=body.customer_claim,
        merchant_note=body.merchant_note,
    )
    return packet.model_dump(mode="json")


@router.post("/{tx_id}/approve-action")
def approve_dispute_action(
    tx_id: str,
    body: ApproveDisputeActionRequest,
    orchestrator: PaymentOrchestrator = Depends(get_orchestrator),
) -> dict[str, object]:
    return orchestrator.approve_dispute_action(
        tx_id=tx_id,
        analyst_id=body.analyst_id,
        decision=body.decision,
    )
