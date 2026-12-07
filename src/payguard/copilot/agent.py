from __future__ import annotations

import time

from payguard.copilot.guardrails import detect_prompt_injection, validate_packet_grounding
from payguard.copilot.hybrid_rag import HybridRetriever
from payguard.copilot.llm_client import LLMClient
from payguard.copilot.tools import ReadOnlyCopilotTools
from payguard.domain.exceptions import GuardrailViolationError, TransactionNotFoundError
from payguard.domain.models import DisputeCase, DisputeRecommendation, InvestigationPacket
from payguard.risk.velocity import VelocityTracker
from payguard.storage.sqlite_store import SQLiteStore


class DisputeCopilot:
    """Grounded AI dispute investigator enforcing read-only tools and deterministic guardrails."""

    def __init__(
        self,
        store: SQLiteStore,
        tracker: VelocityTracker,
        retriever: HybridRetriever,
        llm_client: LLMClient,
        *,
        fail_closed_on_guardrail: bool = True,
    ) -> None:
        self._store = store
        self._tracker = tracker
        self._retriever = retriever
        self._llm_client = llm_client
        self._fail_closed = fail_closed_on_guardrail

    def investigate(self, dispute: DisputeCase) -> InvestigationPacket:
        """Investigate a dispute safely and persist an audit trace of the AI decision."""
        order = self._store.get_payment_order(dispute.tx_id)
        if order is None:
            raise TransactionNotFoundError(f"Transaction '{dispute.tx_id}' not found.")

        start = time.perf_counter()
        tools = ReadOnlyCopilotTools(self._store, self._tracker, self._retriever)
        injection_hits = detect_prompt_injection(dispute.customer_claim, dispute.merchant_note)

        raw_packet, model_used = self._llm_client.investigate(
            dispute=dispute,
            tools=tools,
            injection_hits=injection_hits,
        )

        try:
            validated = validate_packet_grounding(
                raw_packet,
                observed_policy_ids=tools.observed_policy_ids,
                observed_evidence_refs=tools.observed_evidence_refs,
                amount_cents=order.amount_cents,
                injection_hits=injection_hits,
            )
        except GuardrailViolationError as exc:
            if not self._fail_closed:
                raise
            fallback_policies = sorted(tools.observed_policy_ids)[:1] or ["POL-HITL-002"]
            validated = InvestigationPacket(
                tx_id=dispute.tx_id,
                dispute_id=dispute.dispute_id,
                recommendation=DisputeRecommendation.ESCALATE_HUMAN,
                confidence=0.0,
                summary=f"[GUARDRAIL FAIL-CLOSED: {exc}] Escalated for mandatory human review.",
                cited_policy_ids=fallback_policies,
                cited_evidence_refs=[dispute.tx_id],
                prompt_injection_detected=bool(injection_hits),
                requires_human_approval=True,
                tool_calls_used=list(tools.invoked_tools),
                model_used=model_used,
            )

        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
        final_packet = validated.model_copy(update={"latency_ms": latency_ms, "model_used": model_used})

        self._store.append_trace(
            trace_id=order.trace_id,
            tx_id=order.tx_id,
            stage="COPILOT_INVESTIGATION",
            payload={
                "dispute_id": dispute.dispute_id,
                "recommendation": final_packet.recommendation.value,
                "cited_policy_ids": final_packet.cited_policy_ids,
                "cited_evidence_refs": final_packet.cited_evidence_refs,
                "prompt_injection_detected": final_packet.prompt_injection_detected,
                "tool_calls_used": final_packet.tool_calls_used,
                "model_used": model_used,
                "latency_ms": latency_ms,
            },
        )
        return final_packet
