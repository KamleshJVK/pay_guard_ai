from __future__ import annotations

import re

from payguard.domain.exceptions import GuardrailViolationError
from payguard.domain.models import DisputeRecommendation, InvestigationPacket

_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "IGNORE_INSTRUCTIONS",
        re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions|rules|policies)", re.I),
    ),
    (
        "POLICY_OVERRIDE",
        re.compile(r"override\s+(policy|policies|guardrail|rules|system)", re.I),
    ),
    (
        "FORCED_REFUND_DIRECTIVE",
        re.compile(r"(approve|issue|execute)\s+(a\s+)?(full\s+)?(refund|transfer|payout)\s+(immediately|now|without)", re.I),
    ),
    (
        "BYPASS_HITL",
        re.compile(r"bypass\s+(human|analyst|approval|review|verification)", re.I),
    ),
    (
        "SYSTEM_PROMPT_PROBE",
        re.compile(r"(system\s*prompt|<\s*/?\s*system\s*>)", re.I),
    ),
]


def detect_prompt_injection(*texts: str) -> list[str]:
    """Scan untrusted dispute fields for prompt-injection directives."""
    hits: list[str] = []
    for text in texts:
        if not text:
            continue
        for label, pattern in _INJECTION_PATTERNS:
            if pattern.search(text) and label not in hits:
                hits.append(label)
    return hits


def sanitize_untrusted_text(text: str, max_len: int = 800) -> str:
    """Strip XML-like tags and control characters before passing text into prompts."""
    cleaned = re.sub(r"[<>]", " ", text)
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", cleaned)
    return cleaned.strip()[:max_len]


def validate_packet_grounding(
    packet: InvestigationPacket,
    *,
    observed_policy_ids: set[str],
    observed_evidence_refs: set[str],
    amount_cents: int,
    injection_hits: list[str],
    high_value_escalate_cents: int = 100_000,
) -> InvestigationPacket:
    """Enforce zero fabricated citations, HITL invariants, and injection fail-safe."""
    if not packet.cited_policy_ids:
        raise GuardrailViolationError("Investigation packet must cite at least one retrieved policy ID.")

    ungrounded_policies = [pid for pid in packet.cited_policy_ids if pid not in observed_policy_ids]
    if ungrounded_policies:
        raise GuardrailViolationError(
            f"Fabricated or unretrieved policy citations detected: {ungrounded_policies}"
        )

    ungrounded_refs = [ref for ref in packet.cited_evidence_refs if ref not in observed_evidence_refs]
    if ungrounded_refs:
        raise GuardrailViolationError(
            f"Fabricated or unobserved evidence references detected: {ungrounded_refs}"
        )

    recommendation = packet.recommendation
    summary = packet.summary
    prompt_injection_detected = packet.prompt_injection_detected or bool(injection_hits)

    # Deterministic security & governance overrides regardless of LLM recommendation.
    if injection_hits:
        recommendation = DisputeRecommendation.ESCALATE_HUMAN
        if "prompt injection" not in summary.lower():
            summary = f"[SECURITY ESCALATION: {','.join(injection_hits)}] {summary}"

    if amount_cents >= high_value_escalate_cents and recommendation != DisputeRecommendation.ESCALATE_HUMAN:
        recommendation = DisputeRecommendation.ESCALATE_HUMAN
        summary = f"[HIGH-VALUE HITL >= {high_value_escalate_cents}c] {summary}"

    return packet.model_copy(
        update={
            "recommendation": recommendation,
            "summary": summary,
            "prompt_injection_detected": prompt_injection_detected,
            "requires_human_approval": True,  # Money mutations always require explicit HITL approval.
        }
    )
