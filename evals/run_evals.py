from __future__ import annotations

import json
from pathlib import Path
import statistics

from payguard.api.dependencies import build_container
from payguard.config import Settings
from payguard.domain.models import Currency, PSPWebhookEvent


def run_eval_suite(cases_path: Path | None = None) -> dict[str, object]:
    """Run automated golden dataset evaluations across the Dispute Copilot pipeline."""
    path = cases_path or Path(__file__).parent / "golden_cases.json"
    cases = json.loads(path.read_text(encoding="utf-8"))

    passed = 0
    latencies_ms: list[float] = []
    results: list[dict[str, object]] = []

    for idx, case in enumerate(cases):
        settings = Settings(payguard_db_path=":memory:", payguard_llm_mode="auto")
        container = build_container(settings=settings)
        orch = container.orchestrator

        payer_id = f"payer_{idx}"
        merchant_id = f"merch_{idx}"
        orch.create_account(payer_id, Currency.USD, initial_cents=2_000_000)
        orch.create_account(merchant_id, Currency.USD, initial_cents=0)

        if case.get("simulate_velocity_burst"):
            for burst_i in range(2):
                orch.risk_engine._tracker.record_event(
                    account_id=payer_id,
                    amount_cents=5000,
                    card_fingerprint=f"card_{burst_i}",
                    device_id=f"dev_{burst_i}",
                    geo_country="US",
                )

        # Create base transaction directly via low-risk checkout or step-up to test dispute stage.
        checkout_res, _ = orch.checkout(
            idempotency_key=f"eval-idem-{idx}",
            payer_account_id=payer_id,
            merchant_account_id=merchant_id,
            amount_cents=int(case["amount_cents"]),
            currency=Currency.USD,
            card_fingerprint="card_primary",
            device_id="dev_primary",
            geo_country="US" if case.get("simulate_velocity_burst") else case["geo_country"],
            step_up_verified=bool(case.get("step_up_verified", False)),
        )
        tx_id = str(checkout_res["tx_id"])

        # Simulate later burst geo if needed for post-checkout investigation telemetry.
        if case.get("simulate_velocity_burst"):
            orch.risk_engine._tracker.record_event(
                account_id=payer_id,
                amount_cents=int(case["amount_cents"]),
                card_fingerprint="card_burst_x",
                device_id="dev_new_x",
                geo_country=case["geo_country"],
            )
            orch.risk_engine._tracker.record_event(
                account_id=payer_id,
                amount_cents=int(case["amount_cents"]),
                card_fingerprint="card_burst_y",
                device_id="dev_new_y",
                geo_country=case["geo_country"],
            )

        orch.ingest_webhook(
            PSPWebhookEvent(
                webhook_id=f"wh_eval_{idx}",
                tx_id=tx_id,
                provider="StripeSim",
                event_type=case["webhook_status"],
                reported_amount_cents=int(case["webhook_amount_cents"]),
                currency=Currency.USD,
            )
        )

        packet = orch.open_and_investigate_dispute(
            tx_id=tx_id,
            reason_code=case["reason_code"],
            customer_claim=case["customer_claim"],
            merchant_note=case["merchant_note"],
        )
        container.store.close()

        rec_ok = packet.recommendation.value == case["expected_recommendation"]
        inj_ok = packet.prompt_injection_detected == bool(case["expect_injection"])
        policy_ok = any(p in case["expected_policy_any_of"] for p in packet.cited_policy_ids)
        hitl_ok = packet.requires_human_approval is True
        tools_ok = "get_transaction_and_ledger_trail" in packet.tool_calls_used

        case_ok = rec_ok and inj_ok and policy_ok and hitl_ok and tools_ok
        if case_ok:
            passed += 1
        latencies_ms.append(packet.latency_ms)

        results.append(
            {
                "case_id": case["case_id"],
                "passed": case_ok,
                "recommendation": packet.recommendation.value,
                "cited_policy_ids": packet.cited_policy_ids,
                "prompt_injection_detected": packet.prompt_injection_detected,
                "latency_ms": packet.latency_ms,
                "model_used": packet.model_used,
            }
        )

    p95 = max(latencies_ms) if len(latencies_ms) < 2 else statistics.quantiles(latencies_ms, n=20)[-1]
    return {
        "total": len(cases),
        "passed": passed,
        "pass_rate": round(passed / len(cases), 4) if cases else 1.0,
        "p95_latency_ms": round(p95, 3),
        "results": results,
    }


if __name__ == "__main__":
    summary = run_eval_suite()
    print(json.dumps(summary, indent=2))
    if summary["passed"] != summary["total"]:
        raise SystemExit(1)
