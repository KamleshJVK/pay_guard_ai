from __future__ import annotations

from fastapi.testclient import TestClient

from evals.run_evals import run_eval_suite
from payguard.api.main import create_app
from payguard.config import Settings


def test_full_api_e2e_auth_checkout_dispute_hitl_and_audit() -> None:
    app = create_app(Settings(payguard_db_path=":memory:", payguard_llm_mode="mock"))
    with TestClient(app) as client:
        # Unauthenticated requests to protected APIs fail closed with 401
        assert client.get("/accounts").status_code == 401
        assert client.get("/auth/me").status_code == 401

        # Public landing HTML & metadata remain reachable
        root_html = client.get("/", headers={"Accept": "text/html"})
        assert root_html.status_code == 200
        assert "PayGuard AI" in root_html.text
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/ops/meta").json()["llm_mode"] == "mock"

        # Invalid credentials rejected
        bad_login = client.post("/auth/login", json={"username": "test1", "password": "wrong"})
        assert bad_login.status_code == 401

        # Static default user (test1 / test123) signs in successfully
        static_login = client.post("/auth/login", json={"username": "test1", "password": "test123"})
        assert static_login.status_code == 200
        assert static_login.json()["username"] == "test1"
        assert client.get("/auth/me").json() == {"authenticated": True, "username": "test1"}

        # Logout invalidates session token
        assert client.post("/auth/logout").status_code == 200
        assert client.get("/auth/me").status_code == 401

        # Create a brand-new persistent user via /auth/register; duplicate fails with 409
        reg = client.post("/auth/register", json={"username": "analyst_a", "password": "pass999"})
        assert reg.status_code == 201
        token = reg.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        dup_reg = client.post("/auth/register", json={"username": "analyst_a", "password": "pass999"})
        assert dup_reg.status_code == 409

        # Authenticated flow with created user
        assert client.post(
            "/accounts",
            json={"account_id": "alice", "currency": "USD", "initial_cents": 50_000},
            headers=headers,
        ).status_code == 201
        assert client.post(
            "/accounts",
            json={"account_id": "acme", "currency": "USD", "initial_cents": 0},
            headers=headers,
        ).status_code == 201
        accounts = client.get("/accounts", headers=headers).json()
        assert {a["account_id"] for a in accounts} == {"alice", "acme"}

        checkout_body = {
            "payer_account_id": "alice",
            "merchant_account_id": "acme",
            "amount_cents": 12_500,
            "currency": "USD",
            "card_fingerprint": "fp_alice_1",
            "device_id": "dev_alice_1",
            "geo_country": "US",
        }
        r1 = client.post(
            "/payments/checkout",
            json=checkout_body,
            headers={**headers, "Idempotency-Key": "e2e-1"},
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["idempotent_replay"] is False
        assert d1["status"] == "CAPTURED"
        tx_id = d1["tx_id"]
        trace_id = d1["trace_id"]
        assert len(client.get("/ops/orders", headers=headers).json()) == 1

        # Exact retry returns cached replay without double-debiting
        r_replay = client.post(
            "/payments/checkout",
            json=checkout_body,
            headers={**headers, "Idempotency-Key": "e2e-1"},
        )
        assert r_replay.status_code == 200
        assert r_replay.json()["idempotent_replay"] is True
        assert client.get("/accounts/alice", headers=headers).json()["balance_cents"] == 37_500
        assert client.get("/accounts/acme", headers=headers).json()["balance_cents"] == 12_500

        # Same key with different payload returns 409 Conflict
        r_conflict = client.post(
            "/payments/checkout",
            json={**checkout_body, "amount_cents": 999},
            headers={**headers, "Idempotency-Key": "e2e-1"},
        )
        assert r_conflict.status_code == 409

        # Settle via PSP webhook
        r_wh = client.post(
            "/webhooks/psp",
            json={
                "webhook_id": "wh_e2e_1",
                "tx_id": tx_id,
                "provider": d1["psp"]["provider"],
                "event_type": "SETTLED",
                "reported_amount_cents": 12_500,
                "currency": "USD",
            },
        )
        assert r_wh.status_code == 200
        assert r_wh.json()["status"] == "SETTLED"

        # Open dispute -> AI investigates using read-only tools -> HITL approves refund
        r_inv = client.post(
            f"/disputes/{tx_id}/investigate",
            json={
                "reason_code": "VISA_13_1",
                "customer_claim": "Service not delivered.",
                "merchant_note": "Delivery confirmed via courier.",
            },
            headers=headers,
        )
        assert r_inv.status_code == 200
        inv = r_inv.json()
        assert inv["requires_human_approval"] is True
        assert inv["cited_policy_ids"]

        # AI investigation did NOT touch balances yet
        assert client.get("/accounts/alice", headers=headers).json()["balance_cents"] == 37_500

        # Explicit HITL sign-off executes the refund double-entry transfer
        r_hitl = client.post(
            f"/disputes/{tx_id}/approve-action",
            json={"analyst_id": "analyst_a", "decision": "APPROVE_REFUND"},
            headers=headers,
        )
        assert r_hitl.status_code == 200
        assert r_hitl.json()["status"] == "REFUNDED"
        assert client.get("/accounts/alice", headers=headers).json()["balance_cents"] == 50_000
        assert client.get("/accounts/acme", headers=headers).json()["balance_cents"] == 0

        # Ledger invariant holds globally + full audit trace captured
        audit = client.get("/ops/ledger-audit", headers=headers).json()
        assert audit["balanced"] is True
        trace = client.get(f"/ops/traces/{trace_id}", headers=headers).json()
        stages = [ev["stage"] for ev in trace["events"]]
        assert "RISK_ASSESSMENT" in stages
        assert "PSP_ROUTING" in stages
        assert "LEDGER_CAPTURED" in stages
        assert "COPILOT_INVESTIGATION" in stages
        assert "HITL_RESOLUTION" in stages


def test_golden_ai_eval_suite_passes_100_percent() -> None:
    summary = run_eval_suite()
    assert summary["passed"] == summary["total"], summary
