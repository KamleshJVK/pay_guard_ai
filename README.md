# PayGuard AI

**Audit-Safe Deterministic Double-Entry Ledger + Real-Time Risk & Bandit Router + Grounded Gemini Dispute Copilot**

Built specifically as a production-grade Backend + Applied AI capstone and practice codebase for **Google AI-Assisted Coding & Systems Interviews**.

---

## Core Invariant

> **Probabilistic AI decides risk scores, PSP routing weights, and investigation packets; deterministic backend code owns money movement, state transitions, and policy enforcement.**

```text
POST /payments/checkout (Idempotency-Key)
   │
   ├─► IdempotencyManager (SHA-256 canonical payload + lease lock)
   ├─► VelocityTracker + RiskEngine (<50ms sliding window + rules override)
   ├─► ThompsonBanditRouter (Beta sampling + CircuitBreaker failover)
   ├─► LedgerService (ordered account locks + int64 double-entry + outbox)
   └─► AuditTrace (trace_id -> risk -> psp -> ledger -> copilot -> HITL)

POST /disputes/{tx_id}/investigate
   │
   ├─► Prompt-Injection Pre-Scan & Delimiter Sanitization
   ├─► GeminiLLMClient / DeterministicMockLLMClient
   │      └─ ReadOnlyCopilotTools (ZERO write tools!)
   │            ├─ get_transaction_and_ledger_trail
   │            ├─ get_account_velocity_features
   │            ├─ get_psp_webhooks
   │            └─ search_policy_docs (BM25 + Dense Vector RRF Hybrid RAG)
   └─► Guardrail Validator (citation grounding + HITL gate -> InvestigationPacket)
```

---

## Project Structure

- `src/payguard/domain/` — `Currency`, `PaymentStatus`, finite state machine transitions, explicit domain exceptions
- `src/payguard/storage/sqlite_store.py` — ACID SQLite store (WAL mode, `BEGIN IMMEDIATE`, outbox, webhooks, audit traces)
- `src/payguard/ledger/` — Thread-safe deadlock-free double-entry ledger, exact penny split, canonical idempotency
- `src/payguard/risk/` — Sliding-window velocity tracker (`clock` DI) + logistic risk scorer with deterministic overrides
- `src/payguard/routing/` — Thread-safe `CircuitBreaker`, `SimulatedPSP`s, and `ThompsonBanditRouter`
- `src/payguard/copilot/` — Hybrid RAG (`BM25 + embeddings + RRF`), read-only tools, `google-genai` Gemini client, prompt-injection & citation guardrails
- `src/payguard/reconciliation/` — Transactional outbox dispatcher + settlement break detector
- `src/payguard/api/` — FastAPI routes, DI container, async-safe `asyncio.to_thread` copilot endpoint
- `evals/` — Golden dataset + automated evaluation runner (`evals/run_evals.py`)
- `tests/` — Concurrency, idempotency, fake-clock boundary, guardrail, reconciliation, and E2E API tests

---

## Quickstart

### 1. Create Virtual Environment & Install Dependencies

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

**macOS / Linux (bash/zsh):**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Configure Gemini API (Optional — Works Offline Too!)

Copy `.env.example` to `.env`:

```powershell
# PowerShell
Copy-Item .env.example .env
# macOS / Linux: cp .env.example .env
```

- **Live Gemini mode:** Set `GEMINI_API_KEY=<your-key>` and `PAYGUARD_LLM_MODE=gemini` in `.env` (uses `gemini-2.5-flash` for tool-calling + Pydantic structured output and `gemini-embedding-001` for Hybrid RAG vectors).
- **Offline/CI mode:** Leave `GEMINI_API_KEY` empty (or set `PAYGUARD_LLM_MODE=mock`). The system runs full retrieval, read-only tools, and deterministic policy evaluation with zero network calls.

### 3. Run Unit, Concurrency & E2E Tests

```bash
pytest -v
```

### 4. Run Automated AI Evaluation Harness

```bash
python evals/run_evals.py
```

### 5. Run FastAPI Server Locally

```bash
uvicorn payguard.api.main:app --reload --port 8000
```

Interactive OpenAPI docs will be available at `http://127.0.0.1:8000/docs` (and the web console at `http://127.0.0.1:8000/`).

---

## Key API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `POST` | `/accounts` | Create currency-scoped account (funded via double-entry clearing pair) |
| `GET` | `/accounts/{account_id}` | Fetch current minor-unit balance and optimistic version |
| `POST` | `/payments/checkout` | Idempotent checkout (`Idempotency-Key` header required) |
| `POST` | `/webhooks/psp` | Idempotent upstream PSP settlement webhook ingestion |
| `POST` | `/disputes/{tx_id}/investigate` | Run grounded Gemini / Mock Dispute Copilot (`requires_human_approval=True`) |
| `POST` | `/disputes/{tx_id}/approve-action` | Deterministic HITL approval gate executing refund or contesting chargeback |
| `POST` | `/ops/reconcile` | Detect missing webhooks or settlement amount mismatches |
| `GET` | `/ops/ledger-audit` | Verify global double-entry conservation ($\sum \text{debits} = \sum \text{credits}$) |
| `GET` | `/ops/traces/{trace_id}` | Inspect end-to-end payment + AI decision trace |
