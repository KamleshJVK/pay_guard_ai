from __future__ import annotations

from dataclasses import dataclass

from fastapi import Request

from payguard.api.auth import AuthService
from payguard.config import Settings
from payguard.copilot.agent import DisputeCopilot
from payguard.copilot.hybrid_rag import HybridRetriever
from payguard.copilot.llm_client import DeterministicMockLLMClient, GeminiLLMClient, LLMClient
from payguard.ledger.idempotency import IdempotencyManager
from payguard.ledger.service import LedgerService
from payguard.orchestrator import PaymentOrchestrator
from payguard.reconciliation.worker import ReconciliationService
from payguard.risk.engine import RiskEngine
from payguard.risk.velocity import VelocityTracker
from payguard.routing.bandit_router import ThompsonBanditRouter
from payguard.routing.psp_simulator import PSPProvider, build_default_psps
from payguard.storage.sqlite_store import SQLiteStore


@dataclass
class AppContainer:
    """Explicit dependency injection container bound to FastAPI app state."""

    settings: Settings
    store: SQLiteStore
    auth: AuthService
    orchestrator: PaymentOrchestrator


def build_container(
    settings: Settings | None = None,
    *,
    llm_client: LLMClient | None = None,
    providers: list[PSPProvider] | None = None,
) -> AppContainer:
    """Wire storage, ledger, risk, bandit router, hybrid RAG, and Gemini copilot."""
    cfg = settings or Settings()
    store = SQLiteStore(cfg.payguard_db_path)
    auth = AuthService(store)
    ledger = LedgerService(store)
    idempotency = IdempotencyManager(store)
    tracker = VelocityTracker()
    risk_engine = RiskEngine(tracker=tracker, settings=cfg)
    router = ThompsonBanditRouter(
        providers=providers or build_default_psps(),
        exploration_rate=cfg.bandit_exploration_rate,
    )
    reconciler = ReconciliationService(store)

    active_llm: LLMClient
    if llm_client is not None:
        active_llm = llm_client
    elif cfg.use_live_gemini():
        active_llm = GeminiLLMClient(
            api_key=cfg.gemini_api_key,
            model_name=cfg.gemini_model,
            embed_model_name=cfg.gemini_embed_model,
        )
    else:
        active_llm = DeterministicMockLLMClient()

    retriever = HybridRetriever(
        embed_fn=active_llm.embed_texts if cfg.use_live_gemini() else None
    )
    copilot = DisputeCopilot(
        store=store,
        tracker=tracker,
        retriever=retriever,
        llm_client=active_llm,
    )
    orchestrator = PaymentOrchestrator(
        store=store,
        ledger=ledger,
        idempotency=idempotency,
        risk_engine=risk_engine,
        router=router,
        reconciler=reconciler,
        copilot=copilot,
    )
    return AppContainer(settings=cfg, store=store, auth=auth, orchestrator=orchestrator)


def get_orchestrator(request: Request) -> PaymentOrchestrator:
    return request.app.state.container.orchestrator


def get_auth(request: Request) -> AuthService:
    return request.app.state.container.auth
