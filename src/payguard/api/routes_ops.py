from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, Request
from fastapi.responses import FileResponse, JSONResponse, Response

from payguard.api.auth import require_auth
from payguard.api.dependencies import get_orchestrator
from payguard.orchestrator import PaymentOrchestrator

router = APIRouter(tags=["ops"])
_INDEX_HTML = Path(__file__).parent / "static" / "index.html"


@router.get("/", include_in_schema=False)
def root(request: Request) -> Response:
    """Serve interactive PayGuard AI dashboard for browsers; JSON metadata for API clients."""
    if "text/html" in request.headers.get("accept", "").lower() and _INDEX_HTML.exists():
        return FileResponse(_INDEX_HTML, media_type="text/html")
    return JSONResponse(_service_meta(request))


def _service_meta(request: Request) -> dict[str, str]:
    settings = request.app.state.container.settings
    return {
        "service": "PayGuard AI",
        "version": "0.1.0",
        "status": "ok",
        "llm_mode": "gemini" if settings.use_live_gemini() else "mock",
        "docs_url": "/docs",
        "health_url": "/health",
    }


@router.get("/ops/meta")
def ops_meta(request: Request) -> dict[str, str]:
    return _service_meta(request)


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ops/orders", dependencies=[Depends(require_auth)])
def list_orders(
    orchestrator: PaymentOrchestrator = Depends(get_orchestrator),
) -> list[dict[str, object]]:
    orders = orchestrator.store.list_payment_orders()
    return [o.model_dump(mode="json") for o in reversed(orders)]


@router.get("/ops/ledger-audit", dependencies=[Depends(require_auth)])
def ledger_audit(
    orchestrator: PaymentOrchestrator = Depends(get_orchestrator),
) -> dict[str, object]:
    return orchestrator.ledger.verify_invariants()


@router.get("/ops/router-stats", dependencies=[Depends(require_auth)])
def router_stats(
    orchestrator: PaymentOrchestrator = Depends(get_orchestrator),
) -> dict[str, object]:
    return orchestrator.router.get_stats()


@router.post("/ops/outbox-dispatch", dependencies=[Depends(require_auth)])
def dispatch_outbox(
    orchestrator: PaymentOrchestrator = Depends(get_orchestrator),
) -> dict[str, object]:
    dispatched = orchestrator.reconciler.dispatch_outbox()
    return {"dispatched_count": len(dispatched), "events": dispatched}


@router.post("/ops/reconcile", dependencies=[Depends(require_auth)])
def reconcile(
    orchestrator: PaymentOrchestrator = Depends(get_orchestrator),
) -> dict[str, object]:
    return orchestrator.reconciler.reconcile()


@router.get("/ops/traces/{trace_id}", dependencies=[Depends(require_auth)])
def get_traces(
    trace_id: str,
    orchestrator: PaymentOrchestrator = Depends(get_orchestrator),
) -> dict[str, object]:
    traces = orchestrator.store.get_traces(trace_id)
    return {"trace_id": trace_id, "events": [t.model_dump(mode="json") for t in traces]}
