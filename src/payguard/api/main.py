from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from payguard.api.dependencies import AppContainer, build_container
from payguard.api.routes_auth import router as auth_router
from payguard.api.routes_disputes import router as disputes_router
from payguard.api.routes_ops import router as ops_router
from payguard.api.routes_payments import router as payments_router
from payguard.config import Settings
from payguard.copilot.llm_client import LLMClient
from payguard.domain.exceptions import PayGuardError
from payguard.routing.psp_simulator import PSPProvider


def create_app(
    settings: Settings | None = None,
    *,
    llm_client: LLMClient | None = None,
    providers: list[PSPProvider] | None = None,
) -> FastAPI:
    """Create configured PayGuard AI FastAPI application."""
    container: AppContainer = build_container(
        settings=settings,
        llm_client=llm_client,
        providers=providers,
    )

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            container.store.close()

    app = FastAPI(
        title="PayGuard AI",
        version="0.1.0",
        description="Audit-safe payment ledger, real-time risk & bandit router, and grounded Gemini copilot.",
        lifespan=lifespan,
    )
    app.state.container = container

    @app.exception_handler(PayGuardError)
    async def handle_domain_error(_request: Request, exc: PayGuardError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.http_status,
            content={"error_code": exc.code, "detail": str(exc)},
        )

    app.include_router(ops_router)
    app.include_router(auth_router)
    app.include_router(payments_router)
    app.include_router(disputes_router)
    return app


app = create_app()
