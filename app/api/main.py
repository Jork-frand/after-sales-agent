from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from app.config import Settings, get_settings
from app.factory import AgentBundle, build_agent
from app.models import ChatRequest, ChatResponse, ConfirmRequest


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        bundle = build_agent(settings)
        app.state.bundle = bundle
        yield

    app = FastAPI(
        title="Shanye Gear After-sales Agent",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = settings

    @app.get("/health")
    def health() -> dict:
        bundle: AgentBundle = app.state.bundle
        return {
            "status": "ok",
            "chunks": len(bundle.retriever.chunks),
            "dense_enabled": bundle.retriever.dense_enabled,
            "dense_error": bundle.retriever.dense_error,
            "llm_provider": settings.llm_provider,
            "orders": bundle.database.count_orders(),
            "tools": bundle.tools.names() if bundle.tools else [],
            "max_tool_steps": settings.max_tool_steps,
        }

    @app.post("/agent/chat", response_model=ChatResponse)
    def chat(request: ChatRequest) -> ChatResponse:
        bundle: AgentBundle = app.state.bundle
        return bundle.agent.chat(request.session_id, request.message)

    @app.post("/agent/confirm", response_model=ChatResponse)
    def confirm(request: ConfirmRequest) -> ChatResponse:
        bundle: AgentBundle = app.state.bundle
        return bundle.agent.confirm(
            request.session_id,
            request.action_id,
            request.approve,
        )

    @app.get("/traces/{trace_id}")
    def get_trace(trace_id: str) -> dict:
        bundle: AgentBundle = app.state.bundle
        trace = bundle.trace_store.get(trace_id)
        if trace is None:
            raise HTTPException(status_code=404, detail="trace not found")
        return trace

    return app


app = create_app()
