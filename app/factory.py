from __future__ import annotations

import logging
from dataclasses import dataclass

from app.agent.after_sales import AfterSalesAgent
from app.config import Settings
from app.db import Database
from app.llm import ChatClient, build_chat_client
from app.rag.embed import OllamaEmbeddingClient, OpenAIEmbeddingClient
from app.rag.ingest import load_chunks
from app.rag.rerank import LLMReranker
from app.rag.retrieve import Retriever
from app.tools import ToolRegistry, build_tool_registry
from app.trace import TraceStore

logger = logging.getLogger(__name__)


@dataclass
class AgentBundle:
    agent: AfterSalesAgent
    retriever: Retriever
    trace_store: TraceStore
    database: Database
    tools: ToolRegistry | None


def build_embedding_client(settings: Settings):
    provider = settings.embedding_provider.strip().lower()
    if provider == "ollama":
        return OllamaEmbeddingClient(
            base_url=settings.ollama_base_url,
            model=settings.ollama_embed_model,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    if provider == "openai":
        return OpenAIEmbeddingClient(
            base_url=settings.embedding_base_url,
            api_key=settings.embedding_api_key,
            model=settings.embedding_model,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    raise ValueError(f"Unsupported EMBEDDING_PROVIDER: {settings.embedding_provider!r}")


def build_agent(settings: Settings) -> AgentBundle:
    database = Database(settings.db_path)
    database.initialize(settings.demo_today)
    tools = (
        build_tool_registry(database, settings.demo_today)
        if settings.enable_tools
        else None
    )
    chunks = load_chunks(settings.docs_dir)
    embedder = None
    if settings.enable_dense:
        try:
            embedder = build_embedding_client(settings)
        except Exception as exc:  # noqa: BLE001 - degraded retrieval is better than no app
            logger.warning("Dense embedding client unavailable: %s", exc)

    chat_client: ChatClient | None = build_chat_client(settings)
    reranker = None
    if settings.enable_rerank and chat_client is not None:
        reranker = LLMReranker(
            chat_client,
            max_candidates=settings.rerank_top_n,
            max_chars=settings.rerank_max_chars,
        )

    retriever = Retriever(
        chunks=chunks,
        embedder=embedder,
        enable_dense=settings.enable_dense and embedder is not None,
        bm25_top_k=settings.bm25_top_k,
        dense_top_k=settings.dense_top_k,
        rrf_k=settings.rrf_k,
        dense_min_similarity=settings.dense_min_similarity,
        reranker=reranker,
        rerank_top_n=settings.rerank_top_n,
    )
    trace_store = TraceStore(settings.trace_path)
    agent = AfterSalesAgent(
        retriever=retriever,
        chat_client=chat_client,
        trace_store=trace_store,
        tools=tools,
        max_tool_steps=settings.max_tool_steps,
        final_top_k=settings.final_top_k,
        max_history_messages=settings.max_history_messages,
    )
    return AgentBundle(
        agent=agent,
        retriever=retriever,
        trace_store=trace_store,
        database=database,
        tools=tools,
    )
