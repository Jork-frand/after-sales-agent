from datetime import date
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    llm_provider: str = "ollama"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_chat_model: str = "qwen2.5:7b-instruct-q4_K_M"
    ollama_embed_model: str = "bge-m3"

    embedding_provider: str = "ollama"
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = "bge-m3"

    openai_base_url: str = ""
    openai_api_key: str = ""
    openai_chat_model: str = "deepseek-chat"

    enable_dense: bool = True
    bm25_top_k: int = 20
    dense_top_k: int = 20
    final_top_k: int = 5
    rrf_k: int = 60
    dense_min_similarity: float = 0.55

    enable_tools: bool = True
    max_tool_steps: int = 4
    enable_rerank: bool = False
    rerank_top_n: int = 8
    rerank_max_chars: int = 320

    demo_today: date = date(2026, 12, 26)
    data_dir: Path = BASE_DIR / "data"
    docs_dir: Path = BASE_DIR / "data" / "docs"
    evalset_path: Path = BASE_DIR / "data" / "evalset.jsonl"
    trace_path: Path = BASE_DIR / "data" / "traces.jsonl"
    db_path: Path = BASE_DIR / "data" / "app.db"
    max_history_messages: int = 8
    llm_timeout_seconds: float = 180.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
