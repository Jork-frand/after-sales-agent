from __future__ import annotations

from typing import Protocol

import httpx


class EmbeddingClient(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OllamaEmbeddingClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_seconds: float = 120.0,
        batch_size: int = 32,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.batch_size = batch_size

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        with httpx.Client(timeout=self.timeout_seconds) as client:
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                response = client.post(
                    f"{self.base_url}/api/embed",
                    json={"model": self.model, "input": batch},
                )
                response.raise_for_status()
                payload = response.json()
                embeddings = payload.get("embeddings")
                if not isinstance(embeddings, list) or len(embeddings) != len(batch):
                    raise ValueError(
                        f"Ollama embedding response is malformed: expected {len(batch)} vectors"
                    )
                vectors.extend(embeddings)
        return vectors


class OpenAIEmbeddingClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 120.0,
        batch_size: int = 32,
    ) -> None:
        if not base_url:
            raise ValueError("EMBEDDING_BASE_URL is required for the openai embedding provider")
        if not api_key:
            raise ValueError("EMBEDDING_API_KEY is required for the openai embedding provider")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.batch_size = batch_size

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        headers = {"Authorization": f"Bearer {self.api_key}"}
        with httpx.Client(timeout=self.timeout_seconds) as client:
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                response = client.post(
                    f"{self.base_url}/embeddings",
                    headers=headers,
                    json={"model": self.model, "input": batch},
                )
                response.raise_for_status()
                payload = response.json()
                items = payload.get("data")
                if not isinstance(items, list) or len(items) != len(batch):
                    raise ValueError(
                        f"OpenAI embedding response is malformed: expected {len(batch)} vectors"
                    )
                items = sorted(items, key=lambda item: int(item.get("index", 0)))
                vectors.extend(item["embedding"] for item in items)
        return vectors
