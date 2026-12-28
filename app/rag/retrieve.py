from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

import numpy as np
from rank_bm25 import BM25Okapi

from app.models import Chunk
from app.rag.embed import EmbeddingClient

logger = logging.getLogger(__name__)

STOPWORDS = {
    "的", "了", "吗", "呢", "啊", "呀", "吧", "和", "与", "及", "或", "在", "是", "有",
    "我", "你", "他", "她", "它", "我们", "你们", "他们", "这", "那", "这个", "那个",
    "这些", "那些", "请问", "一下", "可以", "能", "能否", "是否", "需要", "什么",
    "怎么", "怎样", "如何", "为什么", "多少", "多久", "哪里", "哪个", "谁", "时候",
    "如果", "但是", "因为", "所以", "以及", "其中", "进行", "对于", "关于", "一个",
    "一件", "一些", "还是", "或者", "然后", "已经", "没有", "不", "也", "都", "就",
    "再", "又", "很", "更", "最", "被", "把", "给", "让", "用", "到", "从", "向",
    "对", "后", "前", "里", "中", "上", "下", "内", "外", "时", "的话", "得", "地",
    "着", "过",
}


_CN_RUN = re.compile(r"[\u4e00-\u9fff]+")
_ALNUM = re.compile(r"[a-z0-9]+")
_MULTI_STOPWORDS = sorted((word for word in STOPWORDS if len(word) > 1), key=len, reverse=True)


def tokenize(text: str) -> list[str]:
    """A dependency-free Chinese tokenizer: stopword-trimmed unigrams + bigrams.

    No jieba/snowball dependency is required. Bigrams preserve enough word order
    to make BM25 useful on short Chinese policy questions.
    """
    text = text.lower()
    for stopword in _MULTI_STOPWORDS:
        text = text.replace(stopword, " ")

    tokens = [token for token in _ALNUM.findall(text) if token not in STOPWORDS]
    for run in _CN_RUN.findall(text):
        tokens.extend(char for char in run if char not in STOPWORDS)
        tokens.extend(run[index : index + 2] for index in range(len(run) - 1))
    return tokens


@dataclass
class SearchHit:
    chunk: Chunk
    score: float = 0.0
    bm25_score: float | None = None
    dense_score: float | None = None


@dataclass
class RetrievalResult:
    hits: list[SearchHit] = field(default_factory=list)
    insufficient_evidence: bool = False
    top_dense_score: float | None = None
    query_tokens: list[str] = field(default_factory=list)
    rerank: dict | None = None


class BM25Index:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.tokenized = [
            tokenize(f"{chunk.title} {chunk.section} {chunk.text}") for chunk in chunks
        ]
        self.bm25 = BM25Okapi(self.tokenized) if self.tokenized else None

    def search(self, query_tokens: list[str], top_k: int) -> list[tuple[int, float]]:
        if not query_tokens or self.bm25 is None:
            return []
        scores = self.bm25.get_scores(query_tokens)
        order = np.argsort(scores)[::-1][:top_k]
        return [(int(index), float(scores[index])) for index in order if scores[index] > 0]


class DenseIndex:
    def __init__(self, chunks: list[Chunk], embedder: EmbeddingClient) -> None:
        self.chunks = chunks
        self.embedder = embedder
        texts = [f"{chunk.title} {chunk.section} {chunk.text}" for chunk in chunks]
        vectors = embedder.embed(texts)
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
            raise ValueError("Embedding matrix shape does not match chunk count")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        self.matrix = matrix / np.clip(norms, 1e-8, None)

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        vectors = self.embedder.embed([query])
        if not vectors:
            return []
        query_vector = np.asarray(vectors[0], dtype=np.float32)
        norm = np.linalg.norm(query_vector)
        if norm == 0:
            return []
        query_vector = query_vector / norm
        scores = self.matrix @ query_vector
        order = np.argsort(scores)[::-1][:top_k]
        return [(int(index), float(scores[index])) for index in order]


class Retriever:
    def __init__(
        self,
        chunks: list[Chunk],
        embedder: EmbeddingClient | None = None,
        enable_dense: bool = False,
        bm25_top_k: int = 20,
        dense_top_k: int = 20,
        rrf_k: int = 60,
        dense_min_similarity: float = 0.35,
        lexical_min_overlap: float = 0.2,
        reranker=None,
        rerank_top_n: int = 8,
    ) -> None:
        self.chunks = chunks
        self.bm25_top_k = bm25_top_k
        self.dense_top_k = dense_top_k
        self.rrf_k = rrf_k
        self.dense_min_similarity = dense_min_similarity
        self.lexical_min_overlap = lexical_min_overlap
        self.reranker = reranker
        self.rerank_top_n = rerank_top_n
        self.bm25 = BM25Index(chunks)
        self.dense: DenseIndex | None = None
        self.dense_error: str | None = None

        if enable_dense and embedder is not None:
            try:
                self.dense = DenseIndex(chunks, embedder)
            except Exception as exc:  # noqa: BLE001 - startup must degrade gracefully
                self.dense_error = f"{type(exc).__name__}: {exc}"
                logger.warning("Dense retrieval disabled: %s", self.dense_error)

    @property
    def dense_enabled(self) -> bool:
        return self.dense is not None

    def _lexical_overlap(self, query_tokens: list[str], top_index: int) -> float:
        query_set = set(query_tokens)
        if not query_set:
            return 0.0
        doc_tokens = set(self.bm25.tokenized[top_index])
        return len(query_set & doc_tokens) / len(query_set)

    def search(self, query: str, top_k: int = 5) -> RetrievalResult:
        query_tokens = tokenize(query)
        if not query_tokens:
            return RetrievalResult(insufficient_evidence=True, query_tokens=[])

        bm25_results = self.bm25.search(query_tokens, self.bm25_top_k)
        dense_results = self.dense.search(query, self.dense_top_k) if self.dense else []
        top_dense_score = dense_results[0][1] if dense_results else None

        if self.dense is not None:
            insufficient = top_dense_score is None or top_dense_score < self.dense_min_similarity
        else:
            insufficient = not bm25_results
            if bm25_results:
                insufficient = (
                    self._lexical_overlap(query_tokens, bm25_results[0][0])
                    < self.lexical_min_overlap
                )

        rrf_scores: dict[int, float] = {}
        bm25_scores: dict[int, float] = {}
        dense_scores: dict[int, float] = {}

        for rank, (index, score) in enumerate(bm25_results, start=1):
            rrf_scores[index] = rrf_scores.get(index, 0.0) + 1.0 / (self.rrf_k + rank)
            bm25_scores[index] = score
        for rank, (index, score) in enumerate(dense_results, start=1):
            rrf_scores[index] = rrf_scores.get(index, 0.0) + 1.0 / (self.rrf_k + rank)
            dense_scores[index] = score

        ordered = sorted(
            rrf_scores.items(),
            key=lambda item: (
                -item[1],
                -(dense_scores.get(item[0], 0.0)),
                -(bm25_scores.get(item[0], 0.0)),
            ),
        )
        ordered_hits = [
            SearchHit(
                chunk=self.chunks[index],
                score=float(score),
                bm25_score=bm25_scores.get(index),
                dense_score=dense_scores.get(index),
            )
            for index, score in ordered
        ]

        rerank_info: dict | None = None
        if self.reranker is not None and len(ordered_hits) > 1 and not insufficient:
            candidate_hits = ordered_hits[: self.rerank_top_n]
            candidates = [
                {
                    "title": hit.chunk.title,
                    "section": hit.chunk.section,
                    "text": hit.chunk.text,
                }
                for hit in candidate_hits
            ]
            try:
                outcome = self.reranker.rerank(query, candidates)
                order = [
                    int(index)
                    for index in (getattr(outcome, "order", None) or [])
                    if isinstance(index, int)
                    and 0 <= index < len(candidate_hits)
                ]
                deduped: list[int] = []
                for index in order:
                    if index not in deduped:
                        deduped.append(index)
                deduped.extend(
                    index for index in range(len(candidate_hits)) if index not in deduped
                )
                used = bool(getattr(outcome, "used", False)) and bool(deduped)
                rerank_info = {
                    "used": used,
                    "error": getattr(outcome, "error", None),
                    "latency_ms": float(getattr(outcome, "latency_ms", 0.0) or 0.0),
                    "prompt_tokens": int(getattr(outcome, "prompt_tokens", 0) or 0),
                    "completion_tokens": int(
                        getattr(outcome, "completion_tokens", 0) or 0
                    ),
                    "candidate_count": len(candidate_hits),
                    "order": deduped,
                }
                if used:
                    reordered = [candidate_hits[index] for index in deduped]
                    ordered_hits = reordered + ordered_hits[len(candidate_hits) :]
            except Exception as exc:  # noqa: BLE001 - rerank failure must be non-fatal
                rerank_info = {
                    "used": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "latency_ms": 0.0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "candidate_count": len(candidate_hits),
                    "order": list(range(len(candidate_hits))),
                }
                logger.warning("Rerank failed, keeping RRF order: %s", rerank_info["error"])

        hits = ordered_hits[:top_k]
        return RetrievalResult(
            hits=hits,
            insufficient_evidence=insufficient,
            top_dense_score=top_dense_score,
            query_tokens=query_tokens,
            rerank=rerank_info,
        )
