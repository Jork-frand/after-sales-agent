from pathlib import Path

from app.llm import LLMResult
from app.rag.ingest import load_chunks
from app.rag.rerank import LLMReranker, RerankOutcome
from app.rag.retrieve import Retriever

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = [
    {"title": "退货政策", "section": "退货期限", "text": "普通商品签收后 7 天内可退。"},
    {"title": "退款政策", "section": "退款时间", "text": "检查通过后 3–7 个工作日退款。"},
    {"title": "物流时效", "section": "运输时效", "text": "国际物流通常 7–15 个工作日。"},
]


class FakeChat:
    def __init__(self, content="", exc=None):
        self.content = content
        self.exc = exc
        self.calls = []

    def chat(self, messages, temperature=0.0, max_tokens=None):
        self.calls.append(messages)
        if self.exc is not None:
            raise self.exc
        return LLMResult(
            content=self.content,
            prompt_tokens=123,
            completion_tokens=12,
            model="fake",
            provider="fake",
            latency_ms=42,
        )


def test_valid_ranking_is_mapped_to_zero_based_order():
    chat = FakeChat('```json\n{"ranking": [3, 1, 2]}\n```')
    outcome = LLMReranker(chat).rerank("问题", CANDIDATES)
    assert outcome.used is True
    assert outcome.order == [2, 0, 1]
    assert outcome.error is None
    assert outcome.prompt_tokens == 123
    assert outcome.completion_tokens == 12
    assert outcome.latency_ms >= 0


def test_prompt_contains_question_and_numbered_candidates():
    chat = FakeChat('{"ranking": [1, 2, 3]}')
    LLMReranker(chat).rerank("退货的运费谁承担？", CANDIDATES)
    prompt = chat.calls[0][-1]["content"]
    assert "退货的运费谁承担？" in prompt
    assert "[1]" in prompt and "[2]" in prompt and "[3]" in prompt
    assert "退货政策" in prompt


def test_partial_ranking_appends_missing_candidates():
    outcome = LLMReranker(FakeChat('{"ranking": [2]}')).rerank("问题", CANDIDATES)
    assert outcome.used is True
    assert outcome.order == [1, 0, 2]


def test_bare_list_and_duplicate_numbers_are_tolerated():
    outcome = LLMReranker(FakeChat("[3, 3, 1]")).rerank("问题", CANDIDATES)
    assert outcome.used is True
    assert outcome.order == [2, 0, 1]


def test_malformed_output_falls_back_to_original_order():
    outcome = LLMReranker(FakeChat("我不确定，大概第一个吧")).rerank("问题", CANDIDATES)
    assert outcome.used is False
    assert outcome.order == [0, 1, 2]
    assert outcome.error


def test_exception_falls_back_without_crashing():
    outcome = LLMReranker(FakeChat(exc=RuntimeError("ollama down"))).rerank(
        "问题", CANDIDATES
    )
    assert outcome.used is False
    assert outcome.order == [0, 1, 2]
    assert "ollama down" in (outcome.error or "")


def test_retriever_applies_reranker_to_top_n_and_records_metadata():
    chunks = load_chunks(ROOT / "data" / "docs")
    query = "普通商品签收后多久可以无理由退货？"
    baseline = Retriever(chunks, enable_dense=False)

    class ReverseReranker:
        def __init__(self):
            self.calls = 0

        def rerank(self, query, candidates):
            self.calls += 1
            return RerankOutcome(
                order=list(reversed(range(len(candidates)))),
                used=True,
                latency_ms=5.5,
                prompt_tokens=20,
                completion_tokens=5,
                error=None,
            )

    reranker = ReverseReranker()
    reranked = Retriever(
        chunks, enable_dense=False, reranker=reranker, rerank_top_n=5
    )
    base = baseline.search(query, top_k=5)
    result = reranked.search(query, top_k=5)
    assert reranker.calls == 1
    assert result.rerank is not None
    assert result.rerank["used"] is True
    assert result.rerank["candidate_count"] == 5
    assert result.rerank["prompt_tokens"] == 20
    assert [hit.chunk.chunk_id for hit in result.hits] == list(
        reversed([hit.chunk.chunk_id for hit in base.hits[:5]])
    )


def test_retriever_keeps_rrf_order_when_reranker_fails():
    chunks = load_chunks(ROOT / "data" / "docs")
    query = "普通商品签收后多久可以无理由退货？"
    baseline = Retriever(chunks, enable_dense=False)

    class BoomReranker:
        def rerank(self, query, candidates):
            raise RuntimeError("reranker exploded")

    result = Retriever(
        chunks, enable_dense=False, reranker=BoomReranker(), rerank_top_n=5
    ).search(query, top_k=5)
    base = baseline.search(query, top_k=5)
    assert [hit.chunk.chunk_id for hit in result.hits] == [
        hit.chunk.chunk_id for hit in base.hits
    ]
    assert result.rerank is not None
    assert result.rerank["used"] is False
    assert "reranker exploded" in (result.rerank["error"] or "")
