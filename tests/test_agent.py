from pathlib import Path

from app.agent.loop import BaselineAgent
from app.llm import LLMResult
from app.rag.ingest import load_chunks
from app.rag.retrieve import Retriever
from app.trace import TraceStore

ROOT = Path(__file__).resolve().parents[1]


class FakeChatClient:
    def __init__(self, content="普通商品签收后 7 个自然日内可以申请无理由退货 [return-policy#退货期限]。"):
        self.content = content

    def chat(self, messages, temperature=0.0, max_tokens=None):
        return LLMResult(
            content=self.content,
            prompt_tokens=100,
            completion_tokens=20,
            model="fake",
            provider="fake",
            latency_ms=5,
        )


def test_agent_returns_citation_with_fake_llm(tmp_path):
    chunks = load_chunks(ROOT / "data" / "docs")
    retriever = Retriever(chunks, enable_dense=False)
    trace_store = TraceStore(tmp_path / "traces.jsonl")
    agent = BaselineAgent(
        retriever=retriever,
        chat_client=FakeChatClient(),
        trace_store=trace_store,
    )
    response = agent.chat("s1", "普通商品签收后多久可以无理由退货？")
    assert "7" in response.answer
    assert response.citations
    assert "return-policy" in [citation.doc_id for citation in response.citations]
    assert response.trace_id
    assert trace_store.get(response.trace_id)["answer"] == response.answer


def test_agent_refuses_out_of_scope(tmp_path):
    chunks = load_chunks(ROOT / "data" / "docs")
    retriever = Retriever(chunks, enable_dense=False)
    agent = BaselineAgent(retriever, None, TraceStore(tmp_path / "traces.jsonl"))
    response = agent.chat("s2", "火星移民需要什么签证？")
    assert response.insufficient_evidence
    assert response.needs_human
    assert not response.citations


def test_caveat_with_valid_citation_is_not_a_refusal(tmp_path):
    chunks = load_chunks(ROOT / "data" / "docs")
    retriever = Retriever(chunks, enable_dense=False)
    client = FakeChatClient(
        "根据现有资料无法确认具体情况，但商品有质量问题通常可在签收后 15 天内申请 "
        "[return-policy#退货期限]。"
    )
    agent = BaselineAgent(retriever, client, TraceStore(tmp_path / "traces.jsonl"))
    response = agent.chat("s3", "普通商品签收后多久可以无理由退货？")
    assert not response.insufficient_evidence
    assert "return-policy" in [citation.doc_id for citation in response.citations]


def test_numeric_citation_label_does_not_count_as_evidence(tmp_path):
    chunks = load_chunks(ROOT / "data" / "docs")
    retriever = Retriever(chunks, enable_dense=False)
    client = FakeChatClient("根据现有资料无法确认 [2#退货期限]。")
    agent = BaselineAgent(retriever, client, TraceStore(tmp_path / "traces.jsonl"))
    response = agent.chat("s4", "普通商品签收后多久可以无理由退货？")
    assert response.insufficient_evidence
    assert response.needs_human
    assert not response.citations


def test_doc_id_prefix_in_citation_is_normalized(tmp_path):
    chunks = load_chunks(ROOT / "data" / "docs")
    retriever = Retriever(chunks, enable_dense=False)
    client = FakeChatClient(
        "普通商品签收后 7 个自然日内可以申请无理由退货 [doc_id：return-policy#退货期限]。"
    )
    agent = BaselineAgent(retriever, client, TraceStore(tmp_path / "traces.jsonl"))
    response = agent.chat("s5", "普通商品签收后多久可以无理由退货？")
    assert [citation.doc_id for citation in response.citations] == ["return-policy"]
