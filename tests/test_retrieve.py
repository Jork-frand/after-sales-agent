from pathlib import Path

from app.rag.ingest import load_chunks
from app.rag.retrieve import Retriever

ROOT = Path(__file__).resolve().parents[1]


class FakeEmbedder:
    def embed(self, texts):
        vectors = []
        for text in texts:
            if "退货" in text or "退" in text:
                vectors.append([1.0, 0.0])
            else:
                vectors.append([0.0, 1.0])
        return vectors


def test_bm25_finds_return_policy():
    retriever = Retriever(load_chunks(ROOT / "data" / "docs"), enable_dense=False)
    result = retriever.search("普通商品签收后多久可以无理由退货？", top_k=5)
    assert not result.insufficient_evidence
    assert "return-policy" in [hit.chunk.doc_id for hit in result.hits]


def test_out_of_scope_is_insufficient():
    retriever = Retriever(load_chunks(ROOT / "data" / "docs"), enable_dense=False)
    result = retriever.search("火星移民需要什么签证？", top_k=5)
    assert result.insufficient_evidence


def test_dense_branch_participates_with_fake_embedder():
    retriever = Retriever(
        load_chunks(ROOT / "data" / "docs"),
        embedder=FakeEmbedder(),
        enable_dense=True,
    )
    assert retriever.dense_enabled
    result = retriever.search("退货政策", top_k=5)
    assert result.hits
    assert result.top_dense_score is not None
