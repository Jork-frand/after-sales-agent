from pathlib import Path

from app.rag.ingest import load_chunks

ROOT = Path(__file__).resolve().parents[1]


def test_load_chunks_has_all_docs():
    chunks = load_chunks(ROOT / "data" / "docs")
    doc_ids = {chunk.doc_id for chunk in chunks}
    assert len(doc_ids) == 25
    assert "return-policy" in doc_ids


def test_chunks_have_metadata_and_heading():
    chunks = load_chunks(ROOT / "data" / "docs")
    return_chunks = [chunk for chunk in chunks if chunk.doc_id == "return-policy"]
    assert return_chunks
    assert all(chunk.text.strip() for chunk in return_chunks)
    assert any("7" in chunk.text for chunk in return_chunks)
    assert all(chunk.section for chunk in return_chunks)
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
