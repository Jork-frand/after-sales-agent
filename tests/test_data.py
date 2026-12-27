import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_policy_docs_exist():
    docs = sorted((ROOT / "data" / "docs").glob("*.md"))
    assert len(docs) == 25
    text = docs[0].read_text(encoding="utf-8")
    assert text.startswith("---")
    assert "doc_id:" in text


def test_evalset_has_30_cases():
    path = ROOT / "data" / "evalset.jsonl"
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 30
    cases = [json.loads(line) for line in lines]
    assert all("messages" in case and "expected" in case for case in cases)
    answerable = [case for case in cases if case["expected"]["gold_doc_ids"]]
    refusals = [case for case in cases if case["expected"]["should_refuse"]]
    assert len(answerable) == 25
    assert len(refusals) == 5
