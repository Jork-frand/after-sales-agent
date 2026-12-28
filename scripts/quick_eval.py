from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.factory import build_agent  # noqa: E402


def normalize(text: str) -> str:
    return re.sub(r"\s+", "", text.lower())


def strip_citations(text: str) -> str:
    """Do not let a citation marker such as [doc#DDP] satisfy a policy-point check."""
    return re.sub(r"\[[^\]]*#[^\]]*\]", "", text)


def load_cases(path: Path) -> list[dict]:
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cases.append(json.loads(line))
    return cases


def run_eval(settings: Settings, limit: int | None = None, output: Path | None = None) -> dict:
    bundle = build_agent(settings)
    cases = load_cases(settings.evalset_path)
    if limit is not None:
        cases = cases[:limit]

    details: list[dict] = []
    retrieval_hits = 0
    retrieval_top1_hits = 0
    answerable_count = 0
    refusal_correct = 0
    refusal_count = 0
    points_full = 0
    errors = 0
    latencies: list[float] = []
    prompt_tokens = 0
    completion_tokens = 0
    rerank_used_cases = 0
    rerank_error_cases = 0
    rerank_prompt_tokens = 0
    rerank_completion_tokens = 0
    rerank_latencies: list[float] = []

    for case in cases:
        case_id = case["id"]
        question = case["messages"][-1]["content"]
        expected = case["expected"]
        gold = expected.get("gold_doc_ids") or []
        should_refuse = bool(expected.get("should_refuse"))
        detail: dict = {
            "id": case_id,
            "question": question,
            "expected_should_refuse": should_refuse,
            "gold_doc_ids": gold,
            "required_policy_points": expected.get("required_policy_points") or [],
            "status": "ok",
        }
        try:
            response = bundle.agent.chat(f"eval-{case_id}", question)
            trace = bundle.trace_store.get(response.trace_id) or {}
            retrieval = trace.get("retrieval") or {}
            hit_docs = [hit.get("doc_id") for hit in retrieval.get("hits") or []]
            rerank = retrieval.get("rerank") or {}
            llm = trace.get("llm") or {}
            latency = float(trace.get("total_latency_ms") or 0.0)
            latencies.append(latency)
            prompt_tokens += int(llm.get("prompt_tokens") or 0)
            completion_tokens += int(llm.get("completion_tokens") or 0)
            if rerank.get("used"):
                rerank_used_cases += 1
            if rerank.get("error"):
                rerank_error_cases += 1
            rerank_prompt_tokens += int(rerank.get("prompt_tokens") or 0)
            rerank_completion_tokens += int(rerank.get("completion_tokens") or 0)
            if rerank.get("latency_ms") is not None:
                rerank_latencies.append(float(rerank["latency_ms"]))

            answer_norm = normalize(strip_citations(response.answer))
            missing_points = [
                point
                for point in detail["required_policy_points"]
                if normalize(str(point)) not in answer_norm
            ]

            if should_refuse:
                refusal_count += 1
                # The agent is responsible for the refusal flag; a caveat with a
                # valid policy citation is not a refusal.
                refused = bool(response.insufficient_evidence)
                if refused:
                    refusal_correct += 1
                detail["refused"] = refused
            else:
                answerable_count += 1
                retrieval_hit = any(doc_id in hit_docs for doc_id in gold)
                top1_hit = bool(hit_docs and hit_docs[0] in gold)
                if retrieval_hit:
                    retrieval_hits += 1
                if top1_hit:
                    retrieval_top1_hits += 1
                if not missing_points:
                    points_full += 1
                detail.update(
                    {
                        "retrieval_hit": retrieval_hit,
                        "retrieval_top1_hit": top1_hit,
                        "retrieval_docs": hit_docs,
                        "missing_policy_points": missing_points,
                        "insufficient_evidence": response.insufficient_evidence,
                    }
                )

            detail.update(
                {
                    "answer": response.answer,
                    "trace_id": response.trace_id,
                    "citation_doc_ids": [citation.doc_id for citation in response.citations],
                    "latency_ms": latency,
                    "prompt_tokens": int(llm.get("prompt_tokens") or 0),
                    "completion_tokens": int(llm.get("completion_tokens") or 0),
                    "llm_fallback": bool(llm.get("fallback")),
                    "llm_error": llm.get("error"),
                    "top_dense_score": retrieval.get("top_dense_score"),
                    "rerank_used": bool(rerank.get("used")),
                    "rerank_error": rerank.get("error"),
                    "rerank_latency_ms": rerank.get("latency_ms"),
                    "rerank_prompt_tokens": int(rerank.get("prompt_tokens") or 0),
                    "rerank_completion_tokens": int(rerank.get("completion_tokens") or 0),
                }
            )
        except Exception as exc:  # noqa: BLE001 - keep the batch running and report failures
            errors += 1
            detail["status"] = "error"
            detail["error"] = f"{type(exc).__name__}: {exc}"

        details.append(detail)

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": str(settings.evalset_path),
        "limit": limit,
        "provider": settings.llm_provider,
        "embedding_provider": settings.embedding_provider,
        "enable_tools": settings.enable_tools,
        "enable_rerank": settings.enable_rerank,
        "dense_enabled": bundle.retriever.dense_enabled,
        "dense_error": bundle.retriever.dense_error,
        "cases": len(cases),
        "errors": errors,
        "answerable_cases": answerable_count,
        "refusal_cases": refusal_count,
        "retrieval_hit_rate": round(retrieval_hits / answerable_count, 4) if answerable_count else None,
        "retrieval_top1_hit_rate": round(retrieval_top1_hits / answerable_count, 4)
        if answerable_count
        else None,
        "required_points_full_coverage_rate": round(points_full / answerable_count, 4)
        if answerable_count
        else None,
        "refusal_rate": round(refusal_correct / refusal_count, 4) if refusal_count else None,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
        "total_prompt_tokens": prompt_tokens,
        "total_completion_tokens": completion_tokens,
        "rerank_used_cases": rerank_used_cases,
        "rerank_error_cases": rerank_error_cases,
        "total_rerank_prompt_tokens": rerank_prompt_tokens,
        "total_rerank_completion_tokens": rerank_completion_tokens,
        "avg_rerank_latency_ms": round(sum(rerank_latencies) / len(rerank_latencies), 2)
        if rerank_latencies
        else None,
    }
    report = {"summary": summary, "details": details}

    if output is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output = ROOT / "data" / "eval_reports" / f"{stamp}.json"
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nReport written to: {output}")
    return report


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Run the Week 1 policy RAG evaluation.")
    parser.add_argument("--limit", type=int, default=None, help="Only run the first N cases.")
    parser.add_argument("--no-llm", action="store_true", help="Use the extractive fallback.")
    parser.add_argument("--no-dense", action="store_true", help="Disable dense retrieval.")
    parser.add_argument("--no-tools", action="store_true", help="Run the policy-only baseline path.")
    parser.add_argument("--rerank", action="store_true", help="Enable LLM listwise rerank.")
    parser.add_argument("--output", type=Path, default=None, help="Report output path.")
    args = parser.parse_args()

    settings = Settings()
    updates: dict = {}
    if args.no_llm:
        updates["llm_provider"] = "none"
    if args.no_dense:
        updates["enable_dense"] = False
    if args.no_tools:
        updates["enable_tools"] = False
    if args.rerank:
        updates["enable_rerank"] = True
    if updates:
        settings = settings.model_copy(update=updates)

    run_eval(settings, limit=args.limit, output=args.output)


if __name__ == "__main__":
    main()
