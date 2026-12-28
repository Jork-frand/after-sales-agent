from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

RERANK_SYSTEM_PROMPT = (
    "你是检索结果重排器，只负责排序，不回答问题。"
    "根据用户问题，把候选资料按“能直接、准确回答问题的程度”从高到低排序；"
    "优先选择最具体、最直接给出答案的资料。"
    "只输出 JSON，不要解释。"
)


@dataclass
class RerankOutcome:
    order: list[int] = field(default_factory=list)
    used: bool = False
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = None


def _extract_json_payload(text: str):
    stripped = text.strip()
    fenced = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
    fenced = re.sub(r"\s*```$", "", fenced)
    candidates = [fenced, stripped]
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    for pattern in (r"\{[^{}]*\}", r"\[[^\[\]]*\]"):
        for match in re.finditer(pattern, text, flags=re.DOTALL):
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                continue
    return None


def _extract_ranking_values(payload) -> list | None:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("ranking", "order", "indices", "rank"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
    return None


def _parse_ranking(text: str, count: int) -> tuple[list[int], str | None]:
    payload = _extract_json_payload(text)
    values = _extract_ranking_values(payload)
    if values is None:
        return list(range(count)), "reranker JSON parse failed: no ranking list found"

    order: list[int] = []
    for value in values:
        if isinstance(value, bool):
            continue
        try:
            number = int(value)
        except (TypeError, ValueError):
            continue
        if 1 <= number <= count and (number - 1) not in order:
            order.append(number - 1)
    if not order:
        return list(range(count)), "reranker JSON parse failed: no valid candidate numbers"

    for index in range(count):
        if index not in order:
            order.append(index)
    return order, None


class LLMReranker:
    def __init__(
        self,
        chat_client,
        max_candidates: int = 8,
        max_chars: int = 320,
    ) -> None:
        self.chat_client = chat_client
        self.max_candidates = max_candidates
        self.max_chars = max_chars

    def rerank(self, query: str, candidates: list[dict]) -> RerankOutcome:
        candidates = candidates[: self.max_candidates]
        count = len(candidates)
        original = list(range(count))
        if count <= 1:
            return RerankOutcome(order=original, used=False)

        lines = []
        for index, candidate in enumerate(candidates, start=1):
            title = str(candidate.get("title") or "").strip()
            section = str(candidate.get("section") or "").strip()
            text = " ".join(str(candidate.get("text") or "").split())[: self.max_chars]
            lines.append(f"[{index}] 文档：{title} | 章节：{section}\n{text}")

        prompt = (
            "请根据用户问题对候选资料排序。输出格式示例：{\"ranking\": [3, 1, 2]}；"
            "必须包含所有候选编号，每个编号只出现一次，编号从 1 开始。\n\n"
            f"用户问题：{query}\n\n候选资料：\n" + "\n\n".join(lines)
        )
        messages = [
            {"role": "system", "content": RERANK_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]

        started = time.perf_counter()
        try:
            result = self.chat_client.chat(
                messages, temperature=0.0, max_tokens=160
            )
        except Exception as exc:  # noqa: BLE001 - rerank failure must be non-fatal
            return RerankOutcome(
                order=original,
                used=False,
                latency_ms=(time.perf_counter() - started) * 1000,
                error=f"{type(exc).__name__}: {exc}",
            )
        latency_ms = (time.perf_counter() - started) * 1000
        content = (result.content or "").strip()
        if not content:
            return RerankOutcome(
                order=original,
                used=False,
                latency_ms=latency_ms,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                error="reranker returned empty content",
            )

        order, error = _parse_ranking(content, count)
        return RerankOutcome(
            order=order,
            used=error is None,
            latency_ms=latency_ms,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            error=error,
        )
