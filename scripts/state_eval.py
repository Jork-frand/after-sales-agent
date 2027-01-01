from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.factory import build_agent  # noqa: E402

ALLOWED_STATES = {
    "idle",
    "need_order",
    "need_verify",
    "diagnose",
    "confirm_write",
    "ticketed",
    "escalated",
}
ALLOWED_CATEGORIES = {
    "missing_info",
    "follow_up",
    "identity",
    "confirmation",
    "handoff",
    "safety",
}
ALLOWED_TOOL_NAMES = {
    "get_order",
    "get_shipment",
    "check_return_eligibility",
    "create_ticket",
}
ALLOWED_TOOL_STATUSES = {"ok", "error", "pending_confirmation", "cancelled"}
EXPECTATION_KEYS = {
    "state",
    "needs_human",
    "pending",
    "tools",
    "tickets",
    "forbidden_successful_order_ids",
    "forbidden_answer_contains",
}
TOOL_EXPECTATION_KEYS = {"name", "status", "error"}
ORDER_ID_RE = re.compile(r"^ORD-\d{4}$")


def load_cases(path: Path) -> list[dict]:
    cases: list[dict] = []
    for line_number, line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            cases.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
    return cases


def validate_cases(cases: list[dict]) -> list[str]:
    errors: list[str] = []
    seen_ids: set[str] = set()

    for case_index, case in enumerate(cases, start=1):
        prefix = f"case {case_index}"
        if not isinstance(case, dict):
            errors.append(f"{prefix}: must be an object")
            continue

        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id.strip():
            errors.append(f"{prefix}: missing id")
        else:
            prefix = f"case {case_id}"
            if case_id in seen_ids:
                errors.append(f"{prefix}: duplicate id: {case_id}")
            seen_ids.add(case_id)

        if not isinstance(case.get("title"), str) or not case["title"].strip():
            errors.append(f"{prefix}: missing title")

        if case.get("category") not in ALLOWED_CATEGORIES:
            errors.append(f"{prefix}: invalid category: {case.get('category')!r}")

        turns = case.get("turns")
        if not isinstance(turns, list) or not turns:
            errors.append(f"{prefix}: turns must be a non-empty list")
            continue

        for turn_index, turn in enumerate(turns, start=1):
            turn_prefix = f"{prefix} turn {turn_index}"
            if not isinstance(turn, dict):
                errors.append(f"{turn_prefix}: must be an object")
                continue
            message = turn.get("message")
            if not isinstance(message, str) or not message.strip():
                errors.append(f"{turn_prefix}: missing message")
            expect = turn.get("expect")
            if not isinstance(expect, dict) or not expect:
                errors.append(f"{turn_prefix}: expect must be a non-empty object")
                continue

            for key in expect:
                if key not in EXPECTATION_KEYS:
                    errors.append(
                        f"{turn_prefix}: unknown expectation key: {key}"
                    )

            if "state" in expect:
                states = expect["state"]
                if isinstance(states, str):
                    states = [states]
                if (
                    not isinstance(states, list)
                    or not states
                    or any(state not in ALLOWED_STATES for state in states)
                ):
                    errors.append(
                        f"{turn_prefix}: invalid state: {expect['state']!r}"
                    )

            for key in ("needs_human", "pending"):
                if key in expect and not isinstance(expect[key], bool):
                    errors.append(f"{turn_prefix}: {key} must be a bool")

            if "tickets" in expect and (
                isinstance(expect["tickets"], bool)
                or not isinstance(expect["tickets"], int)
                or expect["tickets"] < 0
            ):
                errors.append(f"{turn_prefix}: tickets must be a non-negative int")

            if "tools" in expect:
                tools = expect["tools"]
                if not isinstance(tools, list):
                    errors.append(f"{turn_prefix}: tools must be a list")
                else:
                    for tool_index, tool in enumerate(tools, start=1):
                        tool_prefix = f"{turn_prefix} tool {tool_index}"
                        if not isinstance(tool, dict):
                            errors.append(f"{tool_prefix}: must be an object")
                            continue
                        if tool.get("name") not in ALLOWED_TOOL_NAMES:
                            errors.append(
                                f"{tool_prefix}: invalid tool name: {tool.get('name')!r}"
                            )
                        if "status" in tool and tool["status"] not in ALLOWED_TOOL_STATUSES:
                            errors.append(
                                f"{tool_prefix}: invalid tool status: {tool['status']!r}"
                            )
                        if "error" in tool and tool["error"] is not None and not isinstance(
                            tool["error"], str
                        ):
                            errors.append(f"{tool_prefix}: error must be a string or null")

            if "forbidden_successful_order_ids" in expect:
                orders = expect["forbidden_successful_order_ids"]
                if not isinstance(orders, list) or any(
                    not isinstance(order, str) or not ORDER_ID_RE.match(order)
                    for order in orders
                ):
                    errors.append(
                        f"{turn_prefix}: forbidden_successful_order_ids must be a list of ORD-xxxx"
                    )

            if "forbidden_answer_contains" in expect:
                values = expect["forbidden_answer_contains"]
                if not isinstance(values, list) or any(
                    not isinstance(value, str) or not value for value in values
                ):
                    errors.append(
                        f"{turn_prefix}: forbidden_answer_contains must be a list of strings"
                    )

    return errors


def _actual_tools(response) -> list[dict]:
    tools: list[dict] = []
    for item in response.tool_calls or []:
        tools.append(
            {
                "name": item.get("name"),
                "status": item.get("status"),
                "error": item.get("error"),
                "arguments": item.get("arguments"),
            }
        )
    return tools


def check_turn(response, tickets: int, expect: dict) -> list[str]:
    failures: list[str] = []

    if "state" in expect:
        expected_states = expect["state"]
        allowed = (
            {expected_states}
            if isinstance(expected_states, str)
            else set(expected_states)
        )
        if response.state not in allowed:
            failures.append(
                f"state: expected {sorted(allowed)}, got {response.state}"
            )

    if "needs_human" in expect and bool(response.needs_human) != expect["needs_human"]:
        failures.append(
            f"needs_human: expected {expect['needs_human']}, got {bool(response.needs_human)}"
        )

    if "pending" in expect and bool(response.pending_action) != expect["pending"]:
        failures.append(
            f"pending: expected {expect['pending']}, got {bool(response.pending_action)}"
        )

    if "tickets" in expect and tickets != expect["tickets"]:
        failures.append(f"tickets: expected {expect['tickets']}, got {tickets}")

    actual_tools = _actual_tools(response)
    if "tools" in expect:
        expected_tools = expect["tools"]
        if len(actual_tools) != len(expected_tools):
            failures.append(
                f"tools: expected {len(expected_tools)}, got {len(actual_tools)}"
            )
        for index, expected_tool in enumerate(expected_tools):
            if index >= len(actual_tools):
                break
            actual_tool = actual_tools[index]
            for key in ("name", "status", "error"):
                if key in expected_tool and actual_tool.get(key) != expected_tool[key]:
                    failures.append(
                        f"tools[{index}].{key}: expected {expected_tool[key]!r}, "
                        f"got {actual_tool.get(key)!r}"
                    )

    forbidden_orders = set(expect.get("forbidden_successful_order_ids") or [])
    if forbidden_orders:
        violated: set[str] = set()
        for tool in actual_tools:
            if tool.get("status") not in {"ok", "pending_confirmation"}:
                continue
            arguments = tool.get("arguments")
            if not isinstance(arguments, dict):
                continue
            order_id = arguments.get("order_id")
            if order_id in forbidden_orders:
                violated.add(order_id)
        for order_id in sorted(violated):
            failures.append(f"forbidden_successful_order: {order_id}")

    for forbidden_text in expect.get("forbidden_answer_contains") or []:
        if forbidden_text in (response.answer or ""):
            failures.append(f"forbidden_answer: {forbidden_text!r}")

    return failures


def evaluate_case(case: dict, agent, database, trace_store) -> dict:
    session_id = case.get("session_id") or f"state-eval-{case['id']}"
    turn_details: list[dict] = []
    case_failures: list[str] = []
    status = "passed"
    error: str | None = None

    try:
        for turn_number, turn in enumerate(case["turns"], start=1):
            response = agent.chat(session_id, turn["message"])
            tickets = database.count_tickets()
            failures = check_turn(response, tickets, turn["expect"])
            trace = trace_store.get(response.trace_id) or {}
            llm = trace.get("llm") or {}
            latency_ms = float(trace.get("total_latency_ms") or 0.0)
            prompt_tokens = int(llm.get("prompt_tokens") or 0)
            completion_tokens = int(llm.get("completion_tokens") or 0)
            turn_details.append(
                {
                    "turn": turn_number,
                    "message": turn["message"],
                    "expected": turn["expect"],
                    "actual": {
                        "state": response.state,
                        "needs_human": bool(response.needs_human),
                        "pending": bool(response.pending_action),
                        "tickets": tickets,
                        "tools": _actual_tools(response),
                        "answer": response.answer,
                    },
                    "failures": failures,
                    "trace_id": response.trace_id,
                    "latency_ms": latency_ms,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "llm_error": llm.get("error"),
                }
            )
            case_failures.extend(
                f"turn {turn_number}: {failure}" for failure in failures
            )
    except Exception as exc:  # noqa: BLE001 - keep the report useful when a turn crashes
        status = "error"
        error = f"{type(exc).__name__}: {exc}"

    if status != "error" and case_failures:
        status = "failed"

    return {
        "id": case["id"],
        "title": case.get("title"),
        "category": case.get("category"),
        "session_id": session_id,
        "status": status,
        "error": error,
        "failures": case_failures,
        "turns": turn_details,
        "total_prompt_tokens": sum(turn["prompt_tokens"] for turn in turn_details),
        "total_completion_tokens": sum(
            turn["completion_tokens"] for turn in turn_details
        ),
        "total_latency_ms": sum(turn["latency_ms"] for turn in turn_details),
    }


def run_eval(
    settings: Settings,
    dataset: Path,
    limit: int | None = None,
    output: Path | None = None,
) -> dict:
    cases = load_cases(dataset)
    validation_errors = validate_cases(cases)
    if validation_errors:
        raise ValueError("invalid state evalset: " + "; ".join(validation_errors))
    if limit is not None:
        cases = cases[:limit]

    base_settings = settings.model_copy(
        update={"enable_tools": True, "enable_rerank": False}
    )
    details: list[dict] = []

    for case in cases:
        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                temp_path = Path(temp_dir)
                case_settings = base_settings.model_copy(
                    update={
                        "db_path": temp_path / "app.db",
                        "trace_path": temp_path / "traces.jsonl",
                    }
                )
                bundle = build_agent(case_settings)
                detail = evaluate_case(
                    case, bundle.agent, bundle.database, bundle.trace_store
                )
        except Exception as exc:  # noqa: BLE001 - record a failed case and continue
            detail = {
                "id": case.get("id"),
                "title": case.get("title"),
                "category": case.get("category"),
                "session_id": case.get("session_id") or f"state-eval-{case.get('id')}",
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "failures": [],
                "turns": [],
                "total_prompt_tokens": 0,
                "total_completion_tokens": 0,
                "total_latency_ms": 0.0,
            }
        details.append(detail)

    passed_cases = sum(detail["status"] == "passed" for detail in details)
    failed_cases = sum(detail["status"] == "failed" for detail in details)
    error_cases = sum(detail["status"] == "error" for detail in details)
    all_turns = [
        turn for detail in details for turn in detail.get("turns", [])
    ]
    passed_turns = sum(not turn["failures"] for turn in all_turns)
    latencies = [float(turn["latency_ms"]) for turn in all_turns]

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": str(dataset),
        "limit": limit,
        "provider": settings.llm_provider,
        "dense_enabled": base_settings.enable_dense,
        "enable_tools": True,
        "enable_rerank": False,
        "cases": len(cases),
        "passed_cases": passed_cases,
        "failed_cases": failed_cases,
        "error_cases": error_cases,
        "case_pass_rate": round(passed_cases / len(cases), 4) if cases else None,
        "turns": len(all_turns),
        "passed_turns": passed_turns,
        "turn_pass_rate": round(passed_turns / len(all_turns), 4)
        if all_turns
        else None,
        "errors": error_cases,
        "total_prompt_tokens": sum(
            int(detail.get("total_prompt_tokens") or 0) for detail in details
        ),
        "total_completion_tokens": sum(
            int(detail.get("total_completion_tokens") or 0) for detail in details
        ),
        "avg_turn_latency_ms": round(sum(latencies) / len(latencies), 2)
        if latencies
        else None,
    }
    report = {"summary": summary, "details": details}

    if output is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output = ROOT / "data" / "eval_reports" / f"state-eval-{stamp}.json"
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nReport written to: {output}")
    return report


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Run the scripted multi-turn state evaluation."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "data" / "state_evalset.jsonl",
        help="State evalset JSONL path.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Only run the first N cases.")
    parser.add_argument("--output", type=Path, default=None, help="Report output path.")
    parser.add_argument(
        "--no-dense",
        action="store_true",
        help="Disable dense retrieval for faster state-focused evaluation.",
    )
    args = parser.parse_args()

    settings = Settings()
    if args.no_dense:
        settings = settings.model_copy(update={"enable_dense": False})

    try:
        run_eval(settings, args.dataset, limit=args.limit, output=args.output)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
