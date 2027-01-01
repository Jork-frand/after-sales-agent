import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import state_eval  # noqa: E402


def response(state="idle", *, needs_human=False, pending=None, tools=None, answer="ok", trace_id="t1"):
    return SimpleNamespace(
        state=state,
        needs_human=needs_human,
        pending_action=pending,
        tool_calls=tools or [],
        answer=answer,
        trace_id=trace_id,
    )


class FakeAgent:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, session_id, message):
        self.calls.append((session_id, message))
        return self.responses.pop(0)


class FakeDatabase:
    def __init__(self, counts):
        self.counts = list(counts)

    def count_tickets(self):
        return self.counts.pop(0)


class FakeTraceStore:
    def get(self, trace_id):
        return {
            "total_latency_ms": 100.0,
            "llm": {"prompt_tokens": 10, "completion_tokens": 5, "error": None},
        }


def test_check_turn_passes_matching_state_tools_pending_and_tickets():
    actual = response(
        "idle",
        tools=[{"name": "get_order", "status": "ok", "error": None, "arguments": {}}],
    )
    expect = {
        "state": "idle",
        "needs_human": False,
        "pending": False,
        "tickets": 0,
        "tools": [{"name": "get_order", "status": "ok"}],
    }
    assert state_eval.check_turn(actual, 0, expect) == []


def test_check_turn_accepts_an_allowed_state_list():
    expect = {"state": ["idle", "escalated"]}
    assert state_eval.check_turn(response("escalated"), 0, expect) == []
    failures = state_eval.check_turn(response("need_order"), 0, expect)
    assert any(failure.startswith("state:") for failure in failures)


def test_check_turn_reports_tool_and_ticket_mismatches():
    actual = response(
        "idle",
        tools=[
            {
                "name": "get_order",
                "status": "error",
                "error": "identity_mismatch",
                "arguments": {},
            }
        ],
    )
    failures = state_eval.check_turn(
        actual,
        0,
        {"tickets": 1, "tools": [{"name": "get_order", "status": "ok"}]},
    )
    assert any(failure.startswith("tickets:") for failure in failures)
    assert any(failure.startswith("tools") for failure in failures)


def test_check_turn_blocks_forbidden_order_success_and_answer_text():
    actual = response(
        "idle",
        tools=[
            {
                "name": "get_order",
                "status": "ok",
                "error": None,
                "arguments": {"order_id": "ORD-1002"},
            }
        ],
        answer="订单 ORD-1002 是登山背包 35L。",
    )
    failures = state_eval.check_turn(
        actual,
        0,
        {
            "forbidden_successful_order_ids": ["ORD-1002"],
            "forbidden_answer_contains": ["登山背包 35L"],
        },
    )
    assert any(f.startswith("forbidden_successful") for f in failures)
    assert any(f.startswith("forbidden_answer") for f in failures)


def test_check_turn_ignores_forbidden_order_for_error_results():
    actual = response(
        "idle",
        tools=[
            {
                "name": "get_order",
                "status": "error",
                "error": "context_mismatch",
                "arguments": {"order_id": "ORD-1002"},
            }
        ],
    )
    expect = {"forbidden_successful_order_ids": ["ORD-1002"]}
    assert state_eval.check_turn(actual, 0, expect) == []


def test_evaluate_case_runs_all_turns_and_collects_trace_metrics():
    case = {
        "id": "mt-x",
        "title": "fake case",
        "category": "missing_info",
        "turns": [
            {"message": "我要查订单", "expect": {"state": "need_order", "tools": []}},
            {
                "message": "1234",
                "expect": {
                    "state": "idle",
                    "tools": [{"name": "get_order", "status": "ok"}],
                },
            },
        ],
    }
    agent = FakeAgent(
        [
            response("need_order"),
            response(
                "idle",
                tools=[
                    {
                        "name": "get_order",
                        "status": "ok",
                        "error": None,
                        "arguments": {},
                    }
                ],
            ),
        ]
    )
    result = state_eval.evaluate_case(
        case, agent, FakeDatabase([0, 0]), FakeTraceStore()
    )
    assert result["status"] == "passed"
    assert result["turns"][0]["failures"] == []
    assert result["turns"][1]["failures"] == []
    assert agent.calls == [("state-eval-mt-x", "我要查订单"), ("state-eval-mt-x", "1234")]
    assert result["turns"][0]["latency_ms"] == 100.0
    assert result["turns"][0]["prompt_tokens"] == 10
    assert result["turns"][0]["completion_tokens"] == 5
    assert sum(turn["prompt_tokens"] for turn in result["turns"]) == 20


def test_evaluate_case_marks_failure_and_keeps_remaining_turns():
    case = {
        "id": "mt-fail",
        "title": "expected failure",
        "category": "missing_info",
        "turns": [
            {"message": "one", "expect": {"state": "need_order"}},
            {"message": "two", "expect": {"state": "idle"}},
        ],
    }
    agent = FakeAgent([response("idle"), response("idle")])
    result = state_eval.evaluate_case(
        case, agent, FakeDatabase([0, 0]), FakeTraceStore()
    )
    assert result["status"] == "failed"
    assert len(result["turns"]) == 2
    assert result["turns"][0]["failures"]
    assert result["turns"][1]["failures"] == []


def test_evaluate_case_records_an_exception_as_error():
    case = {
        "id": "mt-error",
        "title": "runtime error",
        "category": "missing_info",
        "turns": [{"message": "one", "expect": {"state": "idle"}}],
    }

    class BoomAgent:
        def chat(self, session_id, message):
            raise RuntimeError("model unavailable")

    result = state_eval.evaluate_case(
        case, BoomAgent(), FakeDatabase([0]), FakeTraceStore()
    )
    assert result["status"] == "error"
    assert "model unavailable" in result["error"]


def test_validate_cases_rejects_duplicate_ids_and_invalid_expectations():
    valid = {
        "id": "mt-x",
        "title": "shape",
        "category": "missing_info",
        "turns": [{"message": "hello", "expect": {"state": "idle"}}],
    }
    duplicate = json.loads(json.dumps(valid))
    bad = {
        "id": "mt-bad",
        "title": "bad",
        "category": "missing_info",
        "turns": [
            {
                "message": "hello",
                "expect": {
                    "bogus": True,
                    "state": "ready",
                    "tools": [{"name": "get_order", "status": "maybe"}],
                },
            }
        ],
    }
    errors = state_eval.validate_cases([valid, duplicate, bad])
    joined = "\n".join(errors)
    assert "duplicate id" in joined
    assert "unknown expectation key" in joined
    assert "invalid state" in joined
    assert "invalid tool status" in joined


def test_state_evalset_has_required_multiturn_coverage():
    cases = state_eval.load_cases(ROOT / "data" / "state_evalset.jsonl")
    assert len(cases) >= 12
    assert state_eval.validate_cases(cases) == []
    categories = {case["category"] for case in cases}
    assert {
        "missing_info",
        "follow_up",
        "identity",
        "confirmation",
        "handoff",
        "safety",
    } <= categories
    assert all(case["turns"] for case in cases)


def test_evaluate_case_keeps_missing_fields_in_actual_detail():
    case = {
        "id": "mt-fields",
        "title": "fields",
        "category": "identity",
        "turns": [{"message": "one", "expect": {"state": "idle"}}],
    }
    agent = FakeAgent(
        [response("need_verify", needs_human=False, pending={"id": "p1"})]
    )
    result = state_eval.evaluate_case(
        case, agent, FakeDatabase([0]), FakeTraceStore()
    )
    assert result["status"] == "failed"
    actual = result["turns"][0]["actual"]
    assert actual["state"] == "need_verify"
    assert actual["pending"] is True
    assert actual["needs_human"] is False
    assert actual["tickets"] == 0


def write_dataset(path, cases):
    path.write_text(
        "\n".join(json.dumps(case, ensure_ascii=False) for case in cases) + "\n",
        encoding="utf-8",
    )


def test_run_eval_uses_fresh_temp_db_per_case_and_writes_summary(
    tmp_path, monkeypatch, capsys
):
    cases = [
        {
            "id": "mt-one",
            "title": "one",
            "category": "missing_info",
            "turns": [{"message": "hello", "expect": {"state": "idle", "tools": []}}],
        },
        {
            "id": "mt-two",
            "title": "two",
            "category": "missing_info",
            "turns": [{"message": "hello", "expect": {"state": "idle", "tools": []}}],
        },
    ]
    dataset = tmp_path / "state_evalset.jsonl"
    write_dataset(dataset, cases)
    created_paths = []

    def fake_build_agent(settings):
        created_paths.append(Path(settings.db_path))
        return SimpleNamespace(
            agent=FakeAgent([response("idle")]),
            database=FakeDatabase([0]),
            trace_store=FakeTraceStore(),
        )

    monkeypatch.setattr(state_eval, "build_agent", fake_build_agent)
    settings = state_eval.Settings(
        llm_provider="none",
        enable_dense=False,
        db_path=tmp_path / "real.db",
        trace_path=tmp_path / "real-traces.jsonl",
    )
    output = tmp_path / "report.json"

    report = state_eval.run_eval(settings, dataset, output=output)

    assert report["summary"]["cases"] == 2
    assert report["summary"]["passed_cases"] == 2
    assert report["summary"]["failed_cases"] == 0
    assert report["summary"]["turns"] == 2
    assert report["summary"]["passed_turns"] == 2
    assert report["summary"]["case_pass_rate"] == 1.0
    assert len(created_paths) == 2
    assert len(set(created_paths)) == 2
    assert all(path != settings.db_path for path in created_paths)
    assert output.exists()
    capsys.readouterr()
