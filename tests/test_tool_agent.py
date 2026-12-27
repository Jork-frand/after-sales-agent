from datetime import date
from pathlib import Path

from app.agent.after_sales import AfterSalesAgent
from app.db import Database
from app.llm import LLMResult, ToolCall
from app.rag.ingest import load_chunks
from app.rag.retrieve import Retriever
from app.tools import build_tool_registry
from app.trace import TraceStore

ROOT = Path(__file__).resolve().parents[1]


class ScriptedChatClient:
    def __init__(self, *results):
        self.results = list(results)
        self.calls = []

    def chat(self, messages, temperature=0.0, max_tokens=None, tools=None):
        self.calls.append({"messages": list(messages), "tools": tools})
        if not self.results:
            raise AssertionError("unexpected LLM call")
        return self.results.pop(0)


def make_agent(tmp_path, *results, max_tool_steps=4, chat_client="scripted"):
    db = Database(tmp_path / "app.db")
    db.initialize()
    tools = build_tool_registry(db, date(2026, 12, 26))
    retriever = Retriever(load_chunks(ROOT / "data" / "docs"), enable_dense=False)
    if chat_client == "scripted":
        client = ScriptedChatClient(*results)
    else:
        client = chat_client
    trace_store = TraceStore(tmp_path / "traces.jsonl")
    agent = AfterSalesAgent(
        retriever=retriever,
        chat_client=client,
        trace_store=trace_store,
        tools=tools,
        max_tool_steps=max_tool_steps,
    )
    return agent, db, client, trace_store


def test_agent_calls_get_order_and_uses_tool_result(tmp_path):
    tool_call = ToolCall(
        id="call_1",
        name="get_order",
        arguments={"order_id": "ORD-1001", "email_last4": "1234"},
    )
    agent, db, client, trace_store = make_agent(
        tmp_path,
        LLMResult(content="", tool_calls=[tool_call], model="fake", provider="fake"),
        LLMResult(content="订单 ORD-1001 是防风冲锋衣，金额 899 元，已签收。"),
    )
    response = agent.chat("s1", "帮我查一下订单 ORD-1001，邮箱后四位 1234。")
    assert "防风冲锋衣" in response.answer
    assert response.tool_calls[0]["name"] == "get_order"
    assert response.tool_calls[0]["status"] == "ok"
    assert response.citations == []
    assert client.calls[0]["tools"]
    tool_messages = [m for m in client.calls[1]["messages"] if m.get("role") == "tool"]
    assert tool_messages and "防风冲锋衣" in tool_messages[0]["content"]
    trace = trace_store.get(response.trace_id)
    assert trace["tool_calls"][0]["name"] == "get_order"
    assert len(trace["llm"]["calls"]) == 2


def test_create_ticket_requires_confirmation(tmp_path):
    args = {
        "order_id": "ORD-1001",
        "email_last4": "1234",
        "issue_type": "product_quality",
        "summary": "冲锋衣拉链坏了",
        "priority": "normal",
        "needs_human": False,
    }
    agent, db, client, _ = make_agent(
        tmp_path,
        LLMResult(
            content="",
            tool_calls=[ToolCall(id="call_t", name="create_ticket", arguments=args)],
        ),
    )
    response = agent.chat("s2", "帮我给订单 ORD-1001 建工单，邮箱后四位 1234，冲锋衣拉链坏了。")
    assert db.count_tickets() == 0
    assert response.pending_action is not None
    assert response.pending_action["tool_name"] == "create_ticket"
    assert response.tool_calls[0]["status"] == "pending_confirmation"
    assert len(client.calls) == 1
    assert "确认" in response.answer

    action_id = response.pending_action["action_id"]
    confirmed = agent.confirm("s2", action_id, True)
    assert "TKT-" in confirmed.answer
    assert db.count_tickets() == 1
    assert confirmed.tool_calls[0]["status"] == "ok"
    assert confirmed.pending_action is None

    again = agent.confirm("s2", action_id, True)
    assert db.count_tickets() == 1
    assert not again.tool_calls


def test_chat_confirmation_routes_to_pending_action(tmp_path):
    args = {
        "order_id": "ORD-1003",
        "email_last4": "3456",
        "issue_type": "product_quality",
        "summary": "帐篷坏了",
        "priority": "normal",
        "needs_human": False,
    }
    agent, db, client, _ = make_agent(
        tmp_path,
        LLMResult(
            content="",
            tool_calls=[ToolCall(id="call_t2", name="create_ticket", arguments=args)],
        ),
    )
    pending = agent.chat("s3", "帮我给订单 ORD-1003 建工单，邮箱后四位 3456，帐篷坏了。")
    assert pending.pending_action is not None
    confirmed = agent.chat("s3", "确认")
    assert db.count_tickets() == 1
    assert "TKT-" in confirmed.answer
    assert len(client.calls) == 1


def test_tool_error_is_passed_back_to_model(tmp_path):
    bad_call = ToolCall(
        id="call_bad",
        name="get_order",
        arguments={"order_id": "ORD-1001", "email_last4": "9999"},
    )
    agent, _, client, _ = make_agent(
        tmp_path,
        LLMResult(content="", tool_calls=[bad_call]),
        LLMResult(content="订单号与邮箱后四位不匹配，无法查询该订单。"),
    )
    response = agent.chat("s4", "帮我查一下订单 ORD-1001，邮箱后四位 9999。")
    assert response.tool_calls[0]["status"] == "error"
    assert response.tool_calls[0]["error"] == "identity_mismatch"
    assert "不匹配" in response.answer
    tool_messages = [m for m in client.calls[1]["messages"] if m.get("role") == "tool"]
    assert tool_messages and "identity_mismatch" in tool_messages[0]["content"]


def test_agent_stops_at_max_tool_steps(tmp_path):
    call = ToolCall(
        id="call_loop",
        name="get_order",
        arguments={"order_id": "ORD-1001", "email_last4": "1234"},
    )
    agent, _, client, trace_store = make_agent(
        tmp_path,
        LLMResult(content="", tool_calls=[call]),
        LLMResult(content="", tool_calls=[call]),
        max_tool_steps=2,
    )
    response = agent.chat("s5", "帮我查一下订单 ORD-1001，邮箱后四位 1234。")
    assert len(client.calls) == 2
    assert response.needs_human is True
    assert "人工" in response.answer
    assert len(trace_store.get(response.trace_id)["llm"]["calls"]) == 2


def test_agent_without_llm_falls_back_to_policy_rag(tmp_path):
    agent, _, _, _ = make_agent(tmp_path, chat_client=None)
    response = agent.chat("s6", "普通商品签收后多久可以无理由退货？")
    assert response.citations
    assert "7" in response.answer


def test_generic_policy_question_uses_policy_only_path(tmp_path):
    agent, _, client, _ = make_agent(
        tmp_path,
        LLMResult(
            content="普通商品签收后 7 个自然日内可以申请无理由退货 [return-policy#退货期限]。"
        ),
    )
    response = agent.chat("s7", "普通商品签收后多久可以无理由退货？")
    assert "7" in response.answer
    assert response.citations
    assert client.calls[0]["tools"] is None


def test_generic_order_policy_question_routes_to_policy_path(tmp_path):
    agent, _, client, _ = make_agent(
        tmp_path,
        LLMResult(
            content="收到商品与订单不符时，请在签收后 15 天内联系客服 [wrong-or-missing-item#发错货]。"
        ),
    )
    agent.chat("s8", "收到的东西和订单不符怎么办？")
    assert client.calls[0]["tools"] is None
