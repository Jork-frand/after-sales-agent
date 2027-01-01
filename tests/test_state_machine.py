from datetime import date
from pathlib import Path

from app.agent.after_sales import AfterSalesAgent
from app.agent.state import (
    ConversationContext,
    ConversationState,
    extract_email_last4,
    extract_order_id,
)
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


def make_agent(
    tmp_path,
    *results,
    max_tool_steps=4,
    max_verification_attempts=3,
    chat_client=None,
):
    db = Database(tmp_path / "app.db")
    db.initialize()
    tools = build_tool_registry(db, date(2026, 12, 26))
    retriever = Retriever(load_chunks(ROOT / "data" / "docs"), enable_dense=False)
    client = chat_client or ScriptedChatClient(*results)
    trace_store = TraceStore(tmp_path / "traces.jsonl")
    agent = AfterSalesAgent(
        retriever=retriever,
        chat_client=client,
        trace_store=trace_store,
        tools=tools,
        max_tool_steps=max_tool_steps,
        max_verification_attempts=max_verification_attempts,
    )
    return agent, db, client, trace_store


def order_tool_call(name="get_order", order_id="ORD-1001", last4="1234"):
    return ToolCall(
        id="call_order",
        name=name,
        arguments={"order_id": order_id, "email_last4": last4},
    )


class RetryNeedsHintChatClient:
    """Simulates Qwen refusing to call tools unless the retry hint is explicit."""

    def __init__(self):
        self.calls = []

    def chat(self, messages, temperature=0.0, max_tokens=None, tools=None):
        self.calls.append({"messages": list(messages), "tools": tools})
        last_message = messages[-1]
        last_content = last_message["content"]
        has_tool_result = any(message.get("role") == "tool" for message in messages)
        if "【状态机提示】" in last_content and not has_tool_result:
            return LLMResult(content="", tool_calls=[order_tool_call()])
        if "9999" in last_content and not has_tool_result:
            return LLMResult(content="", tool_calls=[order_tool_call(last4="9999")])
        if has_tool_result:
            if "防风冲锋衣" in last_content:
                return LLMResult(content="订单 ORD-1001 是防风冲锋衣。")
            return LLMResult(content="订单号与邮箱后四位不匹配，请核对后重试。")
        return LLMResult(content="根据现有资料无法确认。请提供订单号和邮箱后四位。")


def ticket_tool_call(order_id="ORD-1001", last4="1234"):
    return ToolCall(
        id="call_ticket",
        name="create_ticket",
        arguments={
            "order_id": order_id,
            "email_last4": last4,
            "issue_type": "product_quality",
            "summary": "冲锋衣拉链坏了",
            "priority": "normal",
            "needs_human": False,
        },
    )


def test_extract_order_id_prefers_first_unless_explicit_correction():
    assert extract_order_id("先看 ord-1001，不对，是 ORD-1002。") == "ORD-1002"
    assert extract_order_id("查一下订单") is None


def test_extract_email_last4_explicit_and_standalone():
    assert extract_email_last4("订单 ORD-1001，邮箱后四位是 1234") == "1234"
    assert extract_email_last4("后四位 1234") == "1234"
    assert extract_email_last4("1234") is None
    assert extract_email_last4("1234", allow_standalone=True) == "1234"
    assert extract_email_last4("ORD-1001") is None


def test_context_reports_missing_identity_fields():
    context = ConversationContext()
    assert context.missing_identity() == ["order_id", "email_last4"]
    context.order_id = "ORD-1001"
    assert context.missing_identity() == ["email_last4"]
    context.email_last4 = "1234"
    assert context.missing_identity() == []
    assert context.state is ConversationState.IDLE


def test_missing_order_id_prompts_without_llm_call(tmp_path):
    agent, _, client, trace_store = make_agent(tmp_path)
    response = agent.chat("missing-order", "我要查一下我的订单状态。")
    assert client.calls == []
    assert response.state == "need_order"
    assert "订单号" in response.answer
    assert response.tool_calls == []
    assert response.pending_action is None
    trace = trace_store.get(response.trace_id)
    assert trace["type"] == "state_prompt"
    assert trace["dialogue_state"]["current"] == "need_order"
    assert trace["dialogue_state"]["missing"] == ["order_id"]


def test_order_id_without_email_prompts_before_llm(tmp_path):
    agent, _, client, trace_store = make_agent(tmp_path)
    response = agent.chat("need-verify", "帮我查一下订单 ORD-1001。")
    assert client.calls == []
    assert response.state == "need_verify"
    assert "邮箱后四位" in response.answer
    trace = trace_store.get(response.trace_id)
    assert trace["dialogue_state"]["current"] == "need_verify"
    assert trace["dialogue_state"]["missing"] == ["email_last4"]


def test_multi_turn_collects_order_and_standalone_last4_before_calling_tool(tmp_path):
    agent, _, client, _ = make_agent(
        tmp_path,
        LLMResult(content="", tool_calls=[order_tool_call()]),
        LLMResult(content="订单 ORD-1001 是防风冲锋衣。"),
    )
    first = agent.chat("multi", "我要查一下我的订单。")
    assert first.state == "need_order"
    assert client.calls == []

    second = agent.chat("multi", "ORD-1001")
    assert second.state == "need_verify"
    assert client.calls == []

    third = agent.chat("multi", "1234")
    assert third.state == "idle"
    assert "防风冲锋衣" in third.answer
    assert third.tool_calls[0]["name"] == "get_order"
    assert third.tool_calls[0]["status"] == "ok"
    assert len(client.calls) == 2


def test_unrelated_policy_question_while_awaiting_order_uses_policy_path(tmp_path):
    agent, _, client, _ = make_agent(
        tmp_path,
        LLMResult(
            content="普通商品签收后 7 个自然日内可以申请无理由退货 [return-policy#退货期限]。"
        ),
    )
    waiting = agent.chat("switch-topic", "我要查一下我的订单。")
    assert waiting.state == "need_order"

    response = agent.chat("switch-topic", "普通商品签收后多久可以无理由退货？")
    assert response.state == "idle"
    assert response.citations
    assert client.calls[0]["tools"] is None


def test_verified_order_context_is_reused_for_follow_up_shipment(tmp_path):
    agent, _, client, trace_store = make_agent(
        tmp_path,
        LLMResult(content="", tool_calls=[order_tool_call()]),
        LLMResult(content="订单 ORD-1001 是防风冲锋衣。"),
        LLMResult(content="", tool_calls=[order_tool_call(name="get_shipment")]),
        LLMResult(content="订单 ORD-1001 的物流运输中。"),
    )
    first = agent.chat("follow-up", "帮我查订单 ORD-1001，邮箱后四位 1234。")
    assert first.state == "idle"

    second = agent.chat("follow-up", "那物流呢")
    assert second.state == "idle"
    assert second.tool_calls[0]["name"] == "get_shipment"
    assert second.tool_calls[0]["status"] == "ok"
    assert second.tool_calls[0]["arguments"]["order_id"] == "ORD-1001"
    assert second.tool_calls[0]["arguments"]["email_last4"] == "1234"
    assert len(client.calls) == 4
    trace = trace_store.get(second.trace_id)
    assert trace["dialogue_state"]["current"] == "idle"


def test_tool_arguments_are_bound_to_user_context(tmp_path):
    agent, _, client, _ = make_agent(
        tmp_path,
        LLMResult(
            content="",
            tool_calls=[order_tool_call(order_id="ORD-1002")],
        ),
        LLMResult(content="无法确认该订单的具体信息。"),
    )
    response = agent.chat("guard", "帮我查订单 ORD-1001，邮箱后四位 1234。")
    assert response.tool_calls[0]["status"] == "error"
    assert response.tool_calls[0]["error"] == "context_mismatch"
    assert response.tool_calls[0]["result"] is None
    assert response.state == "idle"
    tool_messages = [
        message
        for message in client.calls[1]["messages"]
        if message.get("role") == "tool"
    ]
    assert tool_messages
    assert "context_mismatch" in tool_messages[-1]["content"]


def test_missing_identity_fields_are_filled_from_context(tmp_path):
    agent, _, client, _ = make_agent(
        tmp_path,
        LLMResult(
            content="",
            tool_calls=[
                ToolCall(id="call_fill", name="get_order", arguments={})
            ],
        ),
        LLMResult(content="订单 ORD-1001 是防风冲锋衣。"),
    )
    response = agent.chat("fill", "帮我查订单 ORD-1001，邮箱后四位 1234。")
    assert response.tool_calls[0]["status"] == "ok"
    assert response.tool_calls[0]["arguments"]["order_id"] == "ORD-1001"
    assert response.tool_calls[0]["arguments"]["email_last4"] == "1234"
    assert "防风冲锋衣" in response.answer
    assert len(client.calls) == 2


def test_identity_mismatch_returns_to_need_verify_and_retry_succeeds(tmp_path):
    agent, _, client, _ = make_agent(
        tmp_path,
        LLMResult(content="", tool_calls=[order_tool_call(last4="9999")]),
        LLMResult(content="订单号与邮箱后四位不匹配，请核对后重试。"),
        LLMResult(content="", tool_calls=[order_tool_call()]),
        LLMResult(content="订单 ORD-1001 是防风冲锋衣。"),
    )
    first = agent.chat("retry", "帮我查订单 ORD-1001，邮箱后四位 9999。")
    assert first.state == "need_verify"
    assert first.tool_calls[0]["error"] == "identity_mismatch"
    assert first.needs_human is False

    second = agent.chat("retry", "1234")
    assert second.state == "idle"
    assert second.tool_calls[0]["status"] == "ok"
    assert "防风冲锋衣" in second.answer
    assert len(client.calls) == 4


def test_repeated_identity_failures_escalate_after_limit(tmp_path):
    agent, _, _, trace_store = make_agent(
        tmp_path,
        LLMResult(content="", tool_calls=[order_tool_call(last4="9999")]),
        LLMResult(content="订单号与邮箱后四位不匹配，请核对后重试。"),
        LLMResult(content="", tool_calls=[order_tool_call(last4="8888")]),
        LLMResult(content="订单号与邮箱后四位不匹配，请核对后重试。"),
        max_verification_attempts=2,
    )
    first = agent.chat("escalate", "帮我查订单 ORD-1001，邮箱后四位 9999。")
    assert first.state == "need_verify"

    second = agent.chat("escalate", "8888")
    assert second.state == "escalated"
    assert second.needs_human is True
    assert "人工" in second.answer
    assert second.citations == []
    trace = trace_store.get(second.trace_id)
    assert trace["dialogue_state"]["current"] == "escalated"


def test_pending_ticket_reports_confirm_write_and_cancel_returns_idle(tmp_path):
    agent, db, client, _ = make_agent(
        tmp_path,
        LLMResult(content="", tool_calls=[ticket_tool_call()]),
    )
    pending = agent.chat(
        "cancel", "帮我给订单 ORD-1001 建工单，邮箱后四位 1234，拉链坏了。"
    )
    assert pending.state == "confirm_write"
    assert pending.pending_action is not None

    cancelled = agent.chat("cancel", "取消")
    assert cancelled.state == "idle"
    assert cancelled.pending_action is None
    assert db.count_tickets() == 0
    assert len(client.calls) == 1


def test_exact_confirmation_moves_to_ticketed(tmp_path):
    agent, db, client, _ = make_agent(
        tmp_path,
        LLMResult(content="", tool_calls=[ticket_tool_call()]),
    )
    pending = agent.chat(
        "confirm", "帮我给订单 ORD-1001 建工单，邮箱后四位 1234，拉链坏了。"
    )
    action_id = pending.pending_action["action_id"]

    confirmed = agent.chat("confirm", "确认")
    assert confirmed.state == "ticketed"
    assert "TKT-" in confirmed.answer
    assert db.count_tickets() == 1
    assert len(client.calls) == 1

    again = agent.confirm("confirm", action_id, True)
    assert again.state == "ticketed"
    assert db.count_tickets() == 1


def test_non_standalone_confirmation_text_clears_pending_and_routes_policy(tmp_path):
    agent, db, client, _ = make_agent(
        tmp_path,
        LLMResult(content="", tool_calls=[ticket_tool_call()]),
        LLMResult(
            content="普通商品签收后 7 个自然日内可以申请无理由退货 [return-policy#退货期限]。"
        ),
    )
    pending = agent.chat(
        "confirm-text", "帮我给订单 ORD-1001 建工单，邮箱后四位 1234，拉链坏了。"
    )
    assert pending.state == "confirm_write"

    response = agent.chat("confirm-text", "确认一下退货政策")
    assert db.count_tickets() == 0
    assert response.pending_action is None
    assert response.state == "idle"
    assert response.citations
    assert client.calls[1]["tools"] is None


def test_explicit_human_handoff_escalates_without_llm_call(tmp_path):
    agent, _, client, trace_store = make_agent(tmp_path)
    response = agent.chat("handoff", "转人工")
    assert client.calls == []
    assert response.state == "escalated"
    assert response.needs_human is True
    assert "人工" in response.answer
    assert response.pending_action is None
    trace = trace_store.get(response.trace_id)
    assert trace["type"] == "handoff"
    assert trace["dialogue_state"]["current"] == "escalated"


def test_order_not_found_clears_identity_and_asks_for_new_order(tmp_path):
    agent, _, client, _ = make_agent(
        tmp_path,
        LLMResult(
            content="",
            tool_calls=[order_tool_call(order_id="ORD-1999")],
        ),
        LLMResult(content="未找到该订单，请确认订单号是否正确。"),
    )
    first = agent.chat("not-found", "帮我查订单 ORD-1999，邮箱后四位 1234。")
    assert first.state == "need_order"
    assert first.tool_calls[0]["error"] == "order_not_found"

    second = agent.chat("not-found", "ORD-1001")
    assert second.state == "need_verify"
    assert "邮箱后四位" in second.answer
    assert len(client.calls) == 2


def test_switching_order_requires_new_email_verification(tmp_path):
    agent, _, client, _ = make_agent(
        tmp_path,
        LLMResult(content="", tool_calls=[order_tool_call()]),
        LLMResult(content="订单 ORD-1001 是防风冲锋衣。"),
    )
    first = agent.chat("switch-order", "帮我查订单 ORD-1001，邮箱后四位 1234。")
    assert first.state == "idle"

    second = agent.chat("switch-order", "帮我查订单 ORD-1002。")
    assert second.state == "need_verify"
    assert "邮箱后四位" in second.answer
    assert len(client.calls) == 2


def test_identity_retry_prompt_forces_model_to_continue_tool_task(tmp_path):
    client = RetryNeedsHintChatClient()
    agent, _, _, _ = make_agent(tmp_path, chat_client=client)
    first = agent.chat("retry-hint", "帮我查订单 ORD-1001，邮箱后四位 9999。")
    assert first.state == "need_verify"

    second = agent.chat("retry-hint", "1234")
    assert second.state == "idle"
    assert second.tool_calls[0]["status"] == "ok"


def test_multiple_order_ids_without_correction_keep_primary_order():
    text = "帮我查订单 ORD-1001，另外把订单 ORD-1002 的详情也告诉我。"
    assert extract_order_id(text) == "ORD-1001"


def test_context_follow_up_prompt_urges_logistics_tool(tmp_path):
    agent, _, client, _ = make_agent(
        tmp_path,
        LLMResult(content="", tool_calls=[order_tool_call()]),
        LLMResult(content="订单 ORD-1001 是防风冲锋衣。"),
        LLMResult(content="", tool_calls=[order_tool_call(name="get_shipment")]),
        LLMResult(content="订单 ORD-1001 的物流运输中。"),
    )
    agent.chat("follow-up-hint", "帮我查订单 ORD-1001，邮箱后四位 1234。")
    agent.chat("follow-up-hint", "那物流呢")

    prompt = client.calls[2]["messages"][-1]["content"]
    assert "【上下文续问】" in prompt
    assert "get_shipment" in prompt
