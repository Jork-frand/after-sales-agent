import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "ui" / "streamlit_app.py"


def assistant_response(
    answer,
    *,
    citations=None,
    tool_calls=None,
    pending_action=None,
    trace_id="trace-1",
    needs_human=False,
    insufficient_evidence=False,
):
    return {
        "answer": answer,
        "citations": citations or [],
        "tool_calls": tool_calls or [],
        "needs_human": needs_human,
        "pending_action": pending_action,
        "trace_id": trace_id,
        "insufficient_evidence": insufficient_evidence,
    }


class FakeClient:
    def __init__(self, chat_responses=None, confirm_response=None):
        self.chat_responses = list(chat_responses or [])
        self.confirm_response = confirm_response or assistant_response(
            "已确认并创建工单：TKT-000001。",
            tool_calls=[
                {
                    "name": "create_ticket",
                    "status": "ok",
                    "arguments": {"order_id": "ORD-1006"},
                    "result": {"ticket_id": "TKT-000001"},
                    "error": None,
                    "message": "工单已创建：TKT-000001。",
                }
            ],
            trace_id="trace-confirm",
        )
        self.chat_calls = []
        self.confirm_calls = []
        self.trace_calls = []
        self.health_calls = 0

    def health(self):
        self.health_calls += 1
        return {
            "status": "ok",
            "orders": 200,
            "tools": ["get_order", "get_shipment", "check_return_eligibility", "create_ticket"],
            "dense_enabled": True,
            "llm_provider": "fake",
            "chunks": 101,
        }

    def chat(self, session_id, message):
        self.chat_calls.append((session_id, message))
        return self.chat_responses.pop(0)

    def confirm(self, session_id, action_id, approve):
        self.confirm_calls.append((session_id, action_id, approve))
        return self.confirm_response

    def get_trace(self, trace_id):
        self.trace_calls.append(trace_id)
        return {"trace_id": trace_id, "type": "tool_chat"}


def make_app(client, *, messages=None, session_id="test-session"):
    at = AppTest.from_file(str(APP_PATH))
    at.session_state["api_base_url"] = "http://fake"
    at.session_state["_api_client"] = client
    at.session_state["session_id"] = session_id
    at.session_state["messages"] = list(messages or [])
    at.run()
    return at


def pending_response():
    pending = {
        "action_id": "act-1",
        "tool_name": "create_ticket",
        "arguments": {
            "order_id": "ORD-1006",
            "email_last4": "6789",
            "issue_type": "product_quality",
            "summary": "水袋漏水",
            "priority": "normal",
            "needs_human": False,
        },
        "summary": "为订单 ORD-1006 创建工单：水袋漏水",
        "created_at": "2026-12-27T00:00:00+00:00",
    }
    return assistant_response(
        "我已准备好以下操作，但还没有执行。请回复“确认”执行，或回复“取消”放弃。",
        tool_calls=[
            {
                "name": "create_ticket",
                "status": "pending_confirmation",
                "arguments": pending["arguments"],
                "result": None,
                "error": None,
                "message": pending["summary"],
            }
        ],
        pending_action=pending,
        trace_id="trace-pending",
    )


def test_page_loads_with_health_and_chat_input():
    client = FakeClient()
    at = make_app(client)
    assert not at.exception
    assert "山野装备" in at.title[0].value
    assert len(at.chat_input) == 1
    assert at.sidebar.text_input[0].value == "http://fake"
    assert client.health_calls >= 1
    assert any("200" in str(s.value) for s in at.sidebar.success)


def test_chat_renders_answer_citations_and_tool_calls():
    response = assistant_response(
        "退款通常 3–7 个工作日到账。[refund-policy#退款时间]",
        citations=[
            {
                "chunk_id": "refund-policy::c0001",
                "doc_id": "refund-policy",
                "title": "退款政策",
                "section": "退款时间",
                "snippet": "退款会在 3–7 个工作日内退回原支付方式。",
            }
        ],
        tool_calls=[
            {
                "name": "get_order",
                "status": "ok",
                "arguments": {"order_id": "ORD-1001", "email_last4": "1234"},
                "result": {"item_name": "防风冲锋衣"},
                "error": None,
                "message": "订单查询成功。",
            }
        ],
        trace_id="trace-chat",
    )
    client = FakeClient([response])
    at = make_app(client)
    at.chat_input[0].set_value("退款多久到账？").run()
    assert not at.exception
    assert client.chat_calls == [("test-session", "退款多久到账？")]
    markdown = [m.value for m in at.markdown]
    assert any("退款通常" in value for value in markdown)
    labels = [expander.label for expander in at.expander]
    assert "引用来源（1）" in labels
    assert "工具调用（1）" in labels
    assert "完整 Trace（JSON）" in labels
    json_values = [json.loads(json_value.value) for json_value in at.json]
    assert any(item.get("item_name") == "防风冲锋衣" for item in json_values)
    assert len(at.chat_message) == 2


def test_confirm_button_calls_confirm_and_clears_pending():
    client = FakeClient([pending_response()])
    at = make_app(client)
    at.chat_input[0].set_value("请给 ORD-1006 建工单，邮箱后四位 6789，水袋漏水。").run()
    assert not at.exception
    buttons = [button for button in at.button if button.key and button.key.startswith("confirm-")]
    assert len(buttons) == 1
    buttons[0].click().run()
    assert not at.exception
    assert client.confirm_calls == [("test-session", "act-1", True)]
    assert any("TKT-000001" in str(markdown.value) for markdown in at.markdown)
    assert not [button for button in at.button if button.key and button.key.startswith("confirm-")]


def test_cancel_button_calls_confirm_with_false():
    client = FakeClient(
        [pending_response()],
        confirm_response=assistant_response("已取消该操作，没有执行任何修改。", trace_id="trace-cancel"),
    )
    at = make_app(client)
    at.chat_input[0].set_value("请给 ORD-1006 建工单，邮箱后四位 6789，水袋漏水。").run()
    buttons = [button for button in at.button if button.key and button.key.startswith("cancel")]
    assert len(buttons) == 1
    buttons[0].click().run()
    assert not at.exception
    assert client.confirm_calls == [("test-session", "act-1", False)]
    assert any("已取消" in str(markdown.value) for markdown in at.markdown)


def test_new_chat_button_resets_messages_and_session():
    client = FakeClient([assistant_response("政策回答", trace_id="trace-chat")])
    at = make_app(client)
    old_session = at.session_state["session_id"]
    at.chat_input[0].set_value("普通商品多久能退？").run()
    assert len(at.session_state["messages"]) == 2
    new_chat_buttons = [button for button in at.button if button.label == "新对话"]
    assert len(new_chat_buttons) == 1
    new_chat_buttons[0].click().run()
    assert at.session_state["messages"] == []
    assert at.session_state["session_id"] != old_session
