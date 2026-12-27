import json

import httpx
import pytest

from ui.api_client import AfterSalesAPIClient, ApiError


def make_client(handler, base_url="http://api.test"):
    return AfterSalesAPIClient(
        base_url,
        timeout=5.0,
        transport=httpx.MockTransport(handler),
    )


def test_health_success():
    client = make_client(
        lambda request: httpx.Response(
            200,
            json={"status": "ok", "orders": 200, "tools": ["get_order"]},
        )
    )
    data = client.health()
    assert data["status"] == "ok"
    assert data["orders"] == 200


def test_chat_sends_session_and_message():
    captured = {}

    def handler(request):
        captured["method"] = request.method
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "answer": "测试答案",
                "citations": [],
                "tool_calls": [],
                "needs_human": False,
                "pending_action": None,
                "trace_id": "t1",
                "insufficient_evidence": False,
            },
        )

    client = make_client(handler)
    result = client.chat("session-1", "退货多久能到？")
    assert result["answer"] == "测试答案"
    assert captured == {
        "method": "POST",
        "path": "/agent/chat",
        "body": {"session_id": "session-1", "message": "退货多久能到？"},
    }


def test_confirm_sends_action_id_and_approve():
    captured = {}

    def handler(request):
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={"answer": "已确认", "tool_calls": [], "trace_id": "t2"})

    client = make_client(handler)
    result = client.confirm("session-1", "action-9", True)
    assert result["answer"] == "已确认"
    assert captured == {
        "path": "/agent/confirm",
        "body": {"session_id": "session-1", "action_id": "action-9", "approve": True},
    }


def test_get_trace_uses_trace_path():
    captured = {}

    def handler(request):
        captured["path"] = request.url.path
        return httpx.Response(200, json={"trace_id": "trace-xyz", "answer": "x"})

    client = make_client(handler)
    data = client.get_trace("trace-xyz")
    assert data["trace_id"] == "trace-xyz"
    assert captured["path"] == "/traces/trace-xyz"


def test_http_error_becomes_api_error():
    client = make_client(
        lambda request: httpx.Response(500, json={"detail": "backend exploded"})
    )
    with pytest.raises(ApiError, match="backend exploded"):
        client.chat("s", "hello")


def test_connection_error_becomes_api_error():
    def handler(request):
        raise httpx.ConnectError("connection refused", request=request)

    client = make_client(handler)
    with pytest.raises(ApiError, match="无法连接后端"):
        client.health()
