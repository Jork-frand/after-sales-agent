from fastapi.testclient import TestClient

from app.api.main import create_app
from app.config import Settings
from app.db import Database
from app.llm import LLMResult, ToolCall


def make_settings(tmp_path, **overrides):
    values = {
        "llm_provider": "none",
        "enable_dense": False,
        "db_path": tmp_path / "app.db",
        "trace_path": tmp_path / "traces.jsonl",
    }
    values.update(overrides)
    return Settings(**values)


def test_health_and_chat(tmp_path):
    app = create_app(make_settings(tmp_path))
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        data = health.json()
        assert data["chunks"] > 0
        assert data["orders"] == 200
        assert "get_order" in data["tools"]

        response = client.post(
            "/agent/chat",
            json={"session_id": "api-test", "message": "普通商品签收后多久可以无理由退货？"},
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["answer"]
        assert payload["citations"]
        assert payload["trace_id"]

        trace = client.get(f"/traces/{payload['trace_id']}")
        assert trace.status_code == 200


def test_unknown_trace_returns_404(tmp_path):
    app = create_app(make_settings(tmp_path))
    with TestClient(app) as client:
        response = client.get("/traces/does-not-exist")
        assert response.status_code == 404


def test_confirm_without_pending_action(tmp_path):
    app = create_app(make_settings(tmp_path))
    with TestClient(app) as client:
        response = client.post(
            "/agent/confirm",
            json={"session_id": "nobody", "action_id": "missing", "approve": True},
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["pending_action"] is None
        assert payload["tool_calls"] == []
        assert "没有找到" in payload["answer"]


def test_confirm_endpoint_executes_pending_ticket(tmp_path, monkeypatch):
    class FakeTicketClient:
        def chat(self, messages, temperature=0.0, max_tokens=None, tools=None):
            return LLMResult(
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_api",
                        name="create_ticket",
                        arguments={
                            "order_id": "ORD-1001",
                            "email_last4": "1234",
                            "issue_type": "product_quality",
                            "summary": "冲锋衣拉链坏了",
                            "priority": "normal",
                            "needs_human": False,
                        },
                    )
                ],
            )

    monkeypatch.setattr("app.factory.build_chat_client", lambda settings: FakeTicketClient())
    settings = make_settings(tmp_path, enable_tools=True)
    app = create_app(settings)
    with TestClient(app) as client:
        chat = client.post(
            "/agent/chat",
            json={"session_id": "api-confirm", "message": "帮我给 ORD-1001 建工单，邮箱后四位 1234，拉链坏了。"},
        )
        assert chat.status_code == 200
        pending = chat.json()["pending_action"]
        assert pending is not None
        assert chat.json()["state"] == "confirm_write"

        confirmed = client.post(
            "/agent/confirm",
            json={
                "session_id": "api-confirm",
                "action_id": pending["action_id"],
                "approve": True,
            },
        )
        assert confirmed.status_code == 200
        payload = confirmed.json()
        assert "TKT-" in payload["answer"]
        assert payload["pending_action"] is None
        assert payload["state"] == "ticketed"

    assert Database(settings.db_path).count_tickets() == 1
