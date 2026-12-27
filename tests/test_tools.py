from datetime import date

from app.db import Database
from app.tools import build_tool_registry


def make_registry(tmp_path):
    db = Database(tmp_path / "app.db")
    db.initialize()
    return db, build_tool_registry(db, date(2026, 12, 26))


def test_registry_exposes_four_tools(tmp_path):
    _, registry = make_registry(tmp_path)
    assert registry.names() == [
        "get_order",
        "get_shipment",
        "check_return_eligibility",
        "create_ticket",
    ]
    assert registry.is_write("create_ticket") is True
    assert registry.is_write("get_order") is False
    assert len(registry.schemas()) == 4


def test_get_order_success_and_identity_mismatch(tmp_path):
    _, registry = make_registry(tmp_path)
    result = registry.execute(
        "get_order", {"order_id": "ORD-1001", "email_last4": "1234"}
    )
    assert result["ok"] is True
    assert result["data"]["item_name"] == "防风冲锋衣"
    assert result["data"]["verified"] is True
    assert "email" not in result["data"]
    assert "email_last4" not in result["data"]

    mismatch = registry.execute(
        "get_order", {"order_id": "ORD-1001", "email_last4": "9999"}
    )
    assert mismatch["ok"] is False
    assert mismatch["error"] == "identity_mismatch"
    assert mismatch["data"] is None


def test_get_shipment_success_and_missing(tmp_path):
    _, registry = make_registry(tmp_path)
    shipped = registry.execute(
        "get_shipment", {"order_id": "ORD-1008", "email_last4": "8901"}
    )
    assert shipped["ok"] is True
    assert shipped["data"]["status"] == "in_transit"

    missing = registry.execute(
        "get_shipment", {"order_id": "ORD-1009", "email_last4": "9012"}
    )
    assert missing["ok"] is False
    assert missing["error"] == "shipment_not_found"


def test_change_of_mind_eligibility(tmp_path):
    _, registry = make_registry(tmp_path)
    eligible = registry.execute(
        "check_return_eligibility",
        {"order_id": "ORD-1001", "email_last4": "1234", "reason": "尺码不合适"},
    )
    assert eligible["ok"] is True
    assert eligible["data"]["eligible"] is True
    assert eligible["data"]["window_days"] == 7
    assert eligible["data"]["days_since_delivery"] == 2

    ineligible = registry.execute(
        "check_return_eligibility",
        {"order_id": "ORD-1002", "email_last4": "2345", "reason": "不喜欢"},
    )
    assert ineligible["data"]["eligible"] is False
    assert ineligible["data"]["reason_code"] == "outside_return_window"


def test_quality_reason_has_15_day_window(tmp_path):
    _, registry = make_registry(tmp_path)
    result = registry.execute(
        "check_return_eligibility",
        {"order_id": "ORD-1002", "email_last4": "2345", "reason": "质量问题"},
    )
    assert result["data"]["eligible"] is True
    assert result["data"]["reason_code"] == "eligible_quality"
    assert result["data"]["window_days"] == 15
    assert "质量问题" in result["message"]


def test_quality_override_for_final_sale(tmp_path):
    _, registry = make_registry(tmp_path)
    result = registry.execute(
        "check_return_eligibility",
        {"order_id": "ORD-1004", "email_last4": "4567", "reason": "质量问题"},
    )
    assert result["data"]["eligible"] is True
    assert "质量问题" in result["message"]

    no_reason = registry.execute(
        "check_return_eligibility",
        {"order_id": "ORD-1004", "email_last4": "4567", "reason": "不喜欢"},
    )
    assert no_reason["data"]["eligible"] is False
    assert no_reason["data"]["reason_code"] == "final_sale_no_reason"


def test_custom_and_hygiene_exclusions(tmp_path):
    _, registry = make_registry(tmp_path)
    custom = registry.execute(
        "check_return_eligibility",
        {"order_id": "ORD-1005", "email_last4": "5678", "reason": "不喜欢"},
    )
    assert custom["data"]["eligible"] is False
    assert custom["data"]["reason_code"] == "custom_no_reason"

    opened = registry.execute(
        "check_return_eligibility",
        {"order_id": "ORD-1006", "email_last4": "6789", "reason": "不喜欢"},
    )
    assert opened["data"]["eligible"] is False
    assert opened["data"]["reason_code"] == "hygiene_opened_no_reason"

    unopened = registry.execute(
        "check_return_eligibility",
        {"order_id": "ORD-1007", "email_last4": "7890", "reason": "不喜欢"},
    )
    assert unopened["data"]["eligible"] is True


def test_not_delivered_and_cancelled(tmp_path):
    _, registry = make_registry(tmp_path)
    not_delivered = registry.execute(
        "check_return_eligibility",
        {"order_id": "ORD-1008", "email_last4": "8901", "reason": "质量问题"},
    )
    assert not_delivered["data"]["eligible"] is False
    assert not_delivered["data"]["reason_code"] == "not_delivered"

    cancelled = registry.execute(
        "check_return_eligibility",
        {"order_id": "ORD-1009", "email_last4": "9012", "reason": "质量问题"},
    )
    assert cancelled["data"]["eligible"] is False
    assert cancelled["data"]["reason_code"] == "cancelled"


def test_window_boundaries(tmp_path):
    _, registry = make_registry(tmp_path)
    assert registry.execute(
        "check_return_eligibility",
        {"order_id": "ORD-1010", "email_last4": "0123", "reason": "不喜欢"},
    )["data"]["eligible"] is True
    assert registry.execute(
        "check_return_eligibility",
        {"order_id": "ORD-1011", "email_last4": "1111", "reason": "不喜欢"},
    )["data"]["eligible"] is False
    assert registry.execute(
        "check_return_eligibility",
        {"order_id": "ORD-1012", "email_last4": "2222", "reason": "质量问题"},
    )["data"]["eligible"] is True
    assert registry.execute(
        "check_return_eligibility",
        {"order_id": "ORD-1013", "email_last4": "3333", "reason": "质量问题"},
    )["data"]["eligible"] is False


def test_create_ticket_is_idempotent_and_verified(tmp_path):
    db, registry = make_registry(tmp_path)
    args = {
        "order_id": "ORD-1001",
        "email_last4": "1234",
        "issue_type": "product_quality",
        "summary": "冲锋衣拉链坏了",
        "priority": "normal",
        "needs_human": False,
    }
    first = registry.execute("create_ticket", args)
    second = registry.execute("create_ticket", args)
    assert first["ok"] is True
    assert first["data"]["ticket_id"].startswith("TKT-")
    assert first["data"]["reused"] is False
    assert second["data"]["ticket_id"] == first["data"]["ticket_id"]
    assert second["data"]["reused"] is True
    assert db.count_tickets() == 1

    wrong = registry.execute("create_ticket", {**args, "email_last4": "0000"})
    assert wrong["ok"] is False
    assert wrong["error"] == "identity_mismatch"
    assert db.count_tickets() == 1


def test_invalid_arguments_and_unknown_tool(tmp_path):
    _, registry = make_registry(tmp_path)
    invalid = registry.execute(
        "get_order", {"order_id": "ORD-1001", "email_last4": "abc"}
    )
    assert invalid["ok"] is False
    assert invalid["error"] == "invalid_arguments"

    unknown = registry.execute("does_not_exist", {})
    assert unknown["ok"] is False
    assert unknown["error"] == "unknown_tool"
