from datetime import date

from app.db import Database
from app.seed import generate_seed_data

TODAY = date(2026, 12, 26)


def test_seed_has_200_orders(tmp_path):
    db = Database(tmp_path / "app.db")
    db.initialize()
    assert db.count_orders() == 200
    assert db.count_shipments() > 150
    assert db.count_tickets() == 0


def test_special_orders_and_shipments(tmp_path):
    db = Database(tmp_path / "app.db")
    db.initialize()

    order = db.get_order("ORD-1001")
    assert order["email_last4"] == "1234"
    assert order["status"] == "delivered"
    assert order["delivered_at"] == "2026-12-24"

    shipped = db.get_order("ORD-1008")
    assert shipped["status"] == "shipped"
    assert shipped["delivered_at"] is None
    assert db.get_shipment("ORD-1008")["status"] == "in_transit"

    assert db.get_shipment("ORD-1009") is None
    assert db.get_shipment("ORD-1016") is None


def test_seed_is_deterministic():
    first_orders, first_shipments = generate_seed_data(TODAY)
    second_orders, second_shipments = generate_seed_data(TODAY)
    assert len(first_orders) == 200
    assert len({order["order_id"] for order in first_orders}) == 200
    assert first_orders == second_orders
    assert first_shipments == second_shipments


def test_initialize_is_idempotent(tmp_path):
    db = Database(tmp_path / "app.db")
    db.initialize()
    db.initialize()
    assert db.count_orders() == 200


def test_create_ticket_is_idempotent(tmp_path):
    db = Database(tmp_path / "app.db")
    db.initialize()
    first, reused_first = db.create_ticket(
        "ORD-1001", "product_quality", "拉链坏了", "normal", False, "same-key"
    )
    second, reused_second = db.create_ticket(
        "ORD-1001", "product_quality", "拉链坏了", "normal", False, "same-key"
    )
    assert reused_first is False
    assert reused_second is True
    assert first["ticket_id"] == second["ticket_id"]
    assert db.count_tickets() == 1
