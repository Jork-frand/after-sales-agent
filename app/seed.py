from __future__ import annotations

import random
from datetime import date, timedelta
from typing import Any

SEED = 20261226
CARRIERS = ["GlobalExpress", "SkyCourier", "TransWorld"]

SPECIAL_ORDERS: list[dict[str, Any]] = [
    {"order_id": "ORD-1001", "email_last4": "1234", "item_name": "防风冲锋衣", "category": "jacket", "amount": 899.0, "delivered_days_ago": 2},
    {"order_id": "ORD-1002", "email_last4": "2345", "item_name": "登山背包 35L", "category": "backpack", "amount": 459.0, "delivered_days_ago": 10},
    {"order_id": "ORD-1003", "email_last4": "3456", "item_name": "双人帐篷", "category": "tent", "amount": 1299.0, "delivered_days_ago": 20},
    {"order_id": "ORD-1004", "email_last4": "4567", "item_name": "特卖保暖手套", "category": "accessory", "amount": 129.0, "delivered_days_ago": 1, "is_final_sale": True},
    {"order_id": "ORD-1005", "email_last4": "5678", "item_name": "定制护膝", "category": "custom", "amount": 329.0, "delivered_days_ago": 2, "is_custom": True},
    {"order_id": "ORD-1006", "email_last4": "6789", "item_name": "折叠水袋", "category": "hygiene", "amount": 89.0, "delivered_days_ago": 2, "is_hygiene": True, "hygiene_opened": True},
    {"order_id": "ORD-1007", "email_last4": "7890", "item_name": "徒步袜", "category": "hygiene", "amount": 59.0, "delivered_days_ago": 2, "is_hygiene": True, "hygiene_opened": False},
    {"order_id": "ORD-1008", "email_last4": "8901", "item_name": "营地灯", "category": "lighting", "amount": 269.0, "status": "shipped", "order_days_ago": 2, "shipment_status": "in_transit", "eta_days": 4},
    {"order_id": "ORD-1009", "email_last4": "9012", "item_name": "登山杖", "category": "accessory", "amount": 239.0, "status": "cancelled", "order_days_ago": 5},
    {"order_id": "ORD-1010", "email_last4": "0123", "item_name": "软壳外套", "category": "jacket", "amount": 599.0, "delivered_days_ago": 7},
    {"order_id": "ORD-1011", "email_last4": "1111", "item_name": "速干T恤", "category": "apparel", "amount": 199.0, "delivered_days_ago": 8},
    {"order_id": "ORD-1012", "email_last4": "2222", "item_name": "冲锋裤", "category": "apparel", "amount": 499.0, "delivered_days_ago": 15},
    {"order_id": "ORD-1013", "email_last4": "3333", "item_name": "羽绒睡袋", "category": "sleeping_bag", "amount": 1099.0, "delivered_days_ago": 16},
    {"order_id": "ORD-1014", "email_last4": "4444", "item_name": "头灯电池", "category": "electronics", "amount": 199.0, "delivered_days_ago": 5},
    {"order_id": "ORD-1015", "email_last4": "5555", "item_name": "定制队旗", "category": "custom", "amount": 159.0, "delivered_days_ago": 3, "is_custom": True},
    {"order_id": "ORD-1016", "email_last4": "6666", "item_name": "防潮垫", "category": "accessory", "amount": 159.0, "status": "processing", "order_days_ago": 1},
    {"order_id": "ORD-1017", "email_last4": "7777", "item_name": "户外充电宝", "category": "electronics", "amount": 299.0, "delivered_days_ago": 30},
    {"order_id": "ORD-1018", "email_last4": "8888", "item_name": "雨衣", "category": "apparel", "amount": 259.0, "delivered_days_ago": 3},
]

ITEM_CATALOG: list[dict[str, Any]] = [
    {"item_name": "防风冲锋衣", "category": "jacket", "amount": 899.0},
    {"item_name": "登山背包 35L", "category": "backpack", "amount": 459.0},
    {"item_name": "双人帐篷", "category": "tent", "amount": 1299.0},
    {"item_name": "羽绒睡袋", "category": "sleeping_bag", "amount": 1099.0},
    {"item_name": "徒步登山鞋", "category": "shoes", "amount": 699.0},
    {"item_name": "速干T恤", "category": "apparel", "amount": 199.0},
    {"item_name": "软壳外套", "category": "jacket", "amount": 599.0},
    {"item_name": "冲锋裤", "category": "apparel", "amount": 499.0},
    {"item_name": "防潮垫", "category": "accessory", "amount": 159.0},
    {"item_name": "登山杖", "category": "accessory", "amount": 239.0},
    {"item_name": "特卖保暖手套", "category": "accessory", "amount": 129.0, "is_final_sale": True},
    {"item_name": "定制护膝", "category": "custom", "amount": 329.0, "is_custom": True},
    {"item_name": "徒步袜", "category": "hygiene", "amount": 59.0, "is_hygiene": True},
    {"item_name": "折叠水袋", "category": "hygiene", "amount": 89.0, "is_hygiene": True},
    {"item_name": "户外充电宝", "category": "electronics", "amount": 299.0},
    {"item_name": "LED 头灯", "category": "electronics", "amount": 199.0},
    {"item_name": "雨衣", "category": "apparel", "amount": 259.0},
]


def _date_json(value: date | None) -> str | None:
    return value.isoformat() if value else None


def _tracking(order_id: str, rng: random.Random) -> str:
    return f"GE{order_id[-4:]}{rng.randint(1000, 9999)}"


def _shipment_for(
    order: dict[str, Any],
    rng: random.Random,
    today: date,
    shipment_status: str | None = None,
    eta_days: int | None = None,
) -> dict[str, Any] | None:
    status = order["status"]
    if status in {"processing", "cancelled"}:
        return None

    carrier = rng.choice(CARRIERS)
    tracking_number = _tracking(order["order_id"], rng)
    shipped_at = order["order_date"]

    if status == "delivered":
        delivered_at = order["delivered_at"]
        return {
            "order_id": order["order_id"],
            "carrier": carrier,
            "tracking_number": tracking_number,
            "status": "delivered",
            "shipped_at": shipped_at,
            "eta": delivered_at,
            "delivered_at": delivered_at,
            "last_event": "包裹已签收",
            "last_event_at": delivered_at,
        }

    if shipment_status is None:
        shipment_status = rng.choices(
            ["in_transit", "out_for_delivery", "customs_hold", "exception"],
            weights=[55, 20, 15, 10],
        )[0]
    if eta_days is None:
        eta_days = rng.randint(1, 10)
    eta = (today + timedelta(days=eta_days)).isoformat()
    last_events = {
        "in_transit": "运输中",
        "out_for_delivery": "派送中",
        "customs_hold": "海关查验中",
        "exception": "运输异常",
    }
    return {
        "order_id": order["order_id"],
        "carrier": carrier,
        "tracking_number": tracking_number,
        "status": shipment_status,
        "shipped_at": shipped_at,
        "eta": eta,
        "delivered_at": None,
        "last_event": last_events[shipment_status],
        "last_event_at": (today - timedelta(days=rng.randint(0, 2))).isoformat(),
    }


def _order_record(
    order_id: str,
    email_last4: str,
    item: dict[str, Any],
    today: date,
    status: str,
    delivered_days_ago: int | None,
    order_days_ago: int | None,
    flags: dict[str, Any] | None = None,
) -> dict[str, Any]:
    flags = flags or {}
    is_hygiene = bool(item.get("is_hygiene") or flags.get("is_hygiene"))
    if delivered_days_ago is not None:
        delivered_at = today - timedelta(days=delivered_days_ago)
        order_date = delivered_at - timedelta(days=3)
    else:
        delivered_at = None
        order_date = today - timedelta(days=int(order_days_ago or 0))
    return {
        "order_id": order_id,
        "email_last4": email_last4,
        "item_name": item["item_name"],
        "category": item["category"],
        "quantity": 1,
        "amount": float(item["amount"]),
        "order_date": order_date.isoformat(),
        "status": status,
        "delivered_at": _date_json(delivered_at),
        "is_final_sale": int(bool(item.get("is_final_sale") or flags.get("is_final_sale"))),
        "is_custom": int(bool(item.get("is_custom") or flags.get("is_custom"))),
        "is_hygiene": int(is_hygiene),
        "hygiene_opened": int(bool(flags.get("hygiene_opened"))) if is_hygiene else 0,
    }


def generate_seed_data(today: date) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(SEED)
    special_by_id = {item["order_id"]: item for item in SPECIAL_ORDERS}
    orders: list[dict[str, Any]] = []
    shipments: list[dict[str, Any]] = []

    for number in range(1001, 1201):
        order_id = f"ORD-{number}"
        if order_id in special_by_id:
            special = special_by_id[order_id]
            status = special.get("status", "delivered")
            item = special
            flags = {
                "is_final_sale": special.get("is_final_sale", False),
                "is_custom": special.get("is_custom", False),
                "is_hygiene": special.get("is_hygiene", False),
                "hygiene_opened": special.get("hygiene_opened", False),
            }
            order = _order_record(
                order_id=order_id,
                email_last4=special["email_last4"],
                item=item,
                today=today,
                status=status,
                delivered_days_ago=special.get("delivered_days_ago"),
                order_days_ago=special.get("order_days_ago"),
                flags=flags,
            )
            shipment = _shipment_for(
                order,
                rng,
                today,
                shipment_status=special.get("shipment_status"),
                eta_days=special.get("eta_days"),
            )
        else:
            statuses = rng.choices(
                ["delivered", "shipped", "processing", "cancelled"],
                weights=[75, 10, 7, 8],
            )
            status = statuses[0]
            item = rng.choice(ITEM_CATALOG)
            flags = {}
            if item.get("is_hygiene"):
                flags["hygiene_opened"] = rng.random() < 0.5
            order = _order_record(
                order_id=order_id,
                email_last4=f"{rng.randint(0, 9999):04d}",
                item=item,
                today=today,
                status=status,
                delivered_days_ago=rng.randint(0, 40) if status == "delivered" else None,
                order_days_ago=rng.randint(1, 8) if status != "delivered" else None,
                flags=flags,
            )
            shipment = _shipment_for(order, rng, today)

        orders.append(order)
        if shipment is not None:
            shipments.append(shipment)

    return orders, shipments
