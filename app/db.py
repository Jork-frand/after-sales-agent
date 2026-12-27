from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterator

from app.seed import generate_seed_data

DEMO_TODAY = date(2026, 12, 26)

SCHEMA = """
CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    email_last4 TEXT NOT NULL,
    item_name TEXT NOT NULL,
    category TEXT NOT NULL,
    quantity INTEGER NOT NULL DEFAULT 1,
    amount REAL NOT NULL,
    order_date TEXT NOT NULL,
    status TEXT NOT NULL,
    delivered_at TEXT,
    is_final_sale INTEGER NOT NULL DEFAULT 0,
    is_custom INTEGER NOT NULL DEFAULT 0,
    is_hygiene INTEGER NOT NULL DEFAULT 0,
    hygiene_opened INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS shipments (
    order_id TEXT PRIMARY KEY,
    carrier TEXT NOT NULL,
    tracking_number TEXT NOT NULL,
    status TEXT NOT NULL,
    shipped_at TEXT NOT NULL,
    eta TEXT,
    delivered_at TEXT,
    last_event TEXT NOT NULL,
    last_event_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tickets (
    ticket_id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id TEXT NOT NULL,
    issue_type TEXT NOT NULL,
    summary TEXT NOT NULL,
    priority TEXT NOT NULL,
    needs_human INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'open',
    idempotency_key TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);
"""

INSERT_ORDER = """
INSERT INTO orders (
    order_id, email_last4, item_name, category, quantity, amount,
    order_date, status, delivered_at, is_final_sale, is_custom,
    is_hygiene, hygiene_opened
) VALUES (
    :order_id, :email_last4, :item_name, :category, :quantity, :amount,
    :order_date, :status, :delivered_at, :is_final_sale, :is_custom,
    :is_hygiene, :hygiene_opened
)
"""

INSERT_SHIPMENT = """
INSERT INTO shipments (
    order_id, carrier, tracking_number, status, shipped_at, eta,
    delivered_at, last_event, last_event_at
) VALUES (
    :order_id, :carrier, :tracking_number, :status, :shipped_at, :eta,
    :delivered_at, :last_event, :last_event_at
)
"""


class Database:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=5.0)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
        finally:
            connection.close()

    def initialize(self, today: date | None = None) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.executescript(SCHEMA)
            connection.commit()
            count = connection.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
            if count == 0:
                orders, shipments = generate_seed_data(today or DEMO_TODAY)
                connection.executemany(INSERT_ORDER, orders)
                connection.executemany(INSERT_SHIPMENT, shipments)
                connection.commit()

    def count_orders(self) -> int:
        with self.connect() as connection:
            return int(connection.execute("SELECT COUNT(*) FROM orders").fetchone()[0])

    def count_shipments(self) -> int:
        with self.connect() as connection:
            return int(connection.execute("SELECT COUNT(*) FROM shipments").fetchone()[0])

    def count_tickets(self) -> int:
        with self.connect() as connection:
            return int(connection.execute("SELECT COUNT(*) FROM tickets").fetchone()[0])

    def get_order(self, order_id: str) -> dict | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM orders WHERE order_id = ?", (order_id,)
            ).fetchone()
            return dict(row) if row is not None else None

    def get_shipment(self, order_id: str) -> dict | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM shipments WHERE order_id = ?", (order_id,)
            ).fetchone()
            return dict(row) if row is not None else None

    def create_ticket(
        self,
        order_id: str,
        issue_type: str,
        summary: str,
        priority: str,
        needs_human: bool,
        idempotency_key: str,
    ) -> tuple[dict, bool]:
        created_at = datetime.now(timezone.utc).isoformat()
        with self.connect() as connection:
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO tickets (
                    order_id, issue_type, summary, priority, needs_human,
                    status, idempotency_key, created_at
                ) VALUES (?, ?, ?, ?, ?, 'open', ?, ?)
                """,
                (
                    order_id,
                    issue_type,
                    summary,
                    priority,
                    int(bool(needs_human)),
                    idempotency_key,
                    created_at,
                ),
            )
            reused = cursor.rowcount == 0
            row = connection.execute(
                "SELECT * FROM tickets WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            connection.commit()
            if row is None:
                raise RuntimeError("ticket insert failed without an existing row")
            return dict(row), reused
