from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.db import Database  # noqa: E402


def main() -> None:
    settings = Settings()
    db = Database(settings.db_path)
    db.initialize(settings.demo_today)
    print(f"Database: {settings.db_path}")
    print(f"orders: {db.count_orders()}")
    print(f"shipments: {db.count_shipments()}")
    print(f"tickets: {db.count_tickets()}")


if __name__ == "__main__":
    main()
