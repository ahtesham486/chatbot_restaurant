"""
Order database layer.
- Default: SQLite (restaurant_orders.db) — no setup needed, works immediately
- Optional: Supabase by setting SUPABASE_URL + SUPABASE_KEY in .env

Stores all orders with line items, status, and timestamps.
"""
import json
import logging
import os
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip()
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "").strip()
SQLITE_DB_PATH = "restaurant_orders.db"

# ─── SQLite Backend ───────────────────────────────────────────────────────────

def _get_sqlite_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(SQLITE_DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_sqlite_db() -> None:
    """Create tables if they don't exist."""
    conn = _get_sqlite_conn()
    with conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS orders (
                order_id     TEXT PRIMARY KEY,
                restaurant_id TEXT NOT NULL,
                phone_number TEXT NOT NULL,
                items        TEXT NOT NULL,
                total        REAL NOT NULL,
                order_type   TEXT DEFAULT 'dine_in',
                status       TEXT DEFAULT 'pending',
                notes        TEXT DEFAULT '',
                created_at   TEXT NOT NULL,
                updated_at   TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_phone ON orders (phone_number);
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_restaurant ON orders (restaurant_id);
        """)
    conn.close()
    logger.info(f"SQLite DB initialised at {SQLITE_DB_PATH}")


# ─── Order functions ──────────────────────────────────────────────────────────

def generate_order_id() -> str:
    """Generate a short, human-readable order ID."""
    return "GF" + uuid.uuid4().hex[:6].upper()


def create_order(
    restaurant_id: str,
    phone_number: str,
    items: list,
    total: float,
    order_type: str = "dine_in",
    notes: str = "",
) -> dict:
    """
    Persist a new order and return the order record.
    items: list of dicts [{item_id, name, price, quantity}, ...]
    """
    order_id = generate_order_id()
    now = datetime.utcnow().isoformat()

    order = {
        "order_id": order_id,
        "restaurant_id": restaurant_id,
        "phone_number": phone_number,
        "items": items,
        "total": total,
        "order_type": order_type,
        "status": "confirmed",
        "notes": notes,
        "created_at": now,
        "updated_at": now,
    }

    if SUPABASE_URL and SUPABASE_KEY:
        try:
            return _create_order_supabase(order)
        except Exception as e:
            logger.error(f"Supabase order creation failed: {e}. Falling back to SQLite.")

    return _create_order_sqlite(order)


def _create_order_sqlite(order: dict) -> dict:
    conn = _get_sqlite_conn()
    with conn:
        conn.execute(
            """INSERT INTO orders
               (order_id, restaurant_id, phone_number, items, total, order_type, status, notes, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                order["order_id"],
                order["restaurant_id"],
                order["phone_number"],
                json.dumps(order["items"]),
                order["total"],
                order["order_type"],
                order["status"],
                order["notes"],
                order["created_at"],
                order["updated_at"],
            ),
        )
    conn.close()
    logger.info(f"Order {order['order_id']} saved to SQLite")
    return order


def _create_order_supabase(order: dict) -> dict:
    from supabase import create_client
    sb = create_client(SUPABASE_URL, SUPABASE_KEY)
    data = {**order, "items": json.dumps(order["items"])}
    result = sb.table("orders").insert(data).execute()
    logger.info(f"Order {order['order_id']} saved to Supabase")
    return order


def get_order(order_id: str, restaurant_id: str) -> Optional[dict]:
    """Retrieve an order by ID."""
    if SUPABASE_URL and SUPABASE_KEY:
        try:
            return _get_order_supabase(order_id, restaurant_id)
        except Exception as e:
            logger.error(f"Supabase get_order failed: {e}")

    return _get_order_sqlite(order_id, restaurant_id)


def _get_order_sqlite(order_id: str, restaurant_id: str) -> Optional[dict]:
    conn = _get_sqlite_conn()
    row = conn.execute(
        "SELECT * FROM orders WHERE order_id = ? AND restaurant_id = ?",
        (order_id, restaurant_id),
    ).fetchone()
    conn.close()
    if row:
        record = dict(row)
        record["items"] = json.loads(record["items"])
        return record
    return None


def _get_order_supabase(order_id: str, restaurant_id: str) -> Optional[dict]:
    from supabase import create_client
    sb = create_client(SUPABASE_URL, SUPABASE_KEY)
    result = sb.table("orders").select("*").eq("order_id", order_id).eq("restaurant_id", restaurant_id).execute()
    if result.data:
        record = result.data[0]
        record["items"] = json.loads(record["items"]) if isinstance(record["items"], str) else record["items"]
        return record
    return None


def update_order_status(order_id: str, status: str) -> bool:
    """Update the status of an order (confirmed, preparing, ready, completed, cancelled)."""
    now = datetime.utcnow().isoformat()

    if SUPABASE_URL and SUPABASE_KEY:
        try:
            from supabase import create_client
            sb = create_client(SUPABASE_URL, SUPABASE_KEY)
            sb.table("orders").update({"status": status, "updated_at": now}).eq("order_id", order_id).execute()
            return True
        except Exception as e:
            logger.error(f"Supabase update_status failed: {e}")

    conn = _get_sqlite_conn()
    with conn:
        conn.execute(
            "UPDATE orders SET status = ?, updated_at = ? WHERE order_id = ?",
            (status, now, order_id),
        )
    conn.close()
    return True


def get_recent_orders_for_phone(phone_number: str, restaurant_id: str, limit: int = 3) -> List[dict]:
    """Fetch the most recent orders for a customer."""
    conn = _get_sqlite_conn()
    rows = conn.execute(
        """SELECT * FROM orders WHERE phone_number = ? AND restaurant_id = ?
           ORDER BY created_at DESC LIMIT ?""",
        (phone_number, restaurant_id, limit),
    ).fetchall()
    conn.close()
    orders = []
    for row in rows:
        record = dict(row)
        record["items"] = json.loads(record["items"])
        orders.append(record)
    return orders
