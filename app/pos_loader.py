"""
pos_loader.py — Load POS transactions from CSV into the database and memory.

The real CSV schema: order_id, order_date, order_time, store_id, product_id, brand_name, total_amount
Multiple rows share the same timestamp = one basket/transaction.
"""
from __future__ import annotations
import csv
import logging
import os
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)

# In-memory cache: store_id → list of transaction records
_POS_CACHE: dict[str, list[dict]] = {}

POS_CSV_PATH = os.environ.get("POS_CSV_PATH", "data/pos_transactions.csv")


def load_pos_transactions(csv_path: Optional[str] = None) -> None:
    """Load POS CSV into database and memory cache."""
    path = csv_path or POS_CSV_PATH
    if not os.path.exists(path):
        logger.warning("POS CSV not found at %s — conversion rate will be 0", path)
        return

    _POS_CACHE.clear()

    from app.database import get_db
    with get_db() as conn:
        conn.execute("DELETE FROM pos_transactions")
        rows_loaded = 0
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                store_id = row.get("store_id", "").strip()
                order_date = row.get("order_date", "").strip()
                order_time = row.get("order_time", "").strip()
                total_amount = float(row.get("total_amount", 0) or 0)
                product_id = row.get("product_id", "").strip()
                brand_name = row.get("brand_name", "").strip()
                order_id = row.get("order_id", "").strip()

                # Parse timestamp: "10-04-2026" + "12:15:05" → ISO
                try:
                    dt = datetime.strptime(f"{order_date} {order_time}", "%d-%m-%Y %H:%M:%S")
                    dt = dt.replace(tzinfo=timezone.utc)
                    ts = dt.isoformat()
                except ValueError:
                    ts = datetime.now(timezone.utc).isoformat()

                conn.execute(
                    "INSERT INTO pos_transactions (order_id, store_id, transaction_ts, total_amount, product_id, brand_name) VALUES (?,?,?,?,?,?)",
                    (order_id, store_id, ts, total_amount, product_id, brand_name),
                )

                if store_id not in _POS_CACHE:
                    _POS_CACHE[store_id] = []
                _POS_CACHE[store_id].append({
                    "order_id": order_id,
                    "transaction_ts": ts,
                    "total_amount": total_amount,
                    "brand_name": brand_name,
                })
                rows_loaded += 1

    logger.info("Loaded %d POS rows for stores: %s", rows_loaded, list(_POS_CACHE.keys()))


def get_pos_transactions_for_store(
    store_id: str,
    from_ts: str,
    to_ts: str,
) -> list[dict]:
    """Return POS transactions for a store in a time window."""
    all_txns = _POS_CACHE.get(store_id, [])
    return [t for t in all_txns if from_ts <= t["transaction_ts"] <= to_ts]
