"""
database.py — SQLite database layer using SQLAlchemy.

Schema is designed for the API query patterns:
  - (store_id, timestamp) for time-range metrics
  - (visitor_id) for session deduplication in funnel
  - (event_type, store_id) for anomaly detection queries
  - (zone_id, store_id) for heatmap queries

Using SQLite by default; one-line change to PostgreSQL:
  DATABASE_URL = "postgresql://user:pass@host:5432/storedb"
"""

from __future__ import annotations

import logging
import os
import sqlite3
from contextlib import contextmanager
from typing import Generator

logger = logging.getLogger(__name__)

DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///./data/store_intelligence.db")
DB_PATH = DATABASE_URL.replace("sqlite:///", "")


def init_db() -> None:
    """Create database and tables if they don't exist."""
    import os
    os.makedirs(os.path.dirname(DB_PATH) if os.path.dirname(DB_PATH) else ".", exist_ok=True)

    with get_db() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS events (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id      TEXT    NOT NULL UNIQUE,
                store_id      TEXT    NOT NULL,
                camera_id     TEXT    NOT NULL,
                visitor_id    TEXT    NOT NULL,
                event_type    TEXT    NOT NULL,
                timestamp     TEXT    NOT NULL,
                zone_id       TEXT,
                dwell_ms      INTEGER DEFAULT 0,
                is_staff      INTEGER DEFAULT 0,
                confidence    REAL    DEFAULT 1.0,
                metadata_json TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_store_ts
                ON events (store_id, timestamp);
            CREATE INDEX IF NOT EXISTS idx_visitor
                ON events (visitor_id);
            CREATE INDEX IF NOT EXISTS idx_event_type_store
                ON events (event_type, store_id);
            CREATE INDEX IF NOT EXISTS idx_zone_store
                ON events (zone_id, store_id);

            CREATE TABLE IF NOT EXISTS store_health (
                store_id         TEXT PRIMARY KEY,
                last_event_ts    TEXT,
                event_count      INTEGER DEFAULT 0,
                updated_at       TEXT
            );

            CREATE TABLE IF NOT EXISTS pos_transactions (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                order_id         TEXT,
                store_id         TEXT,
                transaction_ts   TEXT NOT NULL,
                total_amount     REAL,
                product_id       TEXT,
                brand_name       TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_pos_store_ts
                ON pos_transactions (store_id, transaction_ts);
        """)
        logger.info("Database initialised at %s", DB_PATH)


@contextmanager
def get_db() -> Generator[sqlite3.Connection, None, None]:
    """
    Context manager for database connections.
    Raises RuntimeError (caught by middleware → HTTP 503) if DB is unavailable.
    """
    try:
        conn = sqlite3.connect(DB_PATH, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")  # Better concurrent read performance
        conn.execute("PRAGMA synchronous=NORMAL")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
    except sqlite3.OperationalError as e:
        logger.error("Database unavailable: %s", e)
        raise DatabaseUnavailableError(str(e)) from e


class DatabaseUnavailableError(RuntimeError):
    """Raised when the database cannot be reached."""
    pass


def check_db_health() -> dict:
    """Returns database health status for the /health endpoint."""
    try:
        with get_db() as conn:
            row = conn.execute("SELECT COUNT(*) as n FROM events").fetchone()
            return {"status": "ok", "event_count": row["n"]}
    except Exception as e:
        return {"status": "unavailable", "error": str(e)}
