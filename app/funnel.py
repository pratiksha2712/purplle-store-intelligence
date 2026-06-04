"""
funnel.py — GET /stores/{id}/funnel endpoint.

Conversion funnel: Entry → Zone Visit → Billing Queue → Purchase
Session is the unit. Re-entries do NOT double-count a visitor.
"""

from __future__ import annotations
import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Optional
from fastapi import APIRouter, HTTPException, Query
from app.database import DatabaseUnavailableError, get_db
from app.models import FunnelResponse, FunnelStage
from app.pos_loader import get_pos_transactions_for_store

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/{store_id}/funnel", response_model=FunnelResponse)
def get_funnel(
    store_id: str,
    window_minutes: int = Query(default=1440),
) -> FunnelResponse:
    """
    Conversion funnel at session level.
    Re-entries share the same visitor_id → counted once per unique visitor_id.
    """
    now = datetime.now(timezone.utc)
    ws = (now - timedelta(minutes=window_minutes)).isoformat()
    we = now.isoformat()

    try:
        with get_db() as conn:
            # Stage 1: Unique customer entries (ENTRY only, not REENTRY = no double-count)
            entries = set(
                r["visitor_id"] for r in conn.execute(
                    "SELECT DISTINCT visitor_id FROM events WHERE store_id=? AND timestamp BETWEEN ? AND ? AND is_staff=0 AND event_type='ENTRY'",
                    (store_id, ws, we),
                ).fetchall()
            )

            # Stage 2: Entered at least one named zone
            zone_visitors = set(
                r["visitor_id"] for r in conn.execute(
                    "SELECT DISTINCT visitor_id FROM events WHERE store_id=? AND timestamp BETWEEN ? AND ? AND is_staff=0 AND event_type IN ('ZONE_ENTER','BILLING_QUEUE_JOIN') AND zone_id IS NOT NULL",
                    (store_id, ws, we),
                ).fetchall()
            )
            zone_visitors &= entries  # must also have entered

            # Stage 3: Reached billing zone
            billing_visitors = set(
                r["visitor_id"] for r in conn.execute(
                    "SELECT DISTINCT visitor_id FROM events WHERE store_id=? AND timestamp BETWEEN ? AND ? AND is_staff=0 AND event_type IN ('BILLING_QUEUE_JOIN','ZONE_ENTER') AND (metadata_json LIKE '%BILLING%' OR zone_id LIKE '%BILLING%')",
                    (store_id, ws, we),
                ).fetchall()
            )
            billing_visitors &= entries

            # Stage 4: Purchased (POS correlation within 5-min billing window)
            pos_txns = get_pos_transactions_for_store(store_id, ws, we)
            billing_events = conn.execute(
                "SELECT DISTINCT visitor_id, timestamp FROM events WHERE store_id=? AND timestamp BETWEEN ? AND ? AND is_staff=0 AND event_type IN ('BILLING_QUEUE_JOIN','ZONE_ENTER') AND (metadata_json LIKE '%BILLING%' OR zone_id LIKE '%BILLING%')",
                (store_id, ws, we),
            ).fetchall()

            converted: set[str] = set()
            for txn in pos_txns:
                txn_dt = datetime.fromisoformat(txn["transaction_ts"].replace("Z", "+00:00"))
                window_start_5m = (txn_dt - timedelta(minutes=5)).isoformat()
                for bv in billing_events:
                    if window_start_5m <= bv["timestamp"] <= txn["transaction_ts"]:
                        converted.add(bv["visitor_id"])
            converted &= entries

    except DatabaseUnavailableError as e:
        raise HTTPException(status_code=503, detail={"error": "database_unavailable"})

    n_entries = len(entries)
    n_zone = len(zone_visitors)
    n_billing = len(billing_visitors)
    n_converted = len(converted)

    def drop_off(prev: int, curr: int) -> float:
        return round((1 - curr / prev) * 100, 1) if prev > 0 else 0.0

    stages = [
        FunnelStage(stage="Entry",         count=n_entries,   drop_off_pct=0.0),
        FunnelStage(stage="Zone Visit",    count=n_zone,      drop_off_pct=drop_off(n_entries, n_zone)),
        FunnelStage(stage="Billing Queue", count=n_billing,   drop_off_pct=drop_off(n_zone, n_billing)),
        FunnelStage(stage="Purchase",      count=n_converted, drop_off_pct=drop_off(n_billing, n_converted)),
    ]
    return FunnelResponse(store_id=store_id, stages=stages, total_sessions=n_entries)
