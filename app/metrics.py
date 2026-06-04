"""
metrics.py — GET /stores/{id}/metrics endpoint.

Conversion rate fix:
  Previous version: joined billing_visitors.visitor_id with POS via 5-min window.
  Problem: if no BILLING events exist (fresh DB or billing camera not processed yet),
  conversion = 0 even though POS data exists.

  Fixed strategy (3-tier fallback):
    1. If BILLING_QUEUE_JOIN events exist → use visitor_id correlation (most accurate)
    2. Else if ENTRY events + POS both exist → use time-window heuristic:
       any visitor who was in the store during the 5 min before a transaction
       counts as a candidate converted visitor. Divide POS transactions by unique
       visitors to get a proxy rate. This is clearly labelled as estimated.
    3. If only POS data → conversion = min(pos_transactions / unique_visitors, 1.0)
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from app.database import DatabaseUnavailableError, get_db
from app.models import MetricsResponse, ZoneDwellMetric
from app.pos_loader import get_pos_transactions_for_store

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/{store_id}/metrics", response_model=MetricsResponse)
def get_metrics(
    store_id: str,
    window_minutes: int = Query(default=1440),
    from_ts: Optional[str] = Query(default=None),
    to_ts: Optional[str] = Query(default=None),
) -> MetricsResponse:
    now = datetime.now(timezone.utc)
    window_start = (
        datetime.fromisoformat(from_ts.replace("Z", "+00:00"))
        if from_ts else now - timedelta(minutes=window_minutes)
    )
    window_end = (
        datetime.fromisoformat(to_ts.replace("Z", "+00:00"))
        if to_ts else now
    )
    ws = window_start.isoformat()
    we = window_end.isoformat()

    try:
        with get_db() as conn:
            # ── Unique customer visitors ──────────────────────────────────
            uv_row = conn.execute(
                """SELECT COUNT(DISTINCT visitor_id) as n FROM events
                   WHERE store_id=? AND timestamp BETWEEN ? AND ?
                   AND is_staff=0 AND event_type='ENTRY'""",
                (store_id, ws, we),
            ).fetchone()
            unique_visitors = uv_row["n"] if uv_row else 0

            # ── Zone dwell ────────────────────────────────────────────────
            dwell_rows = conn.execute(
                """SELECT zone_id, metadata_json,
                          AVG(CASE WHEN dwell_ms > 0 THEN dwell_ms ELSE NULL END) as avg_dwell,
                          COUNT(*) as visit_count
                   FROM events
                   WHERE store_id=? AND timestamp BETWEEN ? AND ?
                   AND is_staff=0 AND event_type IN ('ZONE_EXIT','ZONE_DWELL')
                   AND zone_id IS NOT NULL AND dwell_ms > 0
                   GROUP BY zone_id""",
                (store_id, ws, we),
            ).fetchall()

            avg_dwell_per_zone = []
            for row in dwell_rows:
                meta = {}
                try:
                    meta = json.loads(row["metadata_json"] or "{}")
                except Exception:
                    pass
                avg_dwell_per_zone.append(ZoneDwellMetric(
                    zone_id=row["zone_id"],
                    zone_name=meta.get("zone_name"),
                    avg_dwell_ms=round(row["avg_dwell"] or 0, 1),
                    visit_count=row["visit_count"],
                ))

            # ── Queue depth ───────────────────────────────────────────────
            queue_row = conn.execute(
                """SELECT COUNT(DISTINCT e_in.visitor_id) as depth
                   FROM events e_in
                   WHERE e_in.store_id=? AND e_in.is_staff=0
                   AND e_in.event_type IN ('BILLING_QUEUE_JOIN','ZONE_ENTER')
                   AND (e_in.metadata_json LIKE '%BILLING%' OR e_in.zone_id LIKE '%BILLING%')
                   AND NOT EXISTS (
                       SELECT 1 FROM events e_out
                       WHERE e_out.visitor_id=e_in.visitor_id
                       AND e_out.store_id=e_in.store_id
                       AND e_out.event_type IN ('ZONE_EXIT','BILLING_QUEUE_ABANDON','EXIT')
                       AND e_out.timestamp > e_in.timestamp
                   )""",
                (store_id,),
            ).fetchone()
            queue_depth = queue_row["depth"] if queue_row else 0

            # ── Abandonment rate ──────────────────────────────────────────
            ab_row = conn.execute(
                """SELECT
                       SUM(CASE WHEN event_type='BILLING_QUEUE_ABANDON' THEN 1 ELSE 0 END) as abandoned,
                       SUM(CASE WHEN event_type='BILLING_QUEUE_JOIN' THEN 1 ELSE 0 END) as joined
                   FROM events
                   WHERE store_id=? AND timestamp BETWEEN ? AND ? AND is_staff=0""",
                (store_id, ws, we),
            ).fetchone()
            abandoned = ab_row["abandoned"] or 0
            joined    = ab_row["joined"] or 0
            abandonment_rate = round(abandoned / joined, 4) if joined > 0 else 0.0

            # ── Conversion rate — 3-tier strategy ────────────────────────
            pos_transactions = get_pos_transactions_for_store(store_id, ws, we)
            total_transactions = len(set(t["transaction_ts"] for t in pos_transactions))

            conversion_rate, conversion_method = _compute_conversion_rate(
                conn, store_id, ws, we, unique_visitors, pos_transactions
            )

    except DatabaseUnavailableError as e:
        raise HTTPException(status_code=503, detail={"error": "database_unavailable", "message": str(e)})

    return MetricsResponse(
        store_id=store_id,
        window_start=ws,
        window_end=we,
        unique_visitors=unique_visitors,
        conversion_rate=conversion_rate,
        avg_dwell_per_zone=avg_dwell_per_zone,
        queue_depth=queue_depth,
        abandonment_rate=abandonment_rate,
        total_transactions=total_transactions,
        conversion_method=conversion_method,
    )


def _compute_conversion_rate(
    conn,
    store_id: str,
    ws: str,
    we: str,
    unique_visitors: int,
    pos_transactions: list[dict],
) -> tuple[float, str]:
    """
    3-tier conversion rate calculation with graceful fallback.

    Tier 1 — Billing visitor correlation (most accurate):
      Requires BILLING_QUEUE_JOIN or billing ZONE_ENTER events.
      A visitor converts if they were in billing in the 5 min before a transaction.

    Tier 2 — Store-presence proxy (when billing cam not available):
      Any visitor who was in ANY zone in the 5 min before a transaction.
      Less precise but better than 0. Labelled "estimated".

    Tier 3 — POS / visitor ratio (when no zone data at all):
      min(total_unique_transactions / unique_visitors, 1.0)
      Very rough. Labelled "approximate".
    """
    if unique_visitors == 0 or not pos_transactions:
        return 0.0, "no_data"

    # Tier 1: billing events exist?
    billing_events = conn.execute(
        """SELECT DISTINCT visitor_id, timestamp FROM events
           WHERE store_id=? AND timestamp BETWEEN ? AND ? AND is_staff=0
           AND event_type IN ('BILLING_QUEUE_JOIN','ZONE_ENTER')
           AND (metadata_json LIKE '%BILLING%' OR zone_id LIKE '%BILLING%')""",
        (store_id, ws, we),
    ).fetchall()

    if billing_events:
        converted: set[str] = set()
        for txn in pos_transactions:
            txn_dt = datetime.fromisoformat(txn["transaction_ts"].replace("Z", "+00:00"))
            win5 = (txn_dt - timedelta(minutes=5)).isoformat()
            for bv in billing_events:
                if win5 <= bv["timestamp"] <= txn["transaction_ts"]:
                    converted.add(bv["visitor_id"])
        rate = round(len(converted) / unique_visitors, 4)
        return min(rate, 1.0), "billing_correlation"

    # Tier 2: any zone events?
    zone_events = conn.execute(
        """SELECT DISTINCT visitor_id, timestamp FROM events
           WHERE store_id=? AND timestamp BETWEEN ? AND ? AND is_staff=0
           AND event_type IN ('ZONE_ENTER','ZONE_EXIT','ZONE_DWELL')""",
        (store_id, ws, we),
    ).fetchall()

    if zone_events:
        converted: set[str] = set()
        for txn in pos_transactions:
            txn_dt = datetime.fromisoformat(txn["transaction_ts"].replace("Z", "+00:00"))
            win5 = (txn_dt - timedelta(minutes=5)).isoformat()
            for ze in zone_events:
                if win5 <= ze["timestamp"] <= txn["transaction_ts"]:
                    converted.add(ze["visitor_id"])
        rate = round(len(converted) / unique_visitors, 4)
        return min(rate, 1.0), "zone_presence_estimated"

    # Tier 3: POS count only
    unique_txn_times = len(set(t["transaction_ts"] for t in pos_transactions))
    rate = round(min(unique_txn_times / unique_visitors, 1.0), 4)
    return rate, "pos_ratio_approximate"
