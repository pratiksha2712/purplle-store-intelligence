"""
anomalies.py — GET /stores/{id}/anomalies endpoint.

Three anomaly detectors:
  1. BILLING_QUEUE_SPIKE: current queue depth > threshold
  2. CONVERSION_DROP: today's conversion rate significantly below 7-day average
  3. DEAD_ZONE: no zone visits in 30 minutes during open hours

Severity levels: INFO | WARN | CRITICAL
"""

from __future__ import annotations
import json
import logging
import uuid
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any
from fastapi import APIRouter, HTTPException
from app.database import DatabaseUnavailableError, get_db
from app.models import Anomaly, AnomaliesResponse
from app.pos_loader import get_pos_transactions_for_store

logger = logging.getLogger(__name__)
router = APIRouter()

# Thresholds
QUEUE_SPIKE_WARN = 3
QUEUE_SPIKE_CRITICAL = 6
CONVERSION_DROP_WARN = 0.20      # 20% drop vs 7-day avg
CONVERSION_DROP_CRITICAL = 0.40  # 40% drop
DEAD_ZONE_MINUTES = 30


class AnomalySeverity(str, Enum):
    INFO = "INFO"
    WARN = "WARN"
    CRITICAL = "CRITICAL"


# ─── Standalone testable detector functions ───────────────────────────────────
# These operate on raw event dicts (not DB) so unit tests can call them without
# a database. The router functions call _get_* helpers which query the DB and
# then delegate here.

def detect_queue_spike(
    events: list[dict[str, Any]],
    spike_threshold: int = QUEUE_SPIKE_WARN,
) -> list[dict[str, Any]]:
    """Detect BILLING_QUEUE_SPIKE from a list of event dicts."""
    anomalies = []
    for e in events:
        if e.get("is_staff"):
            continue
        if e.get("event_type") not in ("BILLING_QUEUE_JOIN", "QUEUE_JOINED"):
            continue
        depth = (e.get("metadata") or {}).get("queue_depth", 0) or 0
        if depth >= spike_threshold:
            severity = (
                AnomalySeverity.CRITICAL if depth >= QUEUE_SPIKE_CRITICAL
                else AnomalySeverity.WARN
            )
            anomalies.append({
                "anomaly_type": "BILLING_QUEUE_SPIKE",
                "severity": severity,
                "suggested_action": (
                    "Open additional billing counters or redirect customers to self-checkout."
                ),
                "detected_at": datetime.now(timezone.utc).isoformat(),
                "metadata": {"queue_depth": depth},
            })
    return anomalies


def detect_conversion_drop(
    today_rate: float,
    baseline_rate: float,
    drop_threshold: float = CONVERSION_DROP_WARN,
) -> list[dict[str, Any]]:
    """Detect CONVERSION_DROP comparing today_rate to baseline_rate."""
    if baseline_rate <= 0:
        return []
    drop = (baseline_rate - today_rate) / baseline_rate
    if drop < drop_threshold:
        return []
    severity = (
        AnomalySeverity.CRITICAL if drop >= CONVERSION_DROP_CRITICAL
        else AnomalySeverity.WARN
    )
    return [{
        "anomaly_type": "CONVERSION_DROP",
        "severity": severity,
        "suggested_action": (
            "Review staff deployment, check for long queues, inspect popular zone stock levels."
        ),
        "detected_at": datetime.now(timezone.utc).isoformat(),
        "metadata": {
            "today_rate": today_rate,
            "baseline_rate": baseline_rate,
            "drop_pct": round(drop * 100, 1),
        },
    }]


def detect_dead_zones(
    events: list[dict[str, Any]],
    dead_zone_minutes: int = DEAD_ZONE_MINUTES,
) -> list[dict[str, Any]]:
    """Detect DEAD_ZONE from a list of event dicts.

    A zone is dead if its most recent customer (non-staff) ZONE_ENTER event
    is older than dead_zone_minutes.
    """
    now = datetime.now(timezone.utc)
    threshold = now - timedelta(minutes=dead_zone_minutes)

    # Build last-seen per zone (customer events only)
    last_seen: dict[str, datetime] = {}
    for e in events:
        if e.get("is_staff"):
            continue
        if e.get("event_type") not in ("ZONE_ENTER", "ZONE_ENTERED", "zone_entered", "BILLING_QUEUE_JOIN"):
            continue
        zone_id = e.get("zone_id")
        if not zone_id:
            continue
        ts_str = e.get("timestamp") or e.get("event_time") or e.get("event_timestamp")
        if not ts_str:
            continue
        try:
            ts = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            if zone_id not in last_seen or ts > last_seen[zone_id]:
                last_seen[zone_id] = ts
        except (ValueError, TypeError):
            continue

    anomalies = []
    for zone_id, last_ts in last_seen.items():
        if last_ts < threshold:
            minutes_idle = int((now - last_ts).total_seconds() / 60)
            anomalies.append({
                "anomaly_type": "DEAD_ZONE",
                "zone_id": zone_id,
                "severity": AnomalySeverity.INFO,
                "suggested_action": (
                    "Check if zone signage is visible. Consider a promo display to drive foot traffic."
                ),
                "detected_at": now.isoformat(),
                "metadata": {"zone_id": zone_id, "minutes_idle": minutes_idle},
            })
    return anomalies


@router.get("/{store_id}/anomalies", response_model=AnomaliesResponse)
def get_anomalies(store_id: str) -> AnomaliesResponse:
    now = datetime.now(timezone.utc)
    anomalies: list[Anomaly] = []

    try:
        with get_db() as conn:
            # Guard: only run anomaly checks during store open hours + 30-min warmup
            if not _is_store_open(conn, store_id, now):
                return AnomaliesResponse(
                    store_id=store_id,
                    anomalies=[],
                    checked_at=now.isoformat(),
                )

            # Guard: require at least 30 minutes of data before firing anomalies
            first_event = conn.execute(
                "SELECT MIN(timestamp) as t FROM events WHERE store_id=? AND is_staff=0",
                (store_id,),
            ).fetchone()
            if first_event and first_event["t"]:
                first_dt = datetime.fromisoformat(first_event["t"].replace("Z", "+00:00"))
                if (now - first_dt).total_seconds() < 1800:
                    return AnomaliesResponse(
                        store_id=store_id,
                        anomalies=[],
                        checked_at=now.isoformat(),
                    )

            # --- 1. BILLING_QUEUE_SPIKE ---
            queue_depth = _get_current_queue_depth(conn, store_id)
            if queue_depth >= QUEUE_SPIKE_WARN:
                severity = "CRITICAL" if queue_depth >= QUEUE_SPIKE_CRITICAL else "WARN"
                anomalies.append(Anomaly(
                    anomaly_id=str(uuid.uuid4()),
                    anomaly_type="BILLING_QUEUE_SPIKE",
                    severity=severity,
                    description=f"Billing queue depth is {queue_depth} (WARN≥{QUEUE_SPIKE_WARN}, CRIT≥{QUEUE_SPIKE_CRITICAL})",
                    suggested_action="Open additional billing counters or redirect customers to self-checkout.",
                    detected_at=now.isoformat(),
                    metadata={"queue_depth": queue_depth},
                ))

            # --- 2. CONVERSION_DROP (requires 7-day history; skip gracefully if absent) ---
            today_rate  = _get_conversion_rate(conn, store_id, days_back=0)
            avg_7day    = _get_conversion_rate(conn, store_id, days_back=7)
            if avg_7day is not None and today_rate is not None and avg_7day > 0.01:
                drop = (avg_7day - today_rate) / avg_7day
                if drop >= CONVERSION_DROP_WARN:
                    severity = "CRITICAL" if drop >= CONVERSION_DROP_CRITICAL else "WARN"
                    anomalies.append(Anomaly(
                        anomaly_id=str(uuid.uuid4()),
                        anomaly_type="CONVERSION_DROP",
                        severity=severity,
                        description=f"Conversion {today_rate:.1%} is {drop:.0%} below 7-day avg {avg_7day:.1%}",
                        suggested_action="Review staff deployment, check for long queues, inspect popular zone stock levels.",
                        detected_at=now.isoformat(),
                        metadata={"today_rate": today_rate, "avg_7day": avg_7day, "drop_pct": round(drop * 100, 1)},
                    ))

            # --- 3. DEAD_ZONE (only fire during open hours, after 30-min warmup) ---
            dead_zones = _get_dead_zones(conn, store_id, now, minutes=DEAD_ZONE_MINUTES)
            for zone_id, zone_name, last_visit in dead_zones:
                idle_min = int((now - datetime.fromisoformat(
                    last_visit.replace("Z", "+00:00"))).total_seconds() / 60) if last_visit else DEAD_ZONE_MINUTES
                anomalies.append(Anomaly(
                    anomaly_id=str(uuid.uuid4()),
                    anomaly_type="DEAD_ZONE",
                    severity="INFO",
                    description=f"Zone '{zone_name or zone_id}' idle for {idle_min} minutes.",
                    suggested_action="Check if zone signage is visible. Consider a promo display to drive foot traffic.",
                    detected_at=now.isoformat(),
                    metadata={"zone_id": zone_id, "zone_name": zone_name,
                              "last_activity_ts": last_visit, "idle_minutes": idle_min},
                ))

    except DatabaseUnavailableError as e:
        raise HTTPException(status_code=503, detail={"error": "database_unavailable"})

    return AnomaliesResponse(
        store_id=store_id,
        anomalies=anomalies,
        checked_at=now.isoformat(),
    )


def _is_store_open(conn, store_id: str, now: datetime) -> bool:
    """
    Check if the store is currently in open hours.
    Reads open_hours from store_health if stored; defaults to 10:00–22:00.
    """
    try:
        import os, json as _json
        layout_path = os.environ.get("STORE_LAYOUT_PATH", "configs/store_layout.json")
        with open(layout_path) as f:
            layout = _json.load(f)
        oh = layout.get("open_hours", {"start": "10:00", "end": "22:00"})
        local_time = now.strftime("%H:%M")
        return oh["start"] <= local_time <= oh["end"]
    except Exception:
        local_time = now.strftime("%H:%M")
        return "10:00" <= local_time <= "22:00"


def _get_current_queue_depth(conn, store_id: str) -> int:
    """Count visitors currently in billing zone."""
    row = conn.execute(
        """
        SELECT COUNT(DISTINCT e_in.visitor_id) as depth
        FROM events e_in
        WHERE e_in.store_id = ?
          AND e_in.is_staff = 0
          AND e_in.event_type IN ('BILLING_QUEUE_JOIN', 'ZONE_ENTER')
          AND (e_in.metadata_json LIKE '%BILLING%' OR e_in.zone_id LIKE '%BILLING%')
          AND NOT EXISTS (
              SELECT 1 FROM events e_out
              WHERE e_out.visitor_id = e_in.visitor_id
                AND e_out.store_id = e_in.store_id
                AND e_out.event_type IN ('ZONE_EXIT', 'BILLING_QUEUE_ABANDON', 'EXIT')
                AND e_out.timestamp > e_in.timestamp
          )
        """,
        (store_id,),
    ).fetchone()
    return row["depth"] if row else 0


def _get_conversion_rate(conn, store_id: str, days_back: int) -> float | None:
    """
    Compute conversion rate for a given day offset.
    days_back=0 → today, days_back=7 → last 7 days average.
    """
    now = datetime.now(timezone.utc)
    if days_back == 0:
        ws = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
        we = now.isoformat()
    else:
        we = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
        ws = (now - timedelta(days=days_back)).replace(hour=0, minute=0, second=0, microsecond=0).isoformat()

    visitors_row = conn.execute(
        "SELECT COUNT(DISTINCT visitor_id) as n FROM events WHERE store_id=? AND timestamp BETWEEN ? AND ? AND is_staff=0 AND event_type='ENTRY'",
        (store_id, ws, we),
    ).fetchone()
    visitors = visitors_row["n"] if visitors_row else 0
    if visitors == 0:
        return None

    pos_txns = get_pos_transactions_for_store(store_id, ws, we)
    billing_events = conn.execute(
        "SELECT DISTINCT visitor_id, timestamp FROM events WHERE store_id=? AND timestamp BETWEEN ? AND ? AND is_staff=0 AND event_type IN ('BILLING_QUEUE_JOIN','ZONE_ENTER') AND (metadata_json LIKE '%BILLING%' OR zone_id LIKE '%BILLING%')",
        (store_id, ws, we),
    ).fetchall()

    converted: set[str] = set()
    for txn in pos_txns:
        txn_dt = datetime.fromisoformat(txn["transaction_ts"].replace("Z", "+00:00"))
        window_5m = (txn_dt - timedelta(minutes=5)).isoformat()
        for bv in billing_events:
            if window_5m <= bv["timestamp"] <= txn["transaction_ts"]:
                converted.add(bv["visitor_id"])

    return len(converted) / visitors


def _get_dead_zones(conn, store_id: str, now: datetime, minutes: int) -> list[tuple]:
    """
    Return list of (zone_id, zone_name, last_visit_ts) for zones with no activity
    in the last `minutes` minutes, but which had activity earlier today.
    """
    threshold = (now - timedelta(minutes=minutes)).isoformat()
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()

    rows = conn.execute(
        """
        SELECT zone_id,
               MAX(json_extract(metadata_json, '$.zone_name')) as zone_name,
               MAX(timestamp) as last_visit
        FROM events
        WHERE store_id = ?
          AND timestamp >= ?
          AND is_staff = 0
          AND event_type IN ('ZONE_ENTER', 'BILLING_QUEUE_JOIN')
          AND zone_id IS NOT NULL
        GROUP BY zone_id
        HAVING last_visit < ?
        """,
        (store_id, today_start, threshold),
    ).fetchall()
    return [(r["zone_id"], r["zone_name"], r["last_visit"]) for r in rows]
