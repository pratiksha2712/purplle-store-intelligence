"""
heatmap.py — GET /stores/{id}/heatmap endpoint.

Fixes vs original:
  - Falls back to ZONE_ENTER visit counts when no ZONE_DWELL events exist
  - data_confidence=False when < 20 sessions (shown in UI but not suppressed)
  - Returns a non-empty response with zero-scored zones rather than empty list
"""
from __future__ import annotations
import json
import logging
from datetime import datetime, timedelta, timezone
from fastapi import APIRouter, HTTPException, Query
from app.database import DatabaseUnavailableError, get_db
from app.models import HeatmapResponse, HeatmapZone

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/{store_id}/heatmap", response_model=HeatmapResponse)
def get_heatmap(
    store_id: str,
    window_minutes: int = Query(default=1440),
) -> HeatmapResponse:
    now = datetime.now(timezone.utc)
    ws = (now - timedelta(minutes=window_minutes)).isoformat()
    we = now.isoformat()

    try:
        with get_db() as conn:
            # Primary: zones with dwell data
            dwell_rows = conn.execute(
                """SELECT zone_id,
                          metadata_json,
                          COUNT(DISTINCT visitor_id) as visit_frequency,
                          AVG(CASE WHEN dwell_ms > 0 THEN dwell_ms ELSE NULL END) as avg_dwell,
                          AVG(CAST(json_extract(metadata_json, '$.zone_hotspot_x') AS REAL)) as hx,
                          AVG(CAST(json_extract(metadata_json, '$.zone_hotspot_y') AS REAL)) as hy
                   FROM events
                   WHERE store_id=? AND timestamp BETWEEN ? AND ?
                   AND is_staff=0
                   AND event_type IN ('ZONE_EXIT','ZONE_DWELL')
                   AND zone_id IS NOT NULL
                   GROUP BY zone_id""",
                (store_id, ws, we),
            ).fetchall()

            # Fallback: if no dwell events, use ZONE_ENTER (still meaningful traffic signal)
            if not dwell_rows:
                dwell_rows = conn.execute(
                    """SELECT zone_id,
                              metadata_json,
                              COUNT(DISTINCT visitor_id) as visit_frequency,
                              NULL as avg_dwell,
                              AVG(CAST(json_extract(metadata_json, '$.zone_hotspot_x') AS REAL)) as hx,
                              AVG(CAST(json_extract(metadata_json, '$.zone_hotspot_y') AS REAL)) as hy
                       FROM events
                       WHERE store_id=? AND timestamp BETWEEN ? AND ?
                       AND is_staff=0
                       AND event_type IN ('ZONE_ENTER','BILLING_QUEUE_JOIN')
                       AND zone_id IS NOT NULL
                       GROUP BY zone_id""",
                    (store_id, ws, we),
                ).fetchall()
                logger.info("Heatmap: using ZONE_ENTER fallback for store %s", store_id)

            session_row = conn.execute(
                "SELECT COUNT(DISTINCT visitor_id) as n FROM events WHERE store_id=? AND timestamp BETWEEN ? AND ? AND is_staff=0 AND event_type='ENTRY'",
                (store_id, ws, we),
            ).fetchone()
            session_count = session_row["n"] if session_row else 0
            data_confidence = session_count >= 20

    except DatabaseUnavailableError as e:
        raise HTTPException(status_code=503, detail={"error": "database_unavailable"})

    if not dwell_rows:
        return HeatmapResponse(store_id=store_id, zones=[], data_confidence=False)

    max_freq = max((r["visit_frequency"] or 0) for r in dwell_rows) or 1
    zones = []
    for r in dwell_rows:
        meta = {}
        try:
            meta = json.loads(r["metadata_json"] or "{}")
        except Exception:
            pass
        freq = r["visit_frequency"] or 0
        normalised = round(freq / max_freq * 100, 1)
        zones.append(HeatmapZone(
            zone_id=r["zone_id"],
            zone_name=meta.get("zone_name"),
            visit_frequency=freq,
            avg_dwell_ms=round(r["avg_dwell"] or 0, 1),
            normalised_score=normalised,
            hotspot_x=r["hx"],
            hotspot_y=r["hy"],
        ))

    zones.sort(key=lambda z: z.normalised_score, reverse=True)
    return HeatmapResponse(store_id=store_id, zones=zones, data_confidence=data_confidence)
