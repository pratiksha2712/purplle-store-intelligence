"""
health.py — GET /health endpoint.
"""
from __future__ import annotations
import logging
from datetime import datetime, timezone, timedelta
from fastapi import APIRouter
from app.database import check_db_health, get_db
from app.models import HealthResponse, StoreHealthStatus

logger = logging.getLogger(__name__)
router = APIRouter()

STALE_FEED_MINUTES = 10


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    now = datetime.now(timezone.utc)
    db_health = check_db_health()
    stores: list[StoreHealthStatus] = []

    if db_health["status"] == "ok":
        try:
            with get_db() as conn:
                rows = conn.execute(
                    "SELECT store_id, last_event_ts, event_count FROM store_health"
                ).fetchall()
                for row in rows:
                    last_ts = row["last_event_ts"]
                    lag_min = None
                    warning = None
                    status = "ok"
                    if last_ts:
                        last_dt = datetime.fromisoformat(last_ts.replace("Z", "+00:00"))
                        lag_min = round((now - last_dt).total_seconds() / 60, 1)
                        if lag_min > STALE_FEED_MINUTES:
                            warning = "STALE_FEED"
                            status = "stale"
                    else:
                        status = "no_data"
                    stores.append(StoreHealthStatus(
                        store_id=row["store_id"],
                        status=status,
                        last_event_ts=last_ts,
                        lag_minutes=lag_min,
                        warning=warning,
                        event_count=row["event_count"],
                    ))
        except Exception as e:
            logger.error("Health check DB error: %s", e)

    overall = "ok" if db_health["status"] == "ok" and all(s.status != "stale" for s in stores) else "degraded"
    return HealthResponse(
        service="Store Intelligence API",
        status=overall,
        database=db_health,
        stores=stores,
        checked_at=now.isoformat(),
    )
