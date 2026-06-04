"""
ingestion.py — POST /events/ingest endpoint.

Key requirements:
  - Idempotent by event_id: same event ingested twice = only stored once
  - Partial success: malformed events return errors but don't block valid ones
  - Accepts up to 500 events per batch
  - Validates against both PDF spec and sample_events schemas
  - Normalises to canonical InternalEvent schema before storage
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from app.database import DatabaseUnavailableError, get_db
from app.models import EventIn, IngestRequest, IngestResponse, InternalEvent
from app.sse import event_bus

logger = logging.getLogger(__name__)
router = APIRouter()

# Map sample_events event_type strings to canonical
EVENT_TYPE_NORMALISE = {
    "entry": "ENTRY",
    "exit": "EXIT",
    "zone_entered": "ZONE_ENTER",
    "zone_exited": "ZONE_EXIT",
    "queue_completed": "ZONE_EXIT",
    "queue_abandoned": "BILLING_QUEUE_ABANDON",
    # Already canonical
    "ENTRY": "ENTRY",
    "EXIT": "EXIT",
    "ZONE_ENTER": "ZONE_ENTER",
    "ZONE_EXIT": "ZONE_EXIT",
    "ZONE_DWELL": "ZONE_DWELL",
    "BILLING_QUEUE_JOIN": "BILLING_QUEUE_JOIN",
    "BILLING_QUEUE_ABANDON": "BILLING_QUEUE_ABANDON",
    "REENTRY": "REENTRY",
}

VALID_EVENT_TYPES = set(EVENT_TYPE_NORMALISE.values())


def _normalise_store_id(raw: str) -> str:
    """Normalise store_code "store_1076" → "ST1076", or pass through."""
    if raw and raw.startswith("store_"):
        return "ST" + raw[6:]
    return raw or "UNKNOWN"


def _normalise_visitor_id(event: EventIn) -> str:
    """Extract visitor_id from whichever field is present."""
    if event.visitor_id:
        return event.visitor_id
    if event.id_token:
        return event.id_token
    if event.track_id is not None:
        return f"VIS_{event.track_id}"
    return f"VIS_{uuid.uuid4().hex[:8]}"


def _normalise_timestamp(event: EventIn) -> str:
    """Return the first non-None timestamp field."""
    return (
        event.timestamp
        or event.event_timestamp
        or event.event_time
        or event.queue_join_ts
        or datetime.now(timezone.utc).isoformat()
    )


def _normalise_event(event_in: EventIn) -> InternalEvent:
    """Convert EventIn (flexible) to InternalEvent (canonical)."""
    event_type = EVENT_TYPE_NORMALISE.get(event_in.event_type, event_in.event_type.upper())
    if event_type not in VALID_EVENT_TYPES:
        raise ValueError(f"Unknown event_type: {event_in.event_type!r}")

    store_id = _normalise_store_id(
        event_in.store_id or event_in.store_code or "UNKNOWN"
    )
    visitor_id = _normalise_visitor_id(event_in)
    timestamp = _normalise_timestamp(event_in)
    event_id = (
        event_in.event_id
        or event_in.queue_event_id
        or str(uuid.uuid4())
    )

    # dwell_ms: prefer explicit field, fall back to wait_seconds conversion
    dwell_ms = event_in.dwell_ms or 0
    if dwell_ms == 0 and event_in.wait_seconds:
        dwell_ms = event_in.wait_seconds * 1000

    # Build metadata (merge top-level extended fields into metadata dict)
    meta = event_in.metadata or {}
    meta_dict = meta.model_dump() if hasattr(meta, "model_dump") else dict(meta)

    meta_dict.update({
        k: v for k, v in {
            "gender_pred": event_in.gender_pred or event_in.gender,
            "age_pred": event_in.age_pred or event_in.age,
            "age_bucket": event_in.age_bucket,
            "group_id": event_in.group_id,
            "group_size": event_in.group_size,
            "is_face_hidden": event_in.is_face_hidden,
            "zone_hotspot_x": event_in.zone_hotspot_x,
            "zone_hotspot_y": event_in.zone_hotspot_y,
            "zone_name": event_in.zone_name,
            "zone_type": event_in.zone_type,
            "is_revenue_zone": event_in.is_revenue_zone,
            "queue_event_id": event_in.queue_event_id,
            "queue_join_ts": event_in.queue_join_ts,
            "queue_served_ts": event_in.queue_served_ts,
            "queue_exit_ts": event_in.queue_exit_ts,
            "wait_seconds": event_in.wait_seconds,
            "queue_position_at_join": event_in.queue_position_at_join,
            "abandoned": event_in.abandoned,
        }.items() if v is not None
    })

    from app.models import EventMetadata
    return InternalEvent(
        event_id=event_id,
        store_id=store_id,
        camera_id=event_in.camera_id or "CAM_UNKNOWN",
        visitor_id=visitor_id,
        event_type=event_type,
        timestamp=timestamp,
        zone_id=event_in.zone_id,
        dwell_ms=dwell_ms,
        is_staff=event_in.is_staff,
        confidence=event_in.confidence,
        metadata=EventMetadata(**meta_dict),
    )


@router.post("/ingest", response_model=IngestResponse)
async def ingest_events(request_body: IngestRequest, request: Request) -> IngestResponse:
    """
    Ingest a batch of events (up to 500).

    Idempotent by event_id: re-submitting the same event_id is a no-op.
    Returns partial success: accepted/rejected/duplicate counts + per-error details.

    Raises 503 if database is unavailable (not 500 — this is operational, not a bug).
    """
    trace_id = getattr(request.state, "trace_id", "unknown")
    accepted = 0
    rejected = 0
    duplicate = 0
    errors: list[dict] = []

    try:
        with get_db() as conn:
            for i, event_in in enumerate(request_body.events):
                try:
                    internal = _normalise_event(event_in)
                except Exception as e:
                    rejected += 1
                    errors.append({
                        "index": i,
                        "event_id": getattr(event_in, "event_id", None),
                        "error": str(e),
                    })
                    continue

                # Idempotency: check if event_id already exists
                existing = conn.execute(
                    "SELECT id FROM events WHERE event_id = ?",
                    (internal.event_id,),
                ).fetchone()

                if existing:
                    duplicate += 1
                    continue

                meta_json = internal.metadata.model_dump_json() if internal.metadata else "{}"

                conn.execute(
                    """
                    INSERT INTO events
                        (event_id, store_id, camera_id, visitor_id, event_type,
                         timestamp, zone_id, dwell_ms, is_staff, confidence, metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        internal.event_id,
                        internal.store_id,
                        internal.camera_id,
                        internal.visitor_id,
                        internal.event_type,
                        internal.timestamp,
                        internal.zone_id,
                        internal.dwell_ms,
                        1 if internal.is_staff else 0,
                        internal.confidence,
                        meta_json,
                    ),
                )

                # Update store health tracker
                conn.execute(
                    """
                    INSERT INTO store_health (store_id, last_event_ts, event_count, updated_at)
                    VALUES (?, ?, 1, ?)
                    ON CONFLICT(store_id) DO UPDATE SET
                        last_event_ts = MAX(last_event_ts, excluded.last_event_ts),
                        event_count = event_count + 1,
                        updated_at = excluded.updated_at
                    """,
                    (
                        internal.store_id,
                        internal.timestamp,
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )

                accepted += 1

                # Broadcast to SSE subscribers
                await event_bus.publish(
                    internal.store_id,
                    {
                        "event_type": internal.event_type,
                        "store_id": internal.store_id,
                        "visitor_id": internal.visitor_id,
                        "timestamp": internal.timestamp,
                        "zone_id": internal.zone_id,
                    },
                )

    except DatabaseUnavailableError as e:
        logger.error("Database unavailable trace_id=%s: %s", trace_id, e)
        raise HTTPException(
            status_code=503,
            detail={
                "error": "database_unavailable",
                "message": "The database is temporarily unavailable. Please retry.",
                "trace_id": trace_id,
            },
        )

    logger.info(
        "Ingest complete trace_id=%s: accepted=%d rejected=%d duplicate=%d",
        trace_id, accepted, rejected, duplicate,
    )

    return IngestResponse(
        accepted=accepted,
        rejected=rejected,
        duplicate=duplicate,
        errors=errors,
    )
