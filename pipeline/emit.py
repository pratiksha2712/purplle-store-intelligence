"""
emit.py — Event schema construction and JSONL emission.

Defines the canonical internal event schema and emitters for all 8 event types.
Also defines adapters for the two input schemas:
  1. PDF spec schema (event_id, visitor_id, event_type: ZONE_DWELL, etc.)
  2. sample_events.jsonl schema (id_token, event_type: zone_entered, etc.)

The ingest API normalises both to the canonical schema on receipt.

Schema design rationale (CHOICES.md §2):
The sample_events.jsonl uses richer per-event schemas with additional demographic
fields (gender_pred, age_pred, group_id) that are not in the PDF spec. Including
these in the canonical schema future-proofs the API for demographic analytics
(conversion by age/gender, group behaviour). The extra fields are nullable so
existing code that doesn't emit them is not broken.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Canonical event schema (internal)
# ---------------------------------------------------------------------------

def make_event(
    store_id: str,
    camera_id: str,
    visitor_id: str,
    event_type: str,
    timestamp: str,
    zone_id: Optional[str] = None,
    dwell_ms: int = 0,
    is_staff: bool = False,
    confidence: float = 1.0,
    queue_depth: Optional[int] = None,
    sku_zone: Optional[str] = None,
    session_seq: int = 0,
    # Extended fields from sample_events schema
    gender_pred: Optional[str] = None,
    age_pred: Optional[int] = None,
    age_bucket: Optional[str] = None,
    group_id: Optional[str] = None,
    group_size: Optional[int] = None,
    is_face_hidden: bool = False,
    zone_hotspot_x: Optional[float] = None,
    zone_hotspot_y: Optional[float] = None,
    zone_name: Optional[str] = None,
    zone_type: Optional[str] = None,
    is_revenue_zone: Optional[bool] = None,
    # Queue-specific
    queue_event_id: Optional[str] = None,
    queue_join_ts: Optional[str] = None,
    queue_served_ts: Optional[str] = None,
    queue_exit_ts: Optional[str] = None,
    wait_seconds: Optional[int] = None,
    queue_position_at_join: Optional[int] = None,
    abandoned: Optional[bool] = None,
) -> dict[str, Any]:
    """Build a canonical event dict. All fields are included; optional ones default to None."""
    return {
        "event_id": str(uuid.uuid4()),
        "store_id": store_id,
        "camera_id": camera_id,
        "visitor_id": visitor_id,
        "event_type": event_type,
        "timestamp": timestamp,
        "zone_id": zone_id,
        "dwell_ms": dwell_ms,
        "is_staff": is_staff,
        "confidence": round(confidence, 4),
        "metadata": {
            "queue_depth": queue_depth,
            "sku_zone": sku_zone,
            "session_seq": session_seq,
            # Extended
            "gender_pred": gender_pred,
            "age_pred": age_pred,
            "age_bucket": age_bucket,
            "group_id": group_id,
            "group_size": group_size,
            "is_face_hidden": is_face_hidden,
            "zone_hotspot_x": zone_hotspot_x,
            "zone_hotspot_y": zone_hotspot_y,
            "zone_name": zone_name,
            "zone_type": zone_type,
            "is_revenue_zone": is_revenue_zone,
            # Queue
            "queue_event_id": queue_event_id,
            "queue_join_ts": queue_join_ts,
            "queue_served_ts": queue_served_ts,
            "queue_exit_ts": queue_exit_ts,
            "wait_seconds": wait_seconds,
            "queue_position_at_join": queue_position_at_join,
            "abandoned": abandoned,
        },
    }


# ---------------------------------------------------------------------------
# Convenience emitters for each event type
# ---------------------------------------------------------------------------

class EventEmitter:
    """
    Stateful event emitter for a single store + camera session.

    Tracks per-visitor session sequence numbers, zone dwell timers,
    and queue state.
    """

    def __init__(
        self,
        store_id: str,
        camera_id: str,
        clip_start_time: datetime,
        fps: float,
        output_path: Optional[str] = None,
    ) -> None:
        self.store_id = store_id
        self.camera_id = camera_id
        self.clip_start_time = clip_start_time
        self.fps = fps
        self.output_path = output_path
        self._output_file = None

        # Per-visitor state
        self._session_seq: dict[str, int] = {}       # visitor_id → seq counter
        self._zone_enter_ts: dict[tuple, float] = {} # (visitor_id, zone_id) → ts
        self._last_dwell_emit: dict[tuple, float] = {}

        # Queue state per billing zone
        self._queue_depth: dict[str, int] = {}        # zone_id → depth
        self._queue_join_ts: dict[str, float] = {}    # visitor_id → join ts

        self._events: list[dict] = []

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            self._output_file = open(output_path, "w")

    def _ts(self, frame_number: int) -> str:
        """Derive ISO-8601 UTC timestamp from clip start + frame offset."""
        offset_s = frame_number / self.fps
        ts = self.clip_start_time.timestamp() + offset_s
        return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()

    def _seq(self, visitor_id: str) -> int:
        self._session_seq[visitor_id] = self._session_seq.get(visitor_id, 0) + 1
        return self._session_seq[visitor_id]

    def _emit(self, event: dict) -> None:
        self._events.append(event)
        if self._output_file:
            self._output_file.write(json.dumps(event) + "\n")
            self._output_file.flush()

    # -- Entry / Exit --------------------------------------------------------

    def emit_entry_frame(
        self,
        frame_number: int,
        visitor_id: str,
        confidence: float,
        is_staff: bool = False,
        group_id: Optional[str] = None,
        group_size: Optional[int] = None,
        is_reentry: bool = False,
    ) -> dict:
        event_type = "REENTRY" if is_reentry else "ENTRY"
        event = make_event(
            store_id=self.store_id,
            camera_id=self.camera_id,
            visitor_id=visitor_id,
            event_type=event_type,
            timestamp=self._ts(frame_number),
            is_staff=is_staff,
            confidence=confidence,
            session_seq=self._seq(visitor_id),
            group_id=group_id,
            group_size=group_size,
        )
        self._emit(event)
        return event

    def emit_exit_frame(
        self,
        frame_number: int,
        visitor_id: str,
        confidence: float,
        is_staff: bool = False,
    ) -> dict:
        event = make_event(
            store_id=self.store_id,
            camera_id=self.camera_id,
            visitor_id=visitor_id,
            event_type="EXIT",
            timestamp=self._ts(frame_number),
            is_staff=is_staff,
            confidence=confidence,
            session_seq=self._seq(visitor_id),
        )
        self._emit(event)
        return event

    # -- Zone events ---------------------------------------------------------

    def emit_zone_enter_frame(
        self,
        frame_number: int,
        visitor_id: str,
        zone_id: str,
        zone_name: str,
        zone_type: str,
        sku_zone: Optional[str],
        is_revenue_zone: bool,
        confidence: float,
        hotspot_x: float,
        hotspot_y: float,
        is_staff: bool = False,
    ) -> dict:
        ts = self._ts(frame_number)
        ts_float = self.clip_start_time.timestamp() + frame_number / self.fps
        self._zone_enter_ts[(visitor_id, zone_id)] = ts_float
        self._last_dwell_emit[(visitor_id, zone_id)] = ts_float

        # Check queue depth for billing zone
        queue_depth = None
        if zone_type in ("BILLING", "BILLING_QUEUE"):
            current_depth = self._queue_depth.get(zone_id, 0)
            queue_depth = current_depth
            self._queue_depth[zone_id] = current_depth + 1
            self._queue_join_ts[visitor_id] = ts_float
            if current_depth > 0:
                # Emit BILLING_QUEUE_JOIN instead of ZONE_ENTER
                event = make_event(
                    store_id=self.store_id,
                    camera_id=self.camera_id,
                    visitor_id=visitor_id,
                    event_type="BILLING_QUEUE_JOIN",
                    timestamp=ts,
                    zone_id=zone_id,
                    is_staff=is_staff,
                    confidence=confidence,
                    queue_depth=current_depth,
                    sku_zone=sku_zone,
                    session_seq=self._seq(visitor_id),
                    zone_hotspot_x=hotspot_x,
                    zone_hotspot_y=hotspot_y,
                    zone_name=zone_name,
                    zone_type=zone_type,
                    is_revenue_zone=is_revenue_zone,
                )
                self._emit(event)
                return event

        event = make_event(
            store_id=self.store_id,
            camera_id=self.camera_id,
            visitor_id=visitor_id,
            event_type="ZONE_ENTER",
            timestamp=ts,
            zone_id=zone_id,
            is_staff=is_staff,
            confidence=confidence,
            queue_depth=queue_depth,
            sku_zone=sku_zone,
            session_seq=self._seq(visitor_id),
            zone_hotspot_x=hotspot_x,
            zone_hotspot_y=hotspot_y,
            zone_name=zone_name,
            zone_type=zone_type,
            is_revenue_zone=is_revenue_zone,
        )
        self._emit(event)
        return event

    def emit_zone_exit_frame(
        self,
        frame_number: int,
        visitor_id: str,
        zone_id: str,
        zone_name: str,
        zone_type: str,
        sku_zone: Optional[str],
        confidence: float,
        hotspot_x: float,
        hotspot_y: float,
        is_staff: bool = False,
    ) -> dict:
        ts_float = self.clip_start_time.timestamp() + frame_number / self.fps
        enter_ts = self._zone_enter_ts.pop((visitor_id, zone_id), ts_float)
        dwell_ms = int((ts_float - enter_ts) * 1000)

        # Update queue depth for billing zones
        if zone_type in ("BILLING", "BILLING_QUEUE"):
            self._queue_depth[zone_id] = max(0, self._queue_depth.get(zone_id, 1) - 1)
            self._queue_join_ts.pop(visitor_id, None)

        event = make_event(
            store_id=self.store_id,
            camera_id=self.camera_id,
            visitor_id=visitor_id,
            event_type="ZONE_EXIT",
            timestamp=self._ts(frame_number),
            zone_id=zone_id,
            dwell_ms=dwell_ms,
            is_staff=is_staff,
            confidence=confidence,
            sku_zone=sku_zone,
            session_seq=self._seq(visitor_id),
            zone_hotspot_x=hotspot_x,
            zone_hotspot_y=hotspot_y,
            zone_name=zone_name,
            zone_type=zone_type,
        )
        self._emit(event)
        return event

    def check_and_emit_dwell(
        self,
        frame_number: int,
        visitor_id: str,
        zone_id: str,
        zone_name: str,
        zone_type: str,
        sku_zone: Optional[str],
        confidence: float,
        hotspot_x: float,
        hotspot_y: float,
        is_staff: bool = False,
        dwell_interval_s: float = 30.0,
    ) -> Optional[dict]:
        """Emit ZONE_DWELL if visitor has been in zone for >= 30s since last dwell event."""
        ts_float = self.clip_start_time.timestamp() + frame_number / self.fps
        key = (visitor_id, zone_id)
        last_emit = self._last_dwell_emit.get(key, 0)
        enter_ts = self._zone_enter_ts.get(key, ts_float)
        total_dwell_s = ts_float - enter_ts

        if ts_float - last_emit >= dwell_interval_s and total_dwell_s >= dwell_interval_s:
            self._last_dwell_emit[key] = ts_float
            event = make_event(
                store_id=self.store_id,
                camera_id=self.camera_id,
                visitor_id=visitor_id,
                event_type="ZONE_DWELL",
                timestamp=self._ts(frame_number),
                zone_id=zone_id,
                dwell_ms=int(total_dwell_s * 1000),
                is_staff=is_staff,
                confidence=confidence,
                sku_zone=sku_zone,
                session_seq=self._seq(visitor_id),
                zone_hotspot_x=hotspot_x,
                zone_hotspot_y=hotspot_y,
                zone_name=zone_name,
                zone_type=zone_type,
            )
            self._emit(event)
            return event
        return None

    def emit_queue_abandon(
        self,
        frame_number: int,
        visitor_id: str,
        zone_id: str,
        confidence: float,
        wait_ms: int,
    ) -> dict:
        event = make_event(
            store_id=self.store_id,
            camera_id=self.camera_id,
            visitor_id=visitor_id,
            event_type="BILLING_QUEUE_ABANDON",
            timestamp=self._ts(frame_number),
            zone_id=zone_id,
            dwell_ms=wait_ms,
            confidence=confidence,
            session_seq=self._seq(visitor_id),
            abandoned=True,
        )
        self._emit(event)
        return event

    # ── String-timestamp wrappers (tests / replay — no frame_number needed) ──

    def emit_entry(self, visitor_id: str, timestamp: str, confidence: float,
                   is_staff: bool = False, group_id=None, group_size=None) -> dict:
        event = make_event(store_id=self.store_id, camera_id=self.camera_id,
                           visitor_id=visitor_id, event_type="ENTRY",
                           timestamp=timestamp, is_staff=is_staff,
                           confidence=confidence, session_seq=self._seq(visitor_id),
                           group_id=group_id, group_size=group_size)
        self._emit(event); return event

    def emit_exit(self, visitor_id: str, timestamp: str, confidence: float,
                  is_staff: bool = False) -> dict:
        event = make_event(store_id=self.store_id, camera_id=self.camera_id,
                           visitor_id=visitor_id, event_type="EXIT",
                           timestamp=timestamp, is_staff=is_staff,
                           confidence=confidence, session_seq=self._seq(visitor_id))
        self._emit(event); return event

    def emit_zone_enter(self, visitor_id: str, zone_id: str, timestamp: str,
                        confidence: float, is_staff: bool = False, **kw) -> dict:
        event = make_event(store_id=self.store_id, camera_id=self.camera_id,
                           visitor_id=visitor_id, event_type="ZONE_ENTER",
                           timestamp=timestamp, zone_id=zone_id, dwell_ms=0,
                           confidence=confidence, is_staff=is_staff,
                           session_seq=self._seq(visitor_id))
        self._emit(event); return event

    def emit_zone_exit(self, visitor_id: str, zone_id: str, timestamp: str,
                       dwell_ms: int, confidence: float, is_staff: bool = False) -> dict:
        event = make_event(store_id=self.store_id, camera_id=self.camera_id,
                           visitor_id=visitor_id, event_type="ZONE_EXIT",
                           timestamp=timestamp, zone_id=zone_id, dwell_ms=dwell_ms,
                           confidence=confidence, is_staff=is_staff,
                           session_seq=self._seq(visitor_id))
        self._emit(event); return event

    # ── Convenience wrappers (used by tests and replay) ────────────────────

    def emit_zone_dwell(
        self,
        visitor_id: str,
        zone_id: str,
        dwell_ms: int,
        timestamp: str,
        confidence: float,
        is_staff: bool = False,
    ) -> dict:
        event = make_event(
            store_id=self.store_id,
            camera_id=self.camera_id,
            visitor_id=visitor_id,
            event_type="ZONE_DWELL",
            timestamp=timestamp,
            zone_id=zone_id,
            dwell_ms=dwell_ms,
            confidence=confidence,
            is_staff=is_staff,
            session_seq=self._seq(visitor_id),
        )
        self._emit(event)
        return event

    def emit_billing_queue_join(
        self,
        visitor_id: str,
        zone_id: str,
        queue_depth: int,
        timestamp: str,
        confidence: float,
        is_staff: bool = False,
    ) -> dict:
        event = make_event(
            store_id=self.store_id,
            camera_id=self.camera_id,
            visitor_id=visitor_id,
            event_type="BILLING_QUEUE_JOIN",
            timestamp=timestamp,
            zone_id=zone_id,
            dwell_ms=0,
            confidence=confidence,
            is_staff=is_staff,
            queue_depth=queue_depth,
            session_seq=self._seq(visitor_id),
        )
        self._emit(event)
        return event

    def emit_reentry(
        self,
        visitor_id: str,
        timestamp: str,
        confidence: float,
        is_staff: bool = False,
    ) -> dict:
        event = make_event(
            store_id=self.store_id,
            camera_id=self.camera_id,
            visitor_id=visitor_id,
            event_type="REENTRY",
            timestamp=timestamp,
            zone_id=None,
            dwell_ms=0,
            confidence=confidence,
            is_staff=is_staff,
            session_seq=self._seq(visitor_id),
        )
        self._emit(event)
        return event

    @property
    def events(self) -> list[dict]:
        return list(self._events)

    def close(self) -> None:
        if self._output_file:
            self._output_file.close()


# ---------------------------------------------------------------------------
# Schema normaliser — converts sample_events.jsonl format to canonical
# ---------------------------------------------------------------------------

def normalise_event(raw: dict) -> dict:
    """
    Normalise any supported input event format to the canonical schema.

    Handles:
      - PDF spec format (event_id, visitor_id, event_type in UPPER_CASE)
      - sample_events.jsonl format (id_token, event_type in snake_case)
    """
    event_type = raw.get("event_type", "")
    # Map sample_events event types to canonical
    TYPE_MAP = {
        "entry": "ENTRY",
        "exit": "EXIT",
        "zone_entered": "ZONE_ENTER",
        "zone_exited": "ZONE_EXIT",
        "queue_completed": "ZONE_EXIT",     # treated as zone exit with completion
        "queue_abandoned": "BILLING_QUEUE_ABANDON",
    }
    canonical_type = TYPE_MAP.get(event_type, event_type.upper())

    # Normalise visitor_id (id_token in sample format)
    visitor_id = raw.get("visitor_id") or raw.get("id_token") or f"VIS_{raw.get('track_id', 'unknown')}"

    # Normalise store_id
    store_id = raw.get("store_id") or raw.get("store_code", "UNKNOWN")
    # Handle store_code format like "store_1076" → "ST1076"
    if store_id.startswith("store_"):
        store_id = "ST" + store_id[6:]

    # Normalise timestamp
    timestamp = (
        raw.get("timestamp")
        or raw.get("event_timestamp")
        or raw.get("event_time")
        or raw.get("queue_join_ts")
        or datetime.now(timezone.utc).isoformat()
    )

    # Normalise zone_id
    zone_id = raw.get("zone_id")

    # dwell_ms
    dwell_ms = raw.get("dwell_ms", 0)
    if dwell_ms == 0 and raw.get("wait_seconds"):
        dwell_ms = int(raw["wait_seconds"]) * 1000

    # Confidence
    confidence = raw.get("confidence", 1.0)

    # Build metadata
    metadata = raw.get("metadata", {}) or {}
    metadata.update({
        "queue_depth": raw.get("queue_depth") or metadata.get("queue_depth"),
        "sku_zone": raw.get("sku_zone") or metadata.get("sku_zone"),
        "session_seq": raw.get("session_seq") or metadata.get("session_seq", 0),
        "gender_pred": raw.get("gender_pred") or raw.get("gender") or metadata.get("gender_pred"),
        "age_pred": raw.get("age_pred") or raw.get("age") or metadata.get("age_pred"),
        "age_bucket": raw.get("age_bucket") or metadata.get("age_bucket"),
        "group_id": raw.get("group_id") or metadata.get("group_id"),
        "group_size": raw.get("group_size") or metadata.get("group_size"),
        "is_face_hidden": raw.get("is_face_hidden", False),
        "zone_hotspot_x": raw.get("zone_hotspot_x") or metadata.get("zone_hotspot_x"),
        "zone_hotspot_y": raw.get("zone_hotspot_y") or metadata.get("zone_hotspot_y"),
        "zone_name": raw.get("zone_name") or metadata.get("zone_name"),
        "zone_type": raw.get("zone_type") or metadata.get("zone_type"),
        "is_revenue_zone": raw.get("is_revenue_zone") or metadata.get("is_revenue_zone"),
        # Queue fields
        "queue_event_id": raw.get("queue_event_id") or metadata.get("queue_event_id"),
        "queue_join_ts": raw.get("queue_join_ts") or metadata.get("queue_join_ts"),
        "queue_served_ts": raw.get("queue_served_ts") or metadata.get("queue_served_ts"),
        "queue_exit_ts": raw.get("queue_exit_ts") or metadata.get("queue_exit_ts"),
        "wait_seconds": raw.get("wait_seconds") or metadata.get("wait_seconds"),
        "queue_position_at_join": raw.get("queue_position_at_join") or metadata.get("queue_position_at_join"),
        "abandoned": raw.get("abandoned") or metadata.get("abandoned"),
    })

    return {
        "event_id": raw.get("event_id") or raw.get("queue_event_id") or str(uuid.uuid4()),
        "store_id": store_id,
        "camera_id": raw.get("camera_id", "CAM_UNKNOWN"),
        "visitor_id": visitor_id,
        "event_type": canonical_type,
        "timestamp": timestamp,
        "zone_id": zone_id,
        "dwell_ms": dwell_ms,
        "is_staff": raw.get("is_staff", False),
        "confidence": confidence,
        "metadata": metadata,
    }
