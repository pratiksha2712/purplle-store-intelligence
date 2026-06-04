"""
models.py — Pydantic event schema definitions.

Supports two input schemas:
  1. PDF spec (canonical): event_id, visitor_id, event_type UPPER_CASE
  2. sample_events.jsonl: id_token, event_type snake_case, richer fields

Both are normalised to InternalEvent on ingest.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional, Union

from pydantic import BaseModel, Field, field_validator, model_validator


class EventType(str, Enum):
    ENTRY = "ENTRY"
    EXIT = "EXIT"
    ZONE_ENTER = "ZONE_ENTER"
    ZONE_EXIT = "ZONE_EXIT"
    ZONE_DWELL = "ZONE_DWELL"
    BILLING_QUEUE_JOIN = "BILLING_QUEUE_JOIN"
    BILLING_QUEUE_ABANDON = "BILLING_QUEUE_ABANDON"
    REENTRY = "REENTRY"
    # Accept sample_events variants
    entry = "entry"
    exit = "exit"
    zone_entered = "zone_entered"
    zone_exited = "zone_exited"
    queue_completed = "queue_completed"
    queue_abandoned = "queue_abandoned"


class EventMetadata(BaseModel):
    queue_depth: Optional[int] = None
    sku_zone: Optional[str] = None
    session_seq: int = 0
    gender_pred: Optional[str] = None
    age_pred: Optional[int] = None
    age_bucket: Optional[str] = None
    group_id: Optional[str] = None
    group_size: Optional[int] = None
    is_face_hidden: bool = False
    zone_hotspot_x: Optional[float] = None
    zone_hotspot_y: Optional[float] = None
    zone_name: Optional[str] = None
    zone_type: Optional[str] = None
    is_revenue_zone: Optional[Union[bool, str]] = None
    queue_event_id: Optional[str] = None
    queue_join_ts: Optional[str] = None
    queue_served_ts: Optional[str] = None
    queue_exit_ts: Optional[str] = None
    wait_seconds: Optional[int] = None
    queue_position_at_join: Optional[int] = None
    abandoned: Optional[bool] = None

    model_config = {"extra": "allow"}


class EventIn(BaseModel):
    """
    Flexible input event model that accepts both the PDF spec schema
    and the sample_events.jsonl schema.
    
    Field aliases handle the different naming conventions.
    """
    # Core fields — accept both naming conventions
    event_id: Optional[str] = None
    store_id: Optional[str] = None
    store_code: Optional[str] = None          # sample format alias
    camera_id: Optional[str] = None
    visitor_id: Optional[str] = None
    id_token: Optional[str] = None            # sample format alias
    track_id: Optional[Union[int, str]] = None  # sample zone/queue events
    event_type: str
    timestamp: Optional[str] = None
    event_timestamp: Optional[str] = None     # sample entry/exit
    event_time: Optional[str] = None          # sample zone events
    queue_join_ts: Optional[str] = None       # sample queue events
    zone_id: Optional[str] = None
    dwell_ms: int = 0
    wait_seconds: Optional[int] = None        # sample queue events
    is_staff: bool = False
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    metadata: Optional[EventMetadata] = None

    # Extended sample_events fields (top-level in sample format)
    gender_pred: Optional[str] = None
    gender: Optional[str] = None
    age_pred: Optional[int] = None
    age: Optional[int] = None
    age_bucket: Optional[str] = None
    group_id: Optional[str] = None
    group_size: Optional[int] = None
    is_face_hidden: bool = False
    zone_hotspot_x: Optional[float] = None
    zone_hotspot_y: Optional[float] = None
    zone_name: Optional[str] = None
    zone_type: Optional[str] = None
    is_revenue_zone: Optional[Union[bool, str]] = None
    queue_event_id: Optional[str] = None
    queue_served_ts: Optional[str] = None
    queue_exit_ts: Optional[str] = None
    queue_position_at_join: Optional[int] = None
    abandoned: Optional[bool] = None

    model_config = {"extra": "allow"}

    @field_validator("confidence")
    @classmethod
    def confidence_not_suppressed(cls, v: float) -> float:
        """Confidence must be preserved as-is — do not clamp or round aggressively."""
        return round(v, 4)


class InternalEvent(BaseModel):
    """Normalised canonical event stored in the database."""
    event_id: str
    store_id: str
    camera_id: str
    visitor_id: str
    event_type: str
    timestamp: str
    zone_id: Optional[str] = None
    dwell_ms: int = 0
    is_staff: bool = False
    confidence: float = 1.0
    metadata: EventMetadata = Field(default_factory=EventMetadata)


class IngestRequest(BaseModel):
    """POST /events/ingest request body."""
    events: list[EventIn] = Field(..., max_length=500)


class IngestResponse(BaseModel):
    """POST /events/ingest response."""
    accepted: int
    rejected: int
    duplicate: int
    errors: list[dict] = []


# ---------------------------------------------------------------------------
# Analytics response models
# ---------------------------------------------------------------------------

class ZoneDwellMetric(BaseModel):
    zone_id: str
    zone_name: Optional[str]
    avg_dwell_ms: float
    visit_count: int


class MetricsResponse(BaseModel):
    store_id: str
    window_start: str
    window_end: str
    unique_visitors: int
    conversion_rate: float
    avg_dwell_per_zone: list[ZoneDwellMetric]
    queue_depth: int
    abandonment_rate: float
    total_transactions: int
    conversion_method: Optional[str] = None  # billing_correlation | zone_presence_estimated | pos_ratio_approximate | no_data


class FunnelStage(BaseModel):
    stage: str
    count: int
    drop_off_pct: float


class FunnelResponse(BaseModel):
    store_id: str
    stages: list[FunnelStage]
    total_sessions: int


class HeatmapZone(BaseModel):
    zone_id: str
    zone_name: Optional[str]
    visit_frequency: int
    avg_dwell_ms: float
    normalised_score: float  # 0-100
    hotspot_x: Optional[float]
    hotspot_y: Optional[float]


class HeatmapResponse(BaseModel):
    store_id: str
    zones: list[HeatmapZone]
    data_confidence: bool  # False if < 20 sessions in window


class Anomaly(BaseModel):
    anomaly_id: str
    anomaly_type: str
    severity: str  # INFO | WARN | CRITICAL
    description: str
    suggested_action: str
    detected_at: str
    metadata: dict = {}


class AnomaliesResponse(BaseModel):
    store_id: str
    anomalies: list[Anomaly]
    checked_at: str


class StoreHealthStatus(BaseModel):
    store_id: str
    status: str         # ok | stale | no_data
    last_event_ts: Optional[str]
    lag_minutes: Optional[float]
    warning: Optional[str]  # "STALE_FEED" if > 10 min lag
    event_count: int


class HealthResponse(BaseModel):
    service: str
    status: str
    database: dict
    stores: list[StoreHealthStatus]
    checked_at: str
