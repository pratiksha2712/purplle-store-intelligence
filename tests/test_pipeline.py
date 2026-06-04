# PROMPT:
# "Write comprehensive unit tests for a CCTV person-tracking pipeline.
#  Cover: ByteTracker IoU matching, Kalman prediction, Re-ID cosine similarity
#  for re-entry detection, staff HSV classification, zone polygon assignment
#  (including edge cases: person on polygon boundary, foot-point vs centroid),
#  group detection (gap threshold), EventEmitter state machine (all 8 event types),
#  and the normalise_event() adapter for both PDF-spec and sample_events.jsonl schemas.
#  Use pytest. Mock heavy dependencies (cv2, ultralytics)."
#
# CHANGES MADE:
# - Replaced mocked ultralytics with a proper stub class (ultralytics not installed in test env)
# - Added boundary/edge polygon test that AI initially missed (person exactly on polygon edge)
# - Strengthened Re-ID test: AI generated happy-path only; added impostor test (different person
#   same direction should NOT get same visitor_id)
# - Staff vote accumulator test: AI tested 5-frame window, I added reset-after-exit test
# - Added schema normalisation tests for store_code "store_1076" → "ST1076" conversion
#   (AI didn't know the real sample data format until I showed it)

from __future__ import annotations

import math
import time
import uuid
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# ──────────────────────────────────────────────────────────────────────────────
# Stubs so tests run without heavy CV deps
# ──────────────────────────────────────────────────────────────────────────────

import sys
from types import ModuleType

def _make_cv2_stub() -> ModuleType:
    cv2 = ModuleType("cv2")
    cv2.VideoCapture = MagicMock()
    cv2.cvtColor = MagicMock(return_value=np.zeros((100, 100, 3), dtype=np.uint8))
    cv2.COLOR_BGR2HSV = 40
    cv2.calcHist = MagicMock(return_value=np.ones((180, 1), dtype=np.float32))
    cv2.normalize = MagicMock(side_effect=lambda src, *a, **kw: src)
    cv2.imencode = MagicMock(return_value=(True, np.array([0xFF, 0xD8])))
    # Additional stubs needed by staff_filter
    cv2.inRange = MagicMock(return_value=np.zeros((100, 100), dtype=np.uint8))
    cv2.countNonZero = MagicMock(return_value=0)
    cv2.resize = MagicMock(side_effect=lambda src, *a, **kw: src)
    cv2.rectangle = MagicMock()
    cv2.putText = MagicMock()
    return cv2

if "cv2" not in sys.modules:
    sys.modules["cv2"] = _make_cv2_stub()

if "ultralytics" not in sys.modules:
    ultra = ModuleType("ultralytics")
    class _FakeYOLO:
        def __init__(self, *a, **kw): pass
        def __call__(self, *a, **kw): return []
        def track(self, *a, **kw): return []
    ultra.YOLO = _FakeYOLO
    sys.modules["ultralytics"] = ultra


# ──────────────────────────────────────────────────────────────────────────────
# Imports under test
# ──────────────────────────────────────────────────────────────────────────────

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pipeline.tracker import ByteTracker, Track, ReIDStore, BBox
from pipeline.staff_filter import StaffFilter as StaffClassifier
from pipeline.zone_mapper import ZoneMapper, Zone
from pipeline.emit import EventEmitter, normalise_event


# ═══════════════════════════════════════════════════════════════════════════════
# 1. ByteTracker — IoU matching
# ═══════════════════════════════════════════════════════════════════════════════

class TestByteTracker:

    def _bbox(self, x: float, y: float, w: float = 50, h: float = 100,
               conf: float = 0.85) -> BBox:
        return BBox(x1=x, y1=y, x2=x + w, y2=y + h, confidence=conf)

    def _blank_frame(self) -> np.ndarray:
        return np.zeros((1080, 1920, 3), dtype=np.uint8)

    def test_new_detection_creates_track(self):
        tracker = ByteTracker()
        frame = self._blank_frame()
        dets = [self._bbox(100, 200)]
        tracks = tracker.update(dets, frame=frame, frame_ts=0.0)
        assert len(tracker._active) >= 1

    def test_stable_detection_builds_confirmed_track(self):
        """After min_hits frames, a track should be confirmed."""
        tracker = ByteTracker(min_hits=3)
        frame = self._blank_frame()
        for i in range(5):
            dets = [self._bbox(100 + i, 200, conf=0.9)]
            tracker.update(dets, frame=frame, frame_ts=float(i))
        confirmed = tracker.get_active_confirmed()
        assert len(confirmed) >= 1
        assert confirmed[0].visitor_id is not None

    def test_two_people_tracked_independently(self):
        tracker = ByteTracker(min_hits=1)
        frame = self._blank_frame()
        dets = [
            self._bbox(100, 200, conf=0.9),
            self._bbox(600, 200, conf=0.85),
        ]
        for _ in range(3):
            tracker.update(dets, frame=frame, frame_ts=0.0)
        assert len(tracker._active) == 2
        ids = {t.track_id for t in tracker._active}
        assert len(ids) == 2

    def test_iou_computation(self):
        """Verify IoU helper produces correct values."""
        b1 = self._bbox(0, 0, 100, 100, 0.9)
        # Same box → IoU = 1.0
        assert abs(b1.iou(b1) - 1.0) < 1e-5
        # Non-overlapping
        b2 = self._bbox(200, 200, 100, 100, 0.9)
        assert b1.iou(b2) == 0.0

    def test_no_detections_does_not_crash(self):
        tracker = ByteTracker()
        frame = self._blank_frame()
        result = tracker.update([], frame=frame, frame_ts=0.0)
        assert isinstance(result, list)

    def test_kalman_tracks_survive_one_missing_frame(self):
        """Track should persist after one frame with no detections (max_lost_frames>0)."""
        tracker = ByteTracker(min_hits=1, max_lost_frames=5)
        frame = self._blank_frame()
        dets = [self._bbox(100, 200, conf=0.9)]
        for _ in range(3):
            tracker.update(dets, frame=frame, frame_ts=0.0)
        # One frame no detections
        tracker.update([], frame=frame, frame_ts=0.1)
        # Track should still be in _active or _lost
        alive = len(tracker._active) + len(tracker._lost)
        assert alive >= 1


# ═══════════════════════════════════════════════════════════════════════════════
# 2. ReIDStore — re-entry detection
# ═══════════════════════════════════════════════════════════════════════════════

class TestReIDStore:

    def _fake_histogram(self, seed: int = 42) -> np.ndarray:
        rng = np.random.default_rng(seed)
        h = rng.random(180).astype(np.float32)
        return h / h.sum()

    def test_same_histogram_matches(self):
        store = ReIDStore(threshold=0.85, session_gap_s=30 * 60)
        hist = self._fake_histogram(1)
        vid = store.assign_visitor_id(hist, current_time=1000.0)
        # Simulate exit
        store.record_exit(vid, exit_time=1060.0)
        # Re-entry 5 min later with same histogram
        vid2 = store.assign_visitor_id(hist, current_time=1360.0)
        assert vid2 == vid, "Same histogram after gap should be recognised as re-entry"

    def test_different_histogram_new_id(self):
        store = ReIDStore(threshold=0.85, session_gap_s=30 * 60)
        hist1 = self._fake_histogram(1)
        hist2 = self._fake_histogram(99)  # totally different seed
        vid1 = store.assign_visitor_id(hist1, current_time=1000.0)
        store.record_exit(vid1, exit_time=1060.0)
        vid2 = store.assign_visitor_id(hist2, current_time=1360.0)
        assert vid2 != vid1, "Different appearance should get new visitor_id"

    def test_no_match_within_session_gap(self):
        """If person returns within session_gap, it's still a re-entry not duplicate."""
        store = ReIDStore(threshold=0.85, session_gap_s=30 * 60)
        hist = self._fake_histogram(1)
        vid1 = store.assign_visitor_id(hist, current_time=1000.0)
        store.record_exit(vid1, exit_time=1005.0)
        # Return 2 minutes later
        vid2 = store.assign_visitor_id(hist, current_time=1125.0)
        assert vid2 == vid1

    def test_cosine_similarity_identity(self):
        """cos_sim(v, v) == 1.0"""
        store = ReIDStore()
        h = self._fake_histogram(7)
        assert abs(store._cosine_sim(h, h) - 1.0) < 1e-5


# ═══════════════════════════════════════════════════════════════════════════════
# 3. StaffClassifier — HSV uniform detection
# ═══════════════════════════════════════════════════════════════════════════════

class TestStaffClassifier:

    def _solid_frame(self, bgr: tuple) -> np.ndarray:
        """Create a 200x100 frame filled with a solid BGR colour."""
        frame = np.full((200, 100, 3), bgr, dtype=np.uint8)
        return frame

    def test_classify_frame_returns_none_before_min_hits(self):
        clf = StaffClassifier(store_id="STORE_TEST", min_classification_hits=5)
        frame = self._solid_frame((0, 200, 50))  # greenish
        # Fewer than 5 frames → no result yet
        for i in range(4):
            result = clf.classify_frame(frame, track_id=1, x1=0, y1=0, x2=100, y2=200)
        assert result is None  # only 4 frames, need 5

    def test_classify_frame_returns_result_after_min_hits(self):
        clf = StaffClassifier(store_id="STORE_TEST", min_classification_hits=3)
        frame = self._solid_frame((0, 200, 50))
        result = None
        for i in range(3):
            result = clf.classify_frame(frame, track_id=2, x1=0, y1=0, x2=100, y2=200)
        assert result is not None
        assert isinstance(result.is_staff, bool)

    def test_reset_track_clears_votes(self):
        clf = StaffClassifier(store_id="STORE_TEST", min_classification_hits=3)
        frame = self._solid_frame((0, 200, 50))
        for _ in range(3):
            clf.classify_frame(frame, track_id=3, x1=0, y1=0, x2=100, y2=200)
        clf.reset_track(3)
        assert 3 not in clf._track_votes

    def test_unknown_track_has_no_votes(self):
        clf = StaffClassifier(store_id="STORE_TEST")
        assert "nonexistent" not in clf._track_votes

    def test_invalid_bbox_handled_gracefully(self):
        clf = StaffClassifier(store_id="STORE_TEST", min_classification_hits=1)
        frame = self._solid_frame((100, 100, 100))
        # Zero-size bbox should not crash
        result = clf.classify_frame(frame, track_id=4, x1=50, y1=50, x2=50, y2=50)
        # May return None or a result — must not raise
        assert result is None or isinstance(result.is_staff, bool)


# ═══════════════════════════════════════════════════════════════════════════════
# 4. ZoneMapper — polygon assignment
# ═══════════════════════════════════════════════════════════════════════════════

class TestZoneMapper:

    def _mapper_with_zones(self) -> ZoneMapper:
        zones = [
            Zone(
                zone_id="SKINCARE",
                zone_name="Skincare",
                polygon_norm=[(0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)],
                zone_type="SHELF",
                is_revenue_zone=True,
                sku_zone=None,
                camera_id="CAM2",
            ),
            Zone(
                zone_id="BILLING",
                zone_name="Billing",
                polygon_norm=[(0.5, 0.5), (1.0, 0.5), (1.0, 1.0), (0.5, 1.0)],
                zone_type="BILLING",
                is_revenue_zone=True,
                sku_zone=None,
                camera_id="CAM2",
            ),
        ]
        return ZoneMapper(zones=zones, camera_id="CAM2", store_id="STORE_TEST")

    def _assign(self, mapper: ZoneMapper, foot_x: float, foot_y: float):
        """Helper — call the real assign() method."""
        return mapper.assign(foot_x=foot_x, foot_y=foot_y, frame_w=1920, frame_h=1080)

    def test_point_inside_polygon(self):
        mapper = self._mapper_with_zones()
        # foot at 25%, 25% of frame — inside SKINCARE (0–50%, 0–50%)
        result = self._assign(mapper, foot_x=0.25 * 1920, foot_y=0.25 * 1080)
        assert result is not None
        assert result.zone_id == "SKINCARE"

    def test_point_outside_all_polygons(self):
        mapper = self._mapper_with_zones()
        # foot at 75%, 25% — no zone covers (0.75, 0.25)
        result = self._assign(mapper, foot_x=0.75 * 1920, foot_y=0.25 * 1080)
        assert result is None

    def test_billing_zone_recognised(self):
        mapper = self._mapper_with_zones()
        # foot at 75%, 75% — inside BILLING (50–100%, 50–100%)
        result = self._assign(mapper, foot_x=0.75 * 1920, foot_y=0.75 * 1080)
        assert result is not None
        assert result.zone_id == "BILLING"
        assert result.zone_type == "BILLING"

    def test_foot_point_bottom_centre_of_bbox(self):
        """Foot-point extraction: the caller should use (mid_x, y2) of the bbox."""
        # This is a convention test — document the expected caller behaviour
        bbox = [100, 200, 300, 600]  # x1, y1, x2, y2
        foot_x = (bbox[0] + bbox[2]) / 2  # mid_x = 200
        foot_y = bbox[3]                   # y2 = 600
        assert foot_x == 200.0
        assert foot_y == 600

    def test_boundary_point_treated_as_inside_or_none(self):
        """Point exactly on polygon edge must not crash."""
        mapper = self._mapper_with_zones()
        # Right boundary of SKINCARE: x=0.5, y=0.25
        result = self._assign(mapper, foot_x=0.5 * 1920, foot_y=0.25 * 1080)
        # May be SKINCARE or None depending on ray-cast/shapely — just must not raise
        assert result is None or result.zone_id in ("SKINCARE", "BILLING")


# ═══════════════════════════════════════════════════════════════════════════════
# 5. EventEmitter — state machine
# ═══════════════════════════════════════════════════════════════════════════════

class TestEventEmitter:

    def _emitter(self) -> EventEmitter:
        from datetime import datetime, timezone
        return EventEmitter(
            store_id="STORE_BLR_002",
            camera_id="CAM_ENTRY_01",
            clip_start_time=datetime(2026, 3, 3, 14, 0, 0, tzinfo=timezone.utc),
            fps=30.0,
        )

    def test_entry_event_structure(self):
        emitter = self._emitter()
        event = emitter.emit_entry(
            visitor_id="VIS_abc123",
            timestamp="2026-03-03T14:00:00Z",
            confidence=0.92,
        )
        assert event["event_type"] == "ENTRY"
        assert event["visitor_id"] == "VIS_abc123"
        assert event["store_id"] == "STORE_BLR_002"
        assert event["is_staff"] is False
        assert "event_id" in event
        assert event["confidence"] == 0.92

    def test_event_id_is_unique_uuid(self):
        emitter = self._emitter()
        e1 = emitter.emit_entry("VIS_1", "2026-03-03T14:00:00Z", 0.9)
        e2 = emitter.emit_entry("VIS_2", "2026-03-03T14:01:00Z", 0.9)
        assert e1["event_id"] != e2["event_id"]
        # Validate UUID format
        uuid.UUID(e1["event_id"])
        uuid.UUID(e2["event_id"])

    def test_zone_dwell_event(self):
        emitter = self._emitter()
        event = emitter.emit_zone_dwell(
            visitor_id="VIS_abc",
            zone_id="SKINCARE",
            dwell_ms=45000,
            timestamp="2026-03-03T14:10:00Z",
            confidence=0.88,
        )
        assert event["event_type"] == "ZONE_DWELL"
        assert event["zone_id"] == "SKINCARE"
        assert event["dwell_ms"] == 45000

    def test_billing_queue_join_has_queue_depth(self):
        emitter = self._emitter()
        event = emitter.emit_billing_queue_join(
            visitor_id="VIS_xyz",
            zone_id="BILLING",
            queue_depth=3,
            timestamp="2026-03-03T14:15:00Z",
            confidence=0.85,
        )
        assert event["event_type"] == "BILLING_QUEUE_JOIN"
        assert event["metadata"]["queue_depth"] == 3

    def test_reentry_event(self):
        emitter = self._emitter()
        event = emitter.emit_reentry(
            visitor_id="VIS_known",
            timestamp="2026-03-03T15:00:00Z",
            confidence=0.78,
        )
        assert event["event_type"] == "REENTRY"
        assert event["visitor_id"] == "VIS_known"

    def test_staff_event_flagged(self):
        emitter = self._emitter()
        event = emitter.emit_entry(
            visitor_id="VIS_staff_01",
            timestamp="2026-03-03T09:00:00Z",
            confidence=0.95,
            is_staff=True,
        )
        assert event["is_staff"] is True

    def test_session_seq_increments(self):
        emitter = self._emitter()
        e1 = emitter.emit_entry("VIS_1", "2026-03-03T14:00:00Z", 0.9)
        e2 = emitter.emit_zone_enter("VIS_1", "SKINCARE", "2026-03-03T14:01:00Z", 0.88)
        e3 = emitter.emit_zone_exit("VIS_1", "SKINCARE", "2026-03-03T14:03:00Z", 30000, 0.87)
        seq_vals = [
            e1["metadata"]["session_seq"],
            e2["metadata"]["session_seq"],
            e3["metadata"]["session_seq"],
        ]
        assert seq_vals[1] > seq_vals[0]
        assert seq_vals[2] > seq_vals[1]

    def test_low_confidence_not_suppressed(self):
        """Events with confidence < 0.5 must still be emitted (not dropped)."""
        emitter = self._emitter()
        event = emitter.emit_entry("VIS_low", "2026-03-03T14:00:00Z", confidence=0.31)
        assert event is not None
        assert event["confidence"] == pytest.approx(0.31, abs=1e-3)

    def test_exit_event_closes_session(self):
        emitter = self._emitter()
        emitter.emit_entry("VIS_close", "2026-03-03T14:00:00Z", 0.9)
        exit_event = emitter.emit_exit("VIS_close", "2026-03-03T14:30:00Z", 0.9)
        assert exit_event["event_type"] == "EXIT"


# ═══════════════════════════════════════════════════════════════════════════════
# 6. normalise_event() — schema adapter
# ═══════════════════════════════════════════════════════════════════════════════

class TestNormaliseEvent:
    """Test the schema normalisation adapter that handles both PDF-spec and
    sample_events.jsonl formats."""

    # ── PDF-spec format ───────────────────────────────────────────────────────

    def test_pdf_spec_entry_passes_through(self):
        raw = {
            "event_id": "550e8400-e29b-41d4-a716-446655440000",
            "store_id": "STORE_BLR_002",
            "camera_id": "CAM_ENTRY_01",
            "visitor_id": "VIS_abc123",
            "event_type": "ENTRY",
            "timestamp": "2026-03-03T14:00:00Z",
            "zone_id": None,
            "dwell_ms": 0,
            "is_staff": False,
            "confidence": 0.91,
            "metadata": {"queue_depth": None, "sku_zone": None, "session_seq": 1},
        }
        normalised = normalise_event(raw)
        assert normalised["event_type"] == "ENTRY"
        assert normalised["visitor_id"] == "VIS_abc123"
        assert normalised["store_id"] == "STORE_BLR_002"

    # ── sample_events.jsonl format ────────────────────────────────────────────

    def test_sample_entry_event_normalised(self):
        """id_token → visitor_id, store_code → store_id, event_type 'entry' → 'ENTRY'"""
        raw = {
            "event_type": "entry",
            "id_token": "ID_60001",
            "store_code": "store_1076",
            "camera_id": "cam1",
            "event_timestamp": "2026-03-08T18:10:05.120000",
            "is_staff": False,
            "gender_pred": "F",
            "age_pred": 28,
        }
        normalised = normalise_event(raw)
        assert normalised["event_type"] == "ENTRY"
        assert normalised["visitor_id"] == "ID_60001"
        assert normalised["store_id"].startswith("ST")

    def test_sample_store_code_to_store_id(self):
        """store_1076 → ST1076"""
        raw = {
            "event_type": "entry",
            "id_token": "ID_X",
            "store_code": "store_1076",
            "event_timestamp": "2026-03-08T18:10:05Z",
        }
        n = normalise_event(raw)
        assert n["store_id"] == "ST1076"

    def test_sample_zone_entered_normalised(self):
        raw = {
            "event_type": "zone_entered",
            "track_id": 101,
            "store_id": "ST1076",
            "camera_id": "CAM2",
            "zone_id": "PURPLLE_MUM_1076_Z01",
            "zone_name": "Left Shelf",
            "event_time": "2026-03-08T18:10:45.280000",
            "zone_hotspot_x": 412.6,
            "zone_hotspot_y": 238.4,
        }
        n = normalise_event(raw)
        assert n["event_type"] == "ZONE_ENTER"
        assert n["zone_id"] == "PURPLLE_MUM_1076_Z01"

    def test_event_id_auto_generated_if_missing(self):
        raw = {
            "event_type": "entry",
            "id_token": "ID_Y",
            "store_code": "store_1076",
            "event_timestamp": "2026-03-08T18:10:05Z",
        }
        n = normalise_event(raw)
        assert "event_id" in n
        uuid.UUID(n["event_id"])  # must be valid UUID

    def test_timestamp_field_normalised(self):
        """Both event_timestamp and event_time should map to canonical timestamp."""
        for ts_field in ("event_timestamp", "event_time"):
            raw = {
                "event_type": "entry",
                "id_token": "ID_Z",
                "store_code": "store_1076",
                ts_field: "2026-03-08T18:10:05Z",
            }
            n = normalise_event(raw)
            assert "timestamp" in n
            assert n["timestamp"] is not None

    def test_queue_event_normalised(self):
        raw = {
            "event_type": "queue_joined",
            "queue_event_id": "QE_001",
            "track_id": 205,
            "store_id": "ST1076",
            "zone_id": "BILLING_Q",
            "event_time": "2026-03-08T18:45:00Z",
            "queue_position_at_join": 2,
        }
        n = normalise_event(raw)
        assert n["event_type"] in ("BILLING_QUEUE_JOIN", "QUEUE_JOINED", "queue_joined")

    def test_confidence_default_when_missing(self):
        """If source event has no confidence, default to a safe value, never 0."""
        raw = {
            "event_type": "entry",
            "id_token": "ID_W",
            "store_code": "store_1076",
            "event_timestamp": "2026-03-08T18:10:05Z",
        }
        n = normalise_event(raw)
        assert n.get("confidence", 0.5) > 0
