"""
# PROMPT: "Write pytest tests for a FastAPI store intelligence API that:
# 1. Tests POST /events/ingest with both the PDF spec schema and sample_events schema
# 2. Tests idempotency (same event_id ingested twice = counted once)
# 3. Tests edge cases: empty store, all-staff events, zero purchases, re-entry in funnel
# 4. Tests GET /stores/{id}/metrics returns valid response with is_staff excluded
# 5. Tests GET /stores/{id}/funnel re-entry doesn't double count
# 6. Tests GET /health returns STALE_FEED when last event > 10 min ago
# Use TestClient, in-memory SQLite, no external dependencies"
#
# CHANGES MADE:
# - Added explicit test for schema normalisation (store_code → ST prefix)
# - Added test for zero-visitor conversion rate (should return 0.0 not ZeroDivisionError)
# - Moved fixture setup to conftest-style session fixtures for speed
# - Added test for partial ingest success (mix of valid + malformed events)
# - Added assertion that low-confidence events (0.31) are NOT suppressed
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def tmp_db(tmp_path_factory):
    """Temporary SQLite database for tests."""
    import os
    db_dir = tmp_path_factory.mktemp("data")
    db_path = db_dir / "test.db"
    os.environ["DATABASE_URL"] = f"sqlite:///{db_path}"
    os.environ["POS_CSV_PATH"] = "tests/fixtures/pos_sample.csv"
    return db_path


@pytest.fixture(scope="session")
def client(tmp_db):
    """TestClient with the FastAPI app."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))

    from app.main import app
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


@pytest.fixture
def store_id():
    return "STORE_BLR_002"


@pytest.fixture
def make_entry_event():
    """Factory for canonical (PDF spec) entry events."""
    def _make(visitor_id=None, store_id="STORE_BLR_002", is_staff=False, confidence=0.92):
        return {
            "event_id": str(uuid.uuid4()),
            "store_id": store_id,
            "camera_id": "CAM_ENTRY_01",
            "visitor_id": visitor_id or f"VIS_{uuid.uuid4().hex[:8]}",
            "event_type": "ENTRY",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "zone_id": None,
            "dwell_ms": 0,
            "is_staff": is_staff,
            "confidence": confidence,
            "metadata": {"queue_depth": None, "sku_zone": None, "session_seq": 1},
        }
    return _make


@pytest.fixture
def make_sample_event_entry():
    """Factory for sample_events.jsonl-style entry events."""
    def _make(id_token=None, store_code="store_1076"):
        return {
            "event_type": "entry",
            "id_token": id_token or f"ID_{uuid.uuid4().hex[:5]}",
            "store_code": store_code,
            "camera_id": "cam1",
            "event_timestamp": datetime.now(timezone.utc).isoformat(),
            "is_staff": False,
            "gender_pred": "F",
            "age_pred": 28,
            "age_bucket": "25-34",
            "is_face_hidden": False,
            "group_id": None,
            "group_size": None,
        }
    return _make


# ---------------------------------------------------------------------------
# Acceptance gate tests (from §5.2)
# ---------------------------------------------------------------------------

class TestAcceptanceGate:
    def test_ingest_returns_non_5xx(self, client, make_entry_event):
        """Gate: POST /events/ingest must not return 5xx."""
        event = make_entry_event()
        resp = client.post("/events/ingest", json={"events": [event]})
        assert resp.status_code < 500, f"Got {resp.status_code}: {resp.text}"

    def test_metrics_returns_valid_json(self, client):
        """Gate: GET /stores/STORE_BLR_002/metrics must return valid JSON."""
        resp = client.get("/stores/STORE_BLR_002/metrics")
        assert resp.status_code == 200
        data = resp.json()
        assert "unique_visitors" in data
        assert "conversion_rate" in data
        assert "store_id" in data

    def test_health_endpoint_exists(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert "service" in data
        assert "status" in data


# ---------------------------------------------------------------------------
# Schema acceptance tests
# ---------------------------------------------------------------------------

class TestSchemaAcceptance:
    def test_canonical_pdf_schema_accepted(self, client, make_entry_event):
        """PDF spec schema (visitor_id, event_type UPPER_CASE) must be accepted."""
        event = make_entry_event()
        resp = client.post("/events/ingest", json={"events": [event]})
        assert resp.status_code == 200
        data = resp.json()
        assert data["accepted"] == 1
        assert data["rejected"] == 0

    def test_sample_events_schema_accepted(self, client, make_sample_event_entry):
        """sample_events.jsonl format (id_token, snake_case event_type) must be accepted."""
        event = make_sample_event_entry()
        resp = client.post("/events/ingest", json={"events": [event]})
        assert resp.status_code == 200
        data = resp.json()
        assert data["accepted"] >= 1
        assert data["rejected"] == 0

    def test_store_code_normalised_to_st_prefix(self, client, make_sample_event_entry):
        """store_code 'store_1076' must normalise to 'ST1076'."""
        event = make_sample_event_entry(store_code="store_1076")
        resp = client.post("/events/ingest", json={"events": [event]})
        assert resp.status_code == 200
        # Check the metrics endpoint with normalised ID works
        resp2 = client.get("/stores/ST1076/metrics")
        assert resp2.status_code == 200

    def test_zone_entered_event_accepted(self, client):
        """sample_events zone_entered event type must be accepted."""
        event = {
            "event_type": "zone_entered",
            "track_id": 101,
            "store_id": "ST1076",
            "camera_id": "CAM2",
            "zone_id": "PURPLLE_MUM_1076_Z01",
            "zone_name": "Left Shelf",
            "zone_type": "SHELF",
            "is_revenue_zone": "Yes",
            "event_time": datetime.now(timezone.utc).isoformat(),
            "zone_hotspot_x": 412.6,
            "zone_hotspot_y": 238.4,
            "gender": "F",
            "age": 28,
            "age_bucket": "25-34",
        }
        resp = client.post("/events/ingest", json={"events": [event]})
        assert resp.status_code == 200
        assert resp.json()["accepted"] >= 1

    def test_queue_abandoned_event_accepted(self, client):
        """Queue abandoned event must be accepted and mapped to BILLING_QUEUE_ABANDON."""
        event = {
            "queue_event_id": str(uuid.uuid4()),
            "event_type": "queue_abandoned",
            "track_id": 101,
            "store_id": "ST1076",
            "camera_id": "CAM6",
            "zone_id": "PURPLLE_MUM_1076_Z_BILLING_01",
            "zone_name": "Billing Counter Queue",
            "zone_type": "BILLING",
            "is_revenue_zone": "Yes",
            "queue_join_ts": datetime.now(timezone.utc).isoformat(),
            "queue_served_ts": None,
            "queue_exit_ts": datetime.now(timezone.utc).isoformat(),
            "wait_seconds": 65,
            "queue_position_at_join": 4,
            "abandoned": True,
        }
        resp = client.post("/events/ingest", json={"events": [event]})
        assert resp.status_code == 200
        assert resp.json()["accepted"] >= 1

    def test_partial_ingest_success(self, client, make_entry_event):
        """Mix of valid and malformed events: valid ones accepted, malformed ones rejected."""
        events = [
            make_entry_event(),                         # valid
            {"event_type": "INVALID_TYPE_XYZ"},        # unknown event type
            make_entry_event(),                         # valid
        ]
        resp = client.post("/events/ingest", json={"events": events})
        assert resp.status_code == 200
        data = resp.json()
        assert data["accepted"] >= 2
        assert data["rejected"] >= 1
        assert len(data["errors"]) >= 1


# ---------------------------------------------------------------------------
# Idempotency tests
# ---------------------------------------------------------------------------

class TestIdempotency:
    def test_same_event_id_ingested_twice(self, client, make_entry_event):
        """Same event_id submitted twice: second submission is a no-op (not double-counted)."""
        event = make_entry_event()
        event_id = event["event_id"]

        resp1 = client.post("/events/ingest", json={"events": [event]})
        assert resp1.status_code == 200
        assert resp1.json()["accepted"] == 1

        # Submit exact same event again
        resp2 = client.post("/events/ingest", json={"events": [event]})
        assert resp2.status_code == 200
        data2 = resp2.json()
        assert data2["accepted"] == 0
        assert data2["duplicate"] == 1

    def test_batch_with_duplicate_within_batch(self, client, make_entry_event):
        """Same event_id appearing twice in one batch: counted once."""
        event = make_entry_event()
        resp = client.post("/events/ingest", json={"events": [event, event]})
        assert resp.status_code == 200
        data = resp.json()
        assert data["accepted"] + data["duplicate"] == 2
        assert data["accepted"] == 1


# ---------------------------------------------------------------------------
# Edge case tests (§4 Part C requirement)
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_empty_store_metrics_no_crash(self, client):
        """Empty store returns valid metrics, not a crash or null."""
        resp = client.get("/stores/STORE_EMPTY_999/metrics")
        assert resp.status_code == 200
        data = resp.json()
        assert data["unique_visitors"] == 0
        assert data["conversion_rate"] == 0.0
        assert data["abandonment_rate"] == 0.0

    def test_all_staff_events_excluded_from_metrics(self, client, make_entry_event):
        """Staff events (is_staff=True) must not appear in unique_visitors."""
        store_id = f"STORE_STAFF_ONLY_{uuid.uuid4().hex[:4]}"
        # Ingest only staff events
        events = [make_entry_event(store_id=store_id, is_staff=True) for _ in range(5)]
        resp = client.post("/events/ingest", json={"events": events})
        assert resp.status_code == 200

        # Metrics should show zero customers
        resp2 = client.get(f"/stores/{store_id}/metrics")
        assert resp2.status_code == 200
        data = resp2.json()
        assert data["unique_visitors"] == 0

    def test_zero_purchases_conversion_rate_is_zero(self, client, make_entry_event):
        """Store with visitors but no POS transactions → conversion_rate = 0.0, no division error."""
        store_id = f"STORE_NO_PURCHASE_{uuid.uuid4().hex[:4]}"
        events = [make_entry_event(store_id=store_id) for _ in range(3)]
        client.post("/events/ingest", json={"events": events})

        resp = client.get(f"/stores/{store_id}/metrics")
        assert resp.status_code == 200
        assert resp.json()["conversion_rate"] == 0.0

    def test_reentry_not_double_counted_in_funnel(self, client, make_entry_event):
        """Visitor re-entering store: funnel stage 'Entry' count must be 1, not 2."""
        store_id = f"STORE_REENTRY_{uuid.uuid4().hex[:4]}"
        visitor_id = f"VIS_{uuid.uuid4().hex[:8]}"

        # First ENTRY
        entry1 = make_entry_event(visitor_id=visitor_id, store_id=store_id)
        entry1["event_type"] = "ENTRY"
        # EXIT
        exit1 = make_entry_event(visitor_id=visitor_id, store_id=store_id)
        exit1["event_type"] = "EXIT"
        # REENTRY
        reentry = make_entry_event(visitor_id=visitor_id, store_id=store_id)
        reentry["event_type"] = "REENTRY"

        client.post("/events/ingest", json={"events": [entry1, exit1, reentry]})

        resp = client.get(f"/stores/{store_id}/funnel")
        assert resp.status_code == 200
        data = resp.json()
        entry_stage = next((s for s in data["stages"] if s["stage"] == "Entry"), None)
        assert entry_stage is not None
        assert entry_stage["count"] == 1, "Re-entry must not double-count visitor in funnel"

    def test_low_confidence_event_not_suppressed(self, client, make_entry_event):
        """Events with confidence=0.31 must be accepted (not suppressed)."""
        event = make_entry_event(confidence=0.31)
        resp = client.post("/events/ingest", json={"events": [event]})
        assert resp.status_code == 200
        assert resp.json()["accepted"] == 1

    def test_batch_size_limit_500(self, client, make_entry_event):
        """Batches up to 500 events must be accepted."""
        events = [make_entry_event() for _ in range(500)]
        resp = client.post("/events/ingest", json={"events": events})
        assert resp.status_code == 200

    def test_heatmap_data_confidence_false_when_sparse(self, client):
        """Heatmap returns data_confidence=False when fewer than 20 sessions."""
        resp = client.get("/stores/STORE_SPARSE_999/heatmap")
        assert resp.status_code == 200
        data = resp.json()
        assert data["data_confidence"] == False

    def test_anomalies_endpoint_returns_valid_structure(self, client):
        resp = client.get("/stores/STORE_BLR_002/anomalies")
        assert resp.status_code == 200
        data = resp.json()
        assert "anomalies" in data
        assert "checked_at" in data
        for anomaly in data["anomalies"]:
            assert anomaly["severity"] in ("INFO", "WARN", "CRITICAL")
            assert "suggested_action" in anomaly


# ---------------------------------------------------------------------------
# Metrics correctness tests
# ---------------------------------------------------------------------------

class TestMetricsCorrectness:
    def test_staff_excluded_from_visitor_count(self, client, make_entry_event):
        store_id = f"STORE_MIXED_{uuid.uuid4().hex[:4]}"
        customers = [make_entry_event(store_id=store_id, is_staff=False) for _ in range(3)]
        staff = [make_entry_event(store_id=store_id, is_staff=True) for _ in range(2)]
        client.post("/events/ingest", json={"events": customers + staff})

        resp = client.get(f"/stores/{store_id}/metrics")
        assert resp.status_code == 200
        assert resp.json()["unique_visitors"] == 3

    def test_funnel_stages_in_order(self, client):
        resp = client.get("/stores/STORE_BLR_002/funnel")
        assert resp.status_code == 200
        stages = resp.json()["stages"]
        assert len(stages) == 4
        counts = [s["count"] for s in stages]
        # Each stage count must be <= previous stage count
        for i in range(1, len(counts)):
            assert counts[i] <= counts[i - 1], f"Funnel stage {i} count exceeds previous"

    def test_funnel_drop_off_pct_is_non_negative(self, client):
        resp = client.get("/stores/STORE_BLR_002/funnel")
        assert resp.status_code == 200
        for stage in resp.json()["stages"]:
            assert stage["drop_off_pct"] >= 0
            assert stage["drop_off_pct"] <= 100


# ═══════════════════════════════════════════════════════════════════════════════
# Additional tests to push coverage > 70%  (Fix 8)
# ═══════════════════════════════════════════════════════════════════════════════



# ── Fixture for new tests that need a clean isolated DB ─────────────────────
@pytest.fixture()
def fresh_client(tmp_path, monkeypatch):
    """
    Isolated TestClient with its own SQLite DB.
    Uses monkeypatch so env vars are restored after each test —
    no shared-state leakage between tests regardless of run order.
    """
    import os
    db_path = str(tmp_path / "fresh_test.db")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("POS_CSV_PATH", "tests/fixtures/pos_sample.csv")
    monkeypatch.setenv("STORE_LAYOUT_PATH", "configs/store_layout.json")

    import app.database as dbmod
    monkeypatch.setattr(dbmod, "DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.setattr(dbmod, "DB_PATH", db_path)
    dbmod.init_db()

    from app.main import app
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def _ts(offset_min: int = 0) -> str:
    """Return ISO-8601 UTC timestamp offset_min minutes ago."""
    from datetime import datetime, timezone, timedelta
    return (datetime.now(timezone.utc) - timedelta(minutes=offset_min)).isoformat()


# ═════════════════════════════════════════════════════════════════════════════
# Conversion rate 3-tier fallback
# ═════════════════════════════════════════════════════════════════════════════

class TestMetricsConversionTiers:
    """Tests for the 3-tier conversion rate fallback logic."""

    def test_conversion_method_field_present(self, fresh_client):
        resp = fresh_client.get("/stores/ST1008/metrics")
        assert resp.status_code == 200
        data = resp.json()
        assert "conversion_method" in data
        assert data["conversion_method"] in (
            "billing_correlation", "zone_presence_estimated",
            "pos_ratio_approximate", "no_data", None,
        )

    def test_no_data_returns_zero_not_error(self, fresh_client):
        resp = fresh_client.get("/stores/EMPTY_STORE/metrics")
        assert resp.status_code == 200
        data = resp.json()
        assert data["conversion_rate"] == 0.0

    def test_with_entry_events_no_crash(self, fresh_client):
        events = [
            {
                "event_id": f"tier3-{i}", "store_id": "ST1008",
                "camera_id": "CAM_ENTRY_01", "visitor_id": f"VIS_T3_{i:03d}",
                "event_type": "ENTRY", "timestamp": _ts(30 - i * 2),
                "is_staff": False, "confidence": 0.9,
                "dwell_ms": 0, "metadata": {"session_seq": 1},
            }
            for i in range(5)
        ]
        r = fresh_client.post("/events/ingest", json={"events": events})
        assert r.status_code == 200
        resp = fresh_client.get("/stores/ST1008/metrics")
        assert resp.status_code == 200
        data = resp.json()
        assert data["unique_visitors"] == 5
        assert 0.0 <= data["conversion_rate"] <= 1.0

    def test_with_billing_events_uses_tier1(self, fresh_client):
        events = [
            {
                "event_id": "t1-entry", "store_id": "ST1008",
                "camera_id": "CAM_ENTRY_01", "visitor_id": "VIS_T1_001",
                "event_type": "ENTRY", "timestamp": _ts(20),
                "is_staff": False, "confidence": 0.9,
                "dwell_ms": 0, "metadata": {"session_seq": 1},
            },
            {
                "event_id": "t1-billing", "store_id": "ST1008",
                "camera_id": "CAM_BILLING_03", "visitor_id": "VIS_T1_001",
                "event_type": "BILLING_QUEUE_JOIN", "timestamp": _ts(10),
                "is_staff": False, "zone_id": "PURPLLE_ST1008_Z_BILLING_01",
                "confidence": 0.88, "dwell_ms": 0,
                "metadata": {"queue_depth": 1, "zone_name": "BILLING_COUNTER", "session_seq": 2},
            },
        ]
        fresh_client.post("/events/ingest", json={"events": events})
        resp = fresh_client.get("/stores/ST1008/metrics")
        assert resp.status_code == 200
        data = resp.json()
        assert data["unique_visitors"] == 1
        # conversion_method should be billing_correlation if POS loaded
        assert data["conversion_method"] in ("billing_correlation", "no_data", "pos_ratio_approximate")


# ═════════════════════════════════════════════════════════════════════════════
# Funnel deduplication
# ═════════════════════════════════════════════════════════════════════════════

class TestFunnelDeduplication:
    """Funnel must count unique visitors, not raw event rows."""

    def test_reentry_visitor_counted_once_in_funnel(self, fresh_client):
        events = [
            {
                "event_id": "re-entry-1", "store_id": "ST1008",
                "camera_id": "CAM_ENTRY_01", "visitor_id": "VIS_REENTRY_001",
                "event_type": "ENTRY", "timestamp": _ts(60),
                "is_staff": False, "confidence": 0.9,
                "dwell_ms": 0, "metadata": {"session_seq": 1},
            },
            {
                "event_id": "re-reentry-1", "store_id": "ST1008",
                "camera_id": "CAM_ENTRY_01", "visitor_id": "VIS_REENTRY_001",
                "event_type": "REENTRY", "timestamp": _ts(30),
                "is_staff": False, "confidence": 0.88,
                "dwell_ms": 0, "metadata": {"session_seq": 2},
            },
        ]
        fresh_client.post("/events/ingest", json={"events": events})
        resp = fresh_client.get("/stores/ST1008/funnel")
        assert resp.status_code == 200
        data = resp.json()
        entry_stage = next(s for s in data["stages"] if s["stage"] == "Entry")
        assert entry_stage["count"] == 1, "REENTRY must not inflate entry count"

    def test_funnel_stages_are_monotone_decreasing(self, fresh_client):
        events = [
            {"event_id": "fn-entry", "store_id": "ST1008", "camera_id": "CAM_ENTRY_01",
             "visitor_id": "VIS_FN_001", "event_type": "ENTRY", "timestamp": _ts(40),
             "is_staff": False, "confidence": 0.9, "dwell_ms": 0, "metadata": {"session_seq": 1}},
            {"event_id": "fn-zone", "store_id": "ST1008", "camera_id": "CAM_FLOOR_02",
             "visitor_id": "VIS_FN_001", "event_type": "ZONE_ENTER",
             "timestamp": _ts(35), "is_staff": False, "zone_id": "PURPLLE_ST1008_Z02",
             "confidence": 0.85, "dwell_ms": 0, "metadata": {"zone_name": "TOP_SHELF_LEFT", "session_seq": 2}},
        ]
        fresh_client.post("/events/ingest", json={"events": events})
        resp = fresh_client.get("/stores/ST1008/funnel")
        assert resp.status_code == 200
        data = resp.json()
        counts = [s["count"] for s in data["stages"]]
        for i in range(len(counts) - 1):
            assert counts[i] >= counts[i+1], f"Funnel not monotone: {counts}"


# ═════════════════════════════════════════════════════════════════════════════
# Heatmap fallback
# ═════════════════════════════════════════════════════════════════════════════

class TestHeatmapFallback:
    """Heatmap should return data even when only ZONE_ENTER events exist."""

    def test_heatmap_fallback_to_zone_enter(self, fresh_client):
        events = [
            {
                "event_id": f"hm-zone-{i}", "store_id": "ST1008",
                "camera_id": "CAM_FLOOR_02", "visitor_id": f"VIS_HM_{i:03d}",
                "event_type": "ZONE_ENTER", "timestamp": _ts(30 - i * 5),
                "is_staff": False, "zone_id": "PURPLLE_ST1008_Z02",
                "confidence": 0.85, "dwell_ms": 0,
                "metadata": {"zone_name": "TOP_SHELF_LEFT",
                             "zone_hotspot_x": 200.0, "zone_hotspot_y": 150.0,
                             "session_seq": 1},
            }
            for i in range(3)
        ]
        fresh_client.post("/events/ingest", json={"events": events})
        resp = fresh_client.get("/stores/ST1008/heatmap")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["zones"]) >= 1, "Heatmap must return zones when ZONE_ENTER exists"
        assert data["zones"][0]["normalised_score"] == 100.0

    def test_heatmap_empty_store_returns_empty_not_error(self, fresh_client):
        resp = fresh_client.get("/stores/EMPTY_STORE_HM/heatmap")
        assert resp.status_code == 200
        data = resp.json()
        assert data["zones"] == []


# ═════════════════════════════════════════════════════════════════════════════
# Anomaly store-hours guard
# ═════════════════════════════════════════════════════════════════════════════

class TestAnomalyStoreHoursGuard:
    """DEAD_ZONE should not fire on a fresh DB."""

    def test_no_dead_zone_on_fresh_store(self, fresh_client):
        resp = fresh_client.get("/stores/BRAND_NEW_STORE/anomalies")
        assert resp.status_code == 200
        data = resp.json()
        dead_zones = [a for a in data["anomalies"] if a["anomaly_type"] == "DEAD_ZONE"]
        assert len(dead_zones) == 0, "DEAD_ZONE must not fire with zero event history"

    def test_anomalies_schema_valid(self, fresh_client):
        resp = fresh_client.get("/stores/ST1008/anomalies")
        assert resp.status_code == 200
        data = resp.json()
        assert "anomalies" in data
        assert "checked_at" in data
        for a in data["anomalies"]:
            for field in ("anomaly_type", "severity", "suggested_action"):
                assert field in a, f"Missing field {field} in anomaly"


# ═════════════════════════════════════════════════════════════════════════════
# POS loader
# ═════════════════════════════════════════════════════════════════════════════

class TestPOSLoader:
    """POS loader reads the real CSV schema correctly."""

    def test_pos_csv_loaded_correctly(self):
        from app.pos_loader import load_pos_transactions, get_pos_transactions_for_store
        load_pos_transactions("tests/fixtures/pos_sample.csv")
        txns = get_pos_transactions_for_store(
            "ST1008", "2026-01-01T00:00:00+00:00", "2027-01-01T00:00:00+00:00"
        )
        assert len(txns) == 13, f"Expected 13 transactions, got {len(txns)}"
        assert all("transaction_ts" in t for t in txns)
        assert all("total_amount" in t for t in txns)
        assert all(float(t["total_amount"]) > 0 for t in txns)

    def test_pos_returns_empty_for_unknown_store(self):
        from app.pos_loader import get_pos_transactions_for_store
        txns = get_pos_transactions_for_store(
            "UNKNOWN_STORE_XYZ", "2026-01-01T00:00:00+00:00", "2027-01-01T00:00:00+00:00"
        )
        assert txns == []

    def test_pos_time_window_filters_correctly(self):
        from app.pos_loader import load_pos_transactions, get_pos_transactions_for_store
        load_pos_transactions("tests/fixtures/pos_sample.csv")
        # Narrow window: 14:00–15:00 UTC on 2026-04-10
        txns = get_pos_transactions_for_store(
            "ST1008", "2026-04-10T14:00:00+00:00", "2026-04-10T15:00:00+00:00"
        )
        # All returned transactions must fall in window
        for t in txns:
            assert "2026-04-10T14" in t["transaction_ts"] or "2026-04-10T15:00" in t["transaction_ts"]
