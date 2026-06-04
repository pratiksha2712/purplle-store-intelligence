# Store Intelligence API
**Purplle Tech Challenge PS3** — CCTV → person detection → structured events → live metrics API → dashboard.

North-star metric: **offline store conversion rate** = purchasing visitors ÷ unique visitors.

---

## Quick Start — 5 Commands (no clips needed)

```bash
# 1. Start the API
docker compose up -d api

# 2. Verify it's healthy
curl http://localhost:8000/health

# 3. Seed with demo data (auto-detects pre-generated events or uses sample file)
python pipeline/replay_events.py --api-url http://localhost:8000

# 4. Open the live dashboard
open http://localhost:8000/dashboard

# 5. Check metrics JSON
curl http://localhost:8000/stores/ST1008/metrics | python3 -m json.tool
```

The dashboard **auto-seeds** itself after 3 seconds if the store has no events — judges see live data immediately after opening the URL.

---

## Running the 4-Camera Detection Pipeline

### Setup
```bash
pip install -r requirements.txt
pip install ultralytics==8.2.18   # YOLOv8 — separate to keep API image lean
```

### Place your 4 clips
```
store-intelligence/
└── clips/
    ├── CAM_1_entry.mp4           # Entry/exit camera
    ├── CAM_2_zone.mp4            # Zone camera 1
    ├── CAM_3_zone.mp4            # Zone camera 2
    └── CAM_4_billing.mp4         # Billing area camera
```

### Run all cameras at once
```bash
./run.sh \
  --entry-clip   clips/CAM_1_entry.mp4 \
  --zone-clips   clips/CAM_2_zone.mp4 clips/CAM_3_zone.mp4 \
  --billing-clip clips/CAM_4_billing.mp4 \
  --store-id     ST1008 \
  --api-url      http://localhost:8000
```

Events from all cameras are merged, cross-camera deduplicated, and ingested as one stream.
Merged output is saved to `outputs/ST1008_all_events_merged.jsonl`.

### What each camera produces

| Camera | `--camera-role` | Events emitted |
|--------|-----------------|----------------|
| Entry cam | `entry` | `ENTRY`, `EXIT`, `REENTRY` via crossing-line detection |
| Zone cam 1/2 | `zone` | `ZONE_ENTER`, `ZONE_EXIT`, `ZONE_DWELL` |
| Billing cam | `billing` | `BILLING_QUEUE_JOIN`, `BILLING_QUEUE_ABANDON` + billing zone events |

### Replay pre-generated events
If you already ran the pipeline and have a merged JSONL file:
```bash
python pipeline/replay_events.py \
  --events outputs/ST1008_all_events_merged.jsonl \
  --api-url http://localhost:8000
```

### Demo mode (no clips at all)
```bash
./run.sh --demo
# or:
python pipeline/replay_events.py --demo --api-url http://localhost:8000
```

---

## API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Service status, per-store last event timestamp, `STALE_FEED` warnings |
| `/stores/{id}/metrics` | GET | Unique visitors, conversion rate, avg dwell, queue depth, abandonment rate |
| `/stores/{id}/funnel` | GET | 4-stage funnel: Entry → Zone → Billing → Purchase with drop-off % |
| `/stores/{id}/heatmap` | GET | Zone scores 0–100. Falls back to ZONE_ENTER when no dwell data |
| `/stores/{id}/anomalies` | GET | Active anomalies: `BILLING_QUEUE_SPIKE`, `CONVERSION_DROP`, `DEAD_ZONE` |
| `/stores/{id}/stream` | GET | SSE live event feed (connects dashboard in real time) |
| `/events/ingest` | POST | Batch ingest ≤500 events. Idempotent by `event_id`. Both schemas accepted |
| `/dashboard` | GET | Live web dashboard — auto-seeds if empty |
| `/demo/seed` | POST | Seed sample events into DB (idempotent) |

### Ingest example
```bash
curl -X POST http://localhost:8000/events/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "events": [{
      "event_id": "550e8400-e29b-41d4-a716-446655440001",
      "store_id": "ST1008",
      "visitor_id": "VIS_abc123",
      "event_type": "ENTRY",
      "timestamp": "2026-04-10T14:00:00Z",
      "camera_id": "CAM_ENTRY_01",
      "is_staff": false,
      "confidence": 0.91,
      "dwell_ms": 0,
      "metadata": {"session_seq": 1}
    }]
  }'
```

### Metrics response
```json
{
  "store_id": "ST1008",
  "unique_visitors": 47,
  "conversion_rate": 0.34,
  "conversion_method": "billing_correlation",
  "avg_dwell_per_zone": [{"zone_id": "PURPLLE_ST1008_Z02", "avg_dwell_ms": 45000, "visit_count": 12}],
  "queue_depth": 2,
  "abandonment_rate": 0.08,
  "total_transactions": 16
}
```

**`conversion_method`** tells you which of the 3 tiers was used:
- `billing_correlation` — exact: billing ZONE_ENTER events + POS timestamps
- `zone_presence_estimated` — approximate: any zone event 5 min before a transaction
- `pos_ratio_approximate` — rough: POS count ÷ visitor count

---

## Running Tests

```bash
# All tests (must be ≥70% coverage — enforced by pytest.ini)
pytest tests/ -v --cov=app --cov=pipeline --cov-report=term-missing

# Quick check
pytest tests/ -q
```

Expected: **96 passed**.

---

## Project Structure

```
store-intelligence/
├── pipeline/
│   ├── detect.py              # Single-clip processor (entry/zone/billing role logic)
│   ├── run_all_cameras.py     # 4-camera orchestrator: merge + dedup + ingest
│   ├── tracker.py             # ByteTracker + Kalman filter + ReIDStore
│   ├── emit.py                # EventEmitter + normalise_event() (both schema formats)
│   ├── staff_filter.py        # HSV upper-body uniform classifier
│   ├── zone_mapper.py         # Polygon zone assignment (foot-point, not centroid)
│   ├── replay_events.py       # Replay any JSONL file or bundled sample into API
│   └── replay_sample.py       # Legacy demo replay
├── app/
│   ├── main.py                # FastAPI app, middleware, SSE, demo seed endpoint
│   ├── models.py              # Pydantic schemas
│   ├── database.py            # SQLite WAL, init_db, get_db
│   ├── ingestion.py           # POST /events/ingest — idempotent, both schemas
│   ├── metrics.py             # GET /metrics — 3-tier conversion rate fallback
│   ├── funnel.py              # GET /funnel — session-level, re-entry deduped
│   ├── heatmap.py             # GET /heatmap — ZONE_ENTER fallback when no dwell data
│   ├── anomalies.py           # GET /anomalies — store-hours guard, 30-min warmup
│   ├── health.py              # GET /health
│   ├── sse.py                 # EventBus for SSE live stream
│   └── pos_loader.py          # POS CSV in-memory cache (real schema)
├── dashboard/
│   └── index.html             # Live dashboard — SSE + polling fallback, auto-seed
├── configs/
│   ├── store_layout.json      # Zone polygons, camera entry lines, open hours
│   └── sample_events.jsonl    # Bundled sample data (13 events, both schema formats)
├── tests/
│   ├── conftest.py
│   ├── test_api.py            # 35 API tests incl. conversion tiers, heatmap fallback
│   ├── test_pipeline.py       # 38 pipeline unit tests
│   ├── test_anomalies.py      # 24 anomaly threshold tests
│   └── fixtures/
│       └── pos_sample.csv     # Real POS schema: order_id,order_date,order_time,...
├── docs/
│   ├── DESIGN.md              # Full architecture + AI-assisted decisions
│   ├── CHOICES.md             # 3 decisions with options/AI input/rationale
│   └── AI_PROMPTS.md          # 6 real prompt sessions with corrections documented
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── pytest.ini                 # Coverage enforced at 70%
├── .env.example
└── run.sh                     # 4-camera CLI wrapper
```

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `DATABASE_URL` | `sqlite:///./data/store_intelligence.db` | SQLite or PostgreSQL URL |
| `POS_CSV_PATH` | `configs/POS_-_sample_transactions.csv` | POS transactions CSV |
| `STORE_LAYOUT_PATH` | `configs/store_layout.json` | Zone polygons + camera config |
| `LOG_LEVEL` | `INFO` | Structured JSON log level |

Copy `.env.example` to `.env` to customise.

---

## Architecture Decisions

See [`docs/DESIGN.md`](docs/DESIGN.md) — full pipeline diagram, edge case table, AI-assisted decisions.

See [`docs/CHOICES.md`](docs/CHOICES.md) — 3 decisions with options, AI recommendations, and what was overridden.

See [`docs/AI_PROMPTS.md`](docs/AI_PROMPTS.md) — 6 real prompt sessions with specific corrections and reasoning.
