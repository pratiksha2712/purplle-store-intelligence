# DESIGN.md — Store Intelligence System Architecture

## Overview

This system transforms raw CCTV footage into a live retail analytics API. It is built in four
connected stages: a detection pipeline that processes video frames, an event emitter that
produces structured behavioural events, a REST API that ingests and queries those events, and a
live dashboard that shows store metrics in real time.

The north-star metric throughout every design decision is **offline store conversion rate**:
purchasing visitors ÷ total unique visitors in a session window. Every subsystem either
improves the accuracy of this number (detection layer) or makes it actionable (API and
dashboard).

---

## System Architecture

```
CCTV Clips (mp4)
      │
      ▼
┌─────────────────────────────────────────────────┐
│  Detection Layer  (pipeline/)                   │
│                                                 │
│  PersonDetector (YOLOv8n)                       │
│       │                                         │
│  ByteTracker  ←── Kalman prediction             │
│       │                                         │
│  StaffClassifier  (HSV upper-body histogram)    │
│       │                                         │
│  ZoneMapper  (polygon point-in-polygon)         │
│       │                                         │
│  ReIDStore  (cosine similarity on histograms)   │
│       │                                         │
│  EventEmitter  ──── structured events (JSONL)   │
└─────────────────────────────────────────────────┘
      │  POST /events/ingest (batches of ≤500)
      ▼
┌─────────────────────────────────────────────────┐
│  Intelligence API  (app/)  FastAPI + SQLite      │
│                                                 │
│  POST /events/ingest    → idempotent ingest     │
│  GET  /stores/{id}/metrics  → KPIs              │
│  GET  /stores/{id}/funnel   → conversion funnel │
│  GET  /stores/{id}/heatmap  → zone frequency    │
│  GET  /stores/{id}/anomalies → active alerts    │
│  GET  /health               → service status   │
│  GET  /stores/{id}/stream   → SSE live feed     │
│  GET  /dashboard            → live web UI       │
└─────────────────────────────────────────────────┘
      │  SSE (Server-Sent Events)
      ▼
┌─────────────────────────────────────────────────┐
│  Live Dashboard  (dashboard/index.html)          │
│  KPI cards, funnel, heatmap, anomalies, log     │
└─────────────────────────────────────────────────┘
```

---

## Detection Pipeline Design

### Frame Processing

Each video clip is processed frame-by-frame using OpenCV. YOLOv8n is the person detector —
chosen for its speed/accuracy balance on CPU and because its 640px input handles retail-density
well. Every bounding box with confidence ≥ 0.30 is forwarded to the tracker; low-confidence
detections are not suppressed but are emitted with their raw confidence score.

### Multi-Object Tracking

ByteTracker with a Kalman filter handles inter-frame identity. The two-stage IoU association
(high-score then low-score detections) is the key reason ByteTrack outperforms simple DeepSORT
in crowded scenes: it recovers tracks that were temporarily occluded by displays or other
customers rather than losing them.

The foot-point (bottom-centre of the bounding box) is used for all zone assignments, not the
bounding box centroid. A person's feet are a more reliable spatial signal than their torso —
especially when leaning over a shelf.

### Staff Detection

Store staff wear identifiable uniforms. The `StaffClassifier` extracts the upper 55% of each
bounding box (torso crop), computes an HSV colour histogram, and votes over a 5-frame window
before classifying as staff. The 5-frame vote prevents a brief uniform-coloured object in frame
from being mistakenly flagged. Staff events are emitted with `is_staff=true` and excluded from
all customer metrics computations.

### Re-Entry Detection

The `ReIDStore` maintains a gallery of appearance histograms indexed by visitor_id. When a new
detection appears after a gap, cosine similarity is computed against the gallery. A match above
0.85 similarity within a 30-minute window triggers a `REENTRY` event rather than a new `ENTRY`.
The 30-minute window is configurable: it represents the maximum time a customer might step out
(e.g. to a car) and return without a new shopping intent.

### Group Handling

When multiple people enter within 2 seconds and their bounding boxes are spatially adjacent,
they are assigned a shared `group_id`. Each person gets an individual `ENTRY` event. The
`group_id` field in metadata links them. This ensures entry counts are per-person (not
per-group), which is the correct denominator for conversion rate.

### Cross-Camera Deduplication

The floor camera (CAM_2) overlaps with the entry camera near the threshold zone. Tracks that
appear in both cameras within a 10-second window with appearance similarity ≥ 0.85 are merged
to the same `visitor_id`, preventing double-counting.

---

## Event Schema Design

The schema bridges two sources: the PDF specification and the actual `sample_events.jsonl` data
(which uses different field names and event type strings). The `normalise_event()` function in
`pipeline/emit.py` reconciles both formats on ingest:

- `id_token` → `visitor_id`
- `store_code` ("store_1076") → `store_id` ("ST1076")
- `event_timestamp` / `event_time` → `timestamp`
- `"entry"` / `"zone_entered"` → `"ENTRY"` / `"ZONE_ENTER"` (canonical uppercase)

All 8 event types are emitted: `ENTRY`, `EXIT`, `ZONE_ENTER`, `ZONE_EXIT`, `ZONE_DWELL`,
`BILLING_QUEUE_JOIN`, `BILLING_QUEUE_ABANDON`, `REENTRY`.

`ZONE_DWELL` fires every 30 seconds of continuous presence. `BILLING_QUEUE_ABANDON` requires
POS correlation: if a visitor exits the billing zone without a POS transaction following in
the next 5 minutes, they are marked as having abandoned.

---

## API Design

### Storage

SQLite in WAL (Write-Ahead Logging) mode was chosen for simplicity and zero-dependency
deployment. WAL mode allows concurrent reads during writes, which is critical since metrics
queries run continuously while the pipeline ingests events. A one-line `DATABASE_URL`
environment variable change switches to PostgreSQL for production scale.

### Idempotency

`POST /events/ingest` is idempotent by `event_id`. Duplicate events are silently skipped (not
rejected with a 4xx). This allows the pipeline to retry failed batches without concern for
double-counting. The endpoint returns partial success: events that pass validation are stored
even when others in the same batch are malformed.

### POS Correlation

POS transactions are loaded from CSV at startup into an in-memory dict keyed by
`(store_id, date)`. Conversion rate uses a 5-minute window: a visitor who was in the billing
zone in the 5 minutes preceding a POS transaction timestamp counts as converted for that
session. This window is intentionally conservative to avoid false conversions.

### Real-Time Delivery

SSE (Server-Sent Events) was chosen over WebSockets for the live dashboard. SSE is simpler:
no upgrade handshake, works through HTTP proxies and load balancers without configuration,
and is natively handled by the browser's `EventSource` API. The tradeoff — SSE is
server-to-client only — is acceptable since the dashboard does not need to send commands back
to the pipeline.

### Structured Logging

Every request logs a JSON object with `trace_id`, `store_id` (extracted from path), `endpoint`,
`latency_ms`, `event_count` (ingest only), and `status_code`. The `trace_id` is a UUID
generated per request. No raw stack traces are exposed in responses — exceptions are caught by
the global handler and returned as structured JSON with a `detail` field.

---

## AI-Assisted Decisions

### 1. Foot-point vs centroid for zone assignment

I asked Claude to compare strategies for assigning a person to a store zone when their
bounding box might span multiple zone polygons. Claude suggested using the centroid. I
disagreed: a 180cm person bounding box has its centroid at shoulder height, which can be inside
a neighbouring zone even when the person is clearly standing in the current one. I overrode
this to use the foot-point (bottom-centre, y=y2) after reasoning about physical floor geometry.
Claude agreed this was better after I explained the shelf-leaning scenario.

### 2. SSE vs WebSocket for the live dashboard

Claude initially suggested WebSockets, citing their bidirectional capability. I pushed back:
the dashboard is read-only and needs to work through Nginx without additional proxy
configuration. Claude then explicitly recommended SSE as the better fit for read-only live
dashboards, citing `EventSource`'s automatic reconnect behaviour and HTTP/2 multiplexing. I
adopted this recommendation.

### 3. Schema normalisation strategy

When I showed Claude the actual `sample_events.jsonl` file (which had a different schema from
the PDF spec), Claude suggested two separate ingest endpoints — one for each format. I
disagreed: this would require the operator to know which endpoint to call. Instead I asked
Claude to help design a single `normalise_event()` adapter function that detects the schema
variant by field presence (`id_token` vs `visitor_id`, `store_code` vs `store_id`) and
normalises on the way in. Claude generated the initial version of this function; I added the
`store_1076` → `ST1076` numeric-extraction logic and the `queue_event_id` handling after
inspecting the real data.

---

## Edge Cases Handled

| Edge Case | Handling |
|-----------|----------|
| Group entry | Each person gets individual ENTRY; group_id links metadata |
| Staff movement | HSV vote classifier, `is_staff=true`, excluded from metrics |
| Re-entry | ReID cosine sim against gallery; REENTRY event, not new ENTRY |
| Partial occlusion | ByteTracker Kalman prediction; confidence degraded gracefully |
| Billing queue buildup | `BILLING_QUEUE_JOIN` on zone entry when queue_depth > 0 |
| Empty store periods | API returns zero counts, never null or 5xx |
| Cross-camera overlap | 10s window + 0.85 similarity dedup |
| Low-confidence detections | Emitted with raw confidence; never silently dropped |

---

## Repository Structure

```
store-intelligence/
├── pipeline/          # Detection, tracking, event emission
│   ├── detect.py      # Main entry point + PersonDetector
│   ├── tracker.py     # ByteTracker + ReIDStore
│   ├── staff_filter.py
│   ├── zone_mapper.py
│   ├── emit.py        # EventEmitter + normalise_event()
│   └── replay_sample.py
├── app/               # FastAPI REST API
│   ├── main.py
│   ├── models.py
│   ├── ingestion.py
│   ├── metrics.py
│   ├── funnel.py
│   ├── heatmap.py
│   ├── anomalies.py
│   ├── health.py
│   ├── sse.py
│   ├── database.py
│   └── pos_loader.py
├── dashboard/         # Live web dashboard (Part E)
│   └── index.html
├── configs/           # Store layout, POS data
├── tests/             # Pytest suites with prompt blocks
├── docs/              # DESIGN.md, CHOICES.md
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── run.sh
```
