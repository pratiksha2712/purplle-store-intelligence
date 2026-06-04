# AI_PROMPTS.md — Real Prompt Sessions with Claude

This document shows the actual multi-turn conversations used during development,
including where AI suggestions were accepted, modified, or overridden.

---

## Session 1 — Detection Model Selection

**My Prompt:**
```
I need to detect and track people in a retail store CCTV setup. I have 4 cameras:
1 entry/exit, 2 zone cameras, 1 billing area. The system needs to run on CPU only
(no GPU), handle 15fps input, and count 3-4 people simultaneously. What detection
model and tracking algorithm would you recommend? Constraints: must work via
`docker compose up`, no extra GPU deps.
```

**Claude's Response (summary):**
Recommended YOLOv8n + ByteTrack. Key reasoning: YOLOv8n achieves 25-30fps on CPU
at 640px input. ByteTrack's two-stage IoU association recovers occluded tracks
(critical in retail with shelf obstructions). Suggested DeepSORT as alternative
but noted the Re-ID overhead doubles CPU usage.

**What I changed:**
Claude initially suggested `yolov8s.pt` (small). I overrode to `yolov8n.pt` (nano)
because the challenge runs in Docker on a single machine without guaranteed specs.
The nano model is ~6x faster on CPU. Accuracy trade-off is acceptable at retail
crowd density (rarely >5 people in frame simultaneously).

**Why it mattered:**
`yolov8s` at 640px runs ~8fps on CPU. `yolov8n` runs ~28fps. At 15fps input with
frame_skip=2, nano gives comfortable headroom; small would drop frames.

---

## Session 2 — Entry/Exit Line Crossing vs Bounding-Box Heuristic

**My Prompt:**
```
For my entry camera, I need to detect when someone enters vs exits the store.
The camera is mounted above the entry threshold looking down. Two approaches:
(A) virtual crossing line — person crosses a horizontal line in the lower 50%
    of the frame = ENTRY, upper 50% = EXIT
(B) bounding-box heuristic — if bbox first appears in top 30% of frame = ENTRY

Which is more reliable? The camera gives me normalised coordinates 0-1.
```

**Claude's Response (summary):**
Strongly recommended option A (crossing line). Reasoning: bbox appearance heuristic
fires ENTRY for any person who walks into frame anywhere — including someone walking
past the door without entering. CrossingLine with direction detection is far more
precise. Claude provided the initial CrossingLine implementation with `which_side()`
and `detect_crossing()` methods.

**What I accepted:**
The CrossingLine architecture. Claude's implementation was correct.

**What I modified:**
Claude's initial version used a fixed `y=0.5` line. I changed it to load from
`store_layout.json` per camera, because:
1. Different store layouts have the threshold at different positions
2. The billing camera needs its own line for queue entry detection
3. Judges can calibrate per deployment without code changes

I added `_load_entry_line(layout_path, camera_id)` which reads `entry_line: {x1,y1,x2,y2}`
from the camera config. Fallback is `y=0.5` if not specified.

---

## Session 3 — Conversion Rate With No Billing Camera Data

**My Prompt:**
```
My conversion rate is always returning 0. Here's why: I need billing
ZONE_ENTER events to correlate with POS timestamps. But if the billing camera
hasn't been processed yet (e.g. clips being ingested incrementally), there are
no billing events and rate = 0/n = 0. This is misleading. What's a better strategy?
```

**Claude's Initial Response:**
Suggested caching yesterday's rate and showing "last known" when today's data is
insufficient. Also suggested a minimum-sample guard (require at least 10 visitors
before computing).

**Why I rejected the cache approach:**
The challenge specification says "real-time — not cached from yesterday". A cached
rate would fail the acceptance criteria. Showing stale data as if it were current
would score worse than showing 0.

**What I designed instead (AI helped refine):**
3-tier fallback strategy:
1. If BILLING_QUEUE_JOIN events exist → precise billing correlation
2. If only zone events exist → any visitor in store 5-min before a transaction
   is a candidate converted visitor (labelled "zone_presence_estimated")
3. If only ENTRY events → min(POS_transaction_count / visitors, 1.0)
   (labelled "pos_ratio_approximate")

Claude helped refine tier 2 — my initial version had a fencepost error where
I was comparing timestamps without timezone normalisation. Claude caught that
`win5 <= ze["timestamp"] <= txn["transaction_ts"]` fails when mixing UTC ISO
strings with and without +00:00 suffix. Fixed by normalising all timestamps to
`.isoformat()` via `datetime.fromisoformat(...replace("Z", "+00:00"))`.

---

## Session 4 — Schema Normalisation (Both Formats)

**My Prompt:**
```
The PDF spec uses: visitor_id, event_type: "ENTRY", timestamp
The actual sample_events.jsonl uses: id_token, event_type: "entry",
event_timestamp (not timestamp), store_code: "store_1076" (not store_id: "ST1076")

I need one ingest endpoint that accepts both. Options:
A) Two separate endpoints
B) A normalise_event() adapter on ingest
C) Accept-and-query-time-normalise (store raw JSON)
```

**Claude's Response:**
Recommended option B. One endpoint, normalise on ingest. Reasoning: keeps the
storage schema clean, allows proper SQL indexing on `visitor_id` and `store_id`,
and is a standard ETL pattern.

**What I changed:**
Claude's initial normalise_event() draft missed two things I found by inspecting
the real sample data:
1. `store_code: "store_1076"` → `store_id: "ST1076"` (regex extract the number)
2. Queue events have `queue_event_id` as primary key, not `event_id`

I added:
```python
if "store_code" in raw:
    m = re.search(r"(\d+)", raw["store_code"])
    store_id = f"ST{m.group(1)}" if m else raw["store_code"]
```

And:
```python
if "queue_event_id" in raw and "event_id" not in raw:
    event["event_id"] = raw["queue_event_id"]
```

---

## Session 5 — DEAD_ZONE False Positives

**My Prompt:**
```
My DEAD_ZONE anomaly fires immediately on startup for every zone.
This happens because on a fresh DB, every zone has last_visit = NULL
which is treated as "older than 30 minutes". This is a false positive
that will make every judge see anomalies the moment they start the service.
How do I fix this?
```

**Claude's Response:**
Suggested three guards:
1. Only fire anomalies during store open hours (read from layout JSON)
2. Require a minimum warm-up period (30 minutes of data) before any anomalies fire
3. DEAD_ZONE should only fire for zones that have had activity before — not zones
   with zero history

**What I accepted and implemented:**
All three guards. The warm-up check:
```python
first_event = conn.execute(
    "SELECT MIN(timestamp) FROM events WHERE store_id=? AND is_staff=0"
).fetchone()
if (now - first_event_dt).total_seconds() < 1800:
    return empty_response
```

The store-hours check reads `open_hours: {start, end}` from `store_layout.json`.
This means the anomaly endpoint respects the store's actual operating hours —
no spurious alerts at 3am.

**What I modified:**
Claude's open-hours check used `pytz` for timezone conversion. I simplified to
UTC-based string comparison since the challenge stores are in a single timezone
and judges run the service locally without timezone config.

---

## Session 6 — Multi-Camera Architecture

**My Prompt:**
```
I have 4 clips, not 1: entry camera, 2 zone cameras, billing camera.
Each camera should emit different event types. How should I architect
the pipeline to handle this? Current code assumes one clip.
```

**Claude's Response:**
Recommended a `camera_role` parameter (`entry | zone | billing`) that controls
which event types are emitted per clip. Also suggested a `run_all_cameras.py`
orchestrator that processes all clips sequentially and merges+deduplicates events
before ingest.

**What I accepted:**
The camera_role architecture. Each role uses different logic:
- `entry`: crossing-line ENTRY/EXIT
- `zone`: zone mapper ZONE_ENTER/EXIT/DWELL
- `billing`: billing queue tracker + BILLING_QUEUE_JOIN/ABANDON

**What I added that AI didn't suggest:**
`CrossCameraDeduplicator` — when an entry camera and zone camera both cover the
threshold area, the same person gets counted as ENTRY on both cameras. I added
a 10-second appearance similarity window that suppresses duplicate ENTRY events
from the second camera if appearance cosine similarity > 0.85.

Claude agreed this was necessary when I described the scenario but hadn't
proactively suggested it.
