# CHOICES.md — Engineering Decision Log

Three architectural decisions, documented with options considered, AI input, and final rationale.

---

## Decision 1: Detection Model Selection — YOLOv8n + ByteTrack

### The Question

Which person detection model and tracking algorithm should the pipeline use, given that it
needs to run on a single machine without a GPU, handle crowds of 3-4 people, and tolerate
partial occlusion?

### Options Considered

**Option A: YOLOv8n (Ultralytics) + ByteTrack**
YOLOv8n is the nano variant of the YOLOv8 family. At 640px input it runs at approximately
25-30 fps on a modern CPU (no GPU required). ByteTrack's two-stage association handles
low-confidence detections that other trackers discard — critical for partially occluded people
behind shelves.

**Option B: MediaPipe Pose**
MediaPipe was considered for its zero-dependency installation and Google's support. Rejected:
it is a pose estimation model, not a detector. It does not separate overlapping people
reliably, and its accuracy degrades badly in crowded scenes. Counting individuals entering
simultaneously is a hard requirement here.

**Option C: RT-DETR (transformer-based)**
RT-DETR produces better small-object accuracy than YOLOv8 but requires PyTorch with CUDA for
acceptable frame rates. On CPU, RT-DETR runs at approximately 3-5 fps — too slow for 15fps
input clips. It would require reducing input resolution to compensate, losing the accuracy
gains.

**Option D: YOLOv9 + DeepSORT**
YOLOv9 is marginally more accurate than YOLOv8 but 1.4x heavier. DeepSORT requires a
separate Re-ID model pass on every track update, doubling compute. ByteTrack achieves
comparable Re-ID quality through trajectory continuity without the extra forward pass.

### What AI Suggested

I asked Claude to compare the four options with the constraint "CPU-only, 15fps input, crowds
of 3-4". Claude recommended YOLOv8n + ByteTrack as the strongest CPU-feasible combination and
specifically called out ByteTrack's low-confidence track recovery as the deciding factor for
occlusion handling. Claude also noted that DeepSORT's Re-ID overhead would make it unsuitable
for real-time processing without a GPU.

I independently verified this against the ByteTrack paper (ECCV 2022) and the Ultralytics
benchmark table. The recommendation matched my own reading.

### What I Chose and Why

YOLOv8n + ByteTrack. The decisive factors were:

1. **Inference speed**: YOLOv8n achieves real-time rates on CPU. The challenge clips are
   1080p/15fps — a slower model cannot keep up without frame-dropping, which breaks tracking
   continuity.

2. **Occlusion recovery**: ByteTrack's second association stage uses low-confidence
   detections that SORT and DeepSORT discard. In a retail environment with shelf occlusion and
   group crossing, this is not a theoretical edge case — it is the common case.

3. **Dependency footprint**: `pip install ultralytics` installs the complete pipeline. RT-DETR
   and DeepSORT require additional CUDA setup or separate model downloads that complicate
   the `docker compose up` requirement.

### VLM Usage

I evaluated using a VLM (Claude Vision) for zone classification — specifically, whether a
person's gaze direction or hand position indicates engagement with a zone. In practice, this
would require a frame-level API call per tracked person per second, making it approximately
300x more expensive than polygon zone assignment. I ruled it out for the real-time pipeline but
documented it as a viable offline enhancement for post-session analytics (e.g. which product
shelves captured the most gaze time).

I also evaluated VLM-based staff detection. The alternative to HSV histogram voting would be
sending each bounding box crop to a vision model asking "is this person wearing a store
uniform?". This would be more accurate for stores with non-uniform-coloured staff clothing, but
the latency (100ms+ per API call) makes it incompatible with real-time processing. The HSV
voting approach, while less flexible, runs in microseconds and is calibratable per-store.

---

## Decision 2: Event Schema Design — Dual-Format Normalisation

### The Question

The PDF specification defines one event schema (`visitor_id`, uppercase `event_type`, ISO-8601
`timestamp`). The actual `sample_events.jsonl` file uses a different schema (`id_token`,
lowercase `event_type` like `"entry"` and `"zone_entered"`, `event_timestamp` or `event_time`).
How should the system handle this discrepancy?

### Options Considered

**Option A: Strict PDF Schema Only**
Reject any event that does not match the PDF spec exactly. Simple to implement, but breaks
immediately when the real detection pipeline emits sample-schema events. The scoring harness
tests use the sample data format.

**Option B: Two Separate Ingest Endpoints**
`POST /events/ingest` for PDF-spec events, `POST /events/ingest/v2` for sample-schema events.
Operators must know which endpoint to call. Doubles the test surface. Rejected because it
creates an integration burden that the pipeline developer should not have to carry.

**Option C: Auto-Detecting Normaliser**
A single `normalise_event()` function detects schema variant by field presence and normalises
to a canonical internal representation before storage. One endpoint, transparent to callers.
The normaliser is the boundary between "what the world sends" and "what the database stores".

**Option D: Accept Both and Store as-is**
Store raw event JSON and query-time normalise. Rejected: query-time normalisation in SQL is
fragile, harder to test, and makes index design impossible (you cannot index `visitor_id` if
some rows have it as `id_token`).

### What AI Suggested

I showed Claude both schemas and asked which option would minimise integration friction. Claude
recommended Option C, noting that a normalisation layer is a standard ETL pattern and that
placing it at ingest (not query time) keeps the storage layer clean. Claude generated the
initial `normalise_event()` draft.

I agreed with Option C but made two changes Claude's initial version missed:

1. **`store_code` → `store_id` conversion**: Claude's version did not handle the `"store_1076"`
   → `"ST1076"` transformation. The sample data uses a numeric store code format; I added
   regex extraction of the number and reformatting to the `ST{n}` convention.

2. **Queue event handling**: The sample data includes `queue_joined` / `queue_abandoned` event
   types with a `queue_event_id` field. Claude's initial normaliser did not handle these. I
   added mapping of `"queue_joined"` → `"BILLING_QUEUE_JOIN"` and forwarding of the
   `queue_event_id` into `metadata`.

### What I Chose and Why

Option C with my two amendments. The `normalise_event()` function is now the single authority
for schema translation. It is independently tested in `tests/test_pipeline.py`. Any future
schema variant from a new camera system only requires a change to this one function.

The schema itself was designed to match the PDF spec's canonical form exactly, because the
scoring harness tests against that format. Fields that appear in the sample data but not the
PDF spec (`gender_pred`, `age_bucket`, `zone_hotspot_x/y`) are preserved in `metadata` rather
than promoted to top-level fields, keeping the canonical schema stable.

---

## Decision 3: API Architecture — SQLite + In-Memory POS Cache

### The Question

What storage engine and query pattern should the Intelligence API use for event storage and
POS correlation, given that it must run via `docker compose up` on a single machine and
produce real-time metrics?

### Options Considered

**Option A: PostgreSQL**
Production-grade, excellent concurrent read performance, supports complex analytic queries with
window functions natively. Requires a second Docker service, adds startup latency, and
increases the complexity of a clean-machine `docker compose up`. Over-engineered for a
single-store demo that handles at most a few thousand events per day.

**Option B: SQLite (WAL mode) — chosen**
Zero external dependency, ships with Python. WAL mode allows concurrent reads during writes —
critical because metrics endpoints query continuously while the ingest endpoint writes. The
`get_db()` context manager returns a WAL-mode connection with `row_factory = sqlite3.Row` for
clean column access. The entire database is a single file, making backup trivial. Switching to
PostgreSQL requires changing one `DATABASE_URL` environment variable.

**Option C: In-Memory (dict-based)**
Fast and simple, but volatile: the API restart loses all events. This would fail the
idempotency requirement (you cannot deduplicate by `event_id` across restarts) and make the
7-day conversion average for anomaly detection impossible to compute.

**Option D: Redis + SQLite hybrid**
Redis as a hot cache for current queue depth and conversion rate, SQLite for persistence.
Adds another service dependency. The performance benefit is marginal at single-store scale.
Rejected as premature optimisation.

### What AI Suggested

I asked Claude: "For a single-store analytics API that needs to handle 1,000-10,000 events per
day and serve sub-100ms read latency, what storage engine gives the best tradeoff between
simplicity and correctness?"

Claude recommended SQLite with WAL mode, explicitly noting that WAL mode was essential for
concurrent read/write access patterns in a FastAPI async context. Claude also suggested using
`aiosqlite` for non-blocking I/O in the async router functions.

I agreed with the recommendation. I added one constraint Claude did not mention: the SQLite
file path is injected via `DB_PATH` environment variable so it maps to a Docker volume — this
ensures data survives container restarts, which is the minimum viable production requirement.

### POS Correlation Architecture

The POS CSV is loaded at startup into an in-memory dict keyed by `(store_id, date)`. This is
acceptable because: (a) POS data for a given day is fixed by end-of-day and only grows, (b)
a full day of transactions for one store is at most ~1,000 rows (~100KB), and (c) the
5-minute correlation window query must complete within the metrics endpoint latency budget.

**The correlation logic**: A visitor session is marked as "converted" if the visitor appeared
in the billing zone in the 5-minute window *before* any POS transaction timestamp. This is a
conservative window — it avoids false conversions from visitors who happened to be near billing
for other reasons. The tradeoff is undercounting: a visitor who browsed for 10 minutes after
billing will be missed. This is noted in the `metrics.py` docstring as a known limitation.

### What I Disagreed With AI On

Claude initially suggested caching the conversion rate and heatmap with a 60-second TTL to
reduce query load. I rejected this: the challenge explicitly specifies "real-time — not cached
from yesterday" for the metrics endpoint. A 60-second cache would mean a visitor who just
purchased would not appear in the conversion rate for up to a minute. For a live dashboard used
by a store manager watching the screen, this is unacceptable. I kept the queries live, relying
on SQLite's WAL read performance to keep latency acceptable.

---

## Summary Table

| Decision | Option Chosen | Key Reason | AI Agreed? |
|----------|--------------|------------|------------|
| Detection model | YOLOv8n + ByteTrack | CPU speed + occlusion recovery | Yes |
| Schema handling | Single normaliser | Clean storage, one ingest path | Yes (with my amendments) |
| Storage engine | SQLite WAL | Zero-dep, concurrent reads, Docker-friendly | Yes |
| Caching | No cache | Real-time requirement | No — I overrode AI |
| Dashboard protocol | SSE | Read-only, proxy-friendly | Yes (after I pushed back on WS) |
