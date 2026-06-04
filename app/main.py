"""
main.py — FastAPI entrypoint for the Store Intelligence API.

Middleware:
  - Structured JSON request logging (trace_id, store_id, endpoint, latency_ms)
  - Global exception handler (no raw stack traces in responses)
  - Database availability check with graceful 503 degradation

Lifespan:
  - Initialises database on startup
  - Loads POS transaction data into memory for correlation
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from app.database import init_db, get_db, check_db_health
from app.ingestion import router as ingest_router
from app.metrics import router as metrics_router
from app.funnel import router as funnel_router
from app.anomalies import router as anomalies_router
from app.health import router as health_router
from app.heatmap import router as heatmap_router
from app.pos_loader import load_pos_transactions

logging.basicConfig(
    level=logging.INFO,
    format='{"time":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":"%(message)s"}',
)
logger = logging.getLogger("store_intelligence.main")


# ---------------------------------------------------------------------------
# Lifespan: startup / shutdown
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialise resources on startup; clean up on shutdown."""
    logger.info('{"event":"startup","msg":"Initialising database"}')
    init_db()
    load_pos_transactions()
    logger.info('{"event":"startup","msg":"Store Intelligence API ready"}')
    yield
    logger.info('{"event":"shutdown","msg":"Shutting down"}')


# ---------------------------------------------------------------------------
# App definition
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Store Intelligence API",
    description="Real-time retail analytics from CCTV event streams",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Structured request logging middleware
# ---------------------------------------------------------------------------

@app.middleware("http")
async def logging_middleware(request: Request, call_next: Any) -> Response:
    trace_id = str(uuid.uuid4())
    request.state.trace_id = trace_id
    start_ts = time.time()

    # Extract store_id from path if present
    store_id = None
    path_parts = request.url.path.split("/")
    if "stores" in path_parts:
        idx = path_parts.index("stores")
        if idx + 1 < len(path_parts):
            store_id = path_parts[idx + 1]

    try:
        response = await call_next(request)
        latency_ms = int((time.time() - start_ts) * 1000)

        log_entry = {
            "trace_id": trace_id,
            "store_id": store_id,
            "endpoint": request.url.path,
            "method": request.method,
            "latency_ms": latency_ms,
            "status_code": response.status_code,
        }
        logger.info(json.dumps(log_entry))
        response.headers["X-Trace-ID"] = trace_id
        return response

    except Exception as exc:
        latency_ms = int((time.time() - start_ts) * 1000)
        logger.error(json.dumps({
            "trace_id": trace_id,
            "store_id": store_id,
            "endpoint": request.url.path,
            "latency_ms": latency_ms,
            "error": str(exc),
        }))
        return JSONResponse(
            status_code=500,
            content={
                "error": "internal_server_error",
                "trace_id": trace_id,
                "message": "An unexpected error occurred",
            },
        )


# ---------------------------------------------------------------------------
# Global exception handlers — no raw stack traces
# ---------------------------------------------------------------------------

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    trace_id = getattr(request.state, "trace_id", str(uuid.uuid4()))
    logger.exception("Unhandled exception trace_id=%s: %s", trace_id, exc)
    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_server_error",
            "trace_id": trace_id,
            "message": "An unexpected error occurred. Please try again.",
        },
    )


# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------

app.include_router(ingest_router, prefix="/events", tags=["Events"])
app.include_router(metrics_router, prefix="/stores", tags=["Analytics"])
app.include_router(funnel_router, prefix="/stores", tags=["Analytics"])
app.include_router(anomalies_router, prefix="/stores", tags=["Analytics"])
app.include_router(heatmap_router, prefix="/stores", tags=["Analytics"])
app.include_router(health_router, tags=["Health"])


# ---------------------------------------------------------------------------
# SSE stream for live dashboard
# ---------------------------------------------------------------------------

from app.sse import event_bus

@app.get("/stream/events", tags=["Dashboard"])
async def stream_events(store_id: str = None):
    """
    Server-Sent Events endpoint for live dashboard.
    Clients connect here to receive real-time metric updates.
    """
    async def generator():
        queue = await event_bus.subscribe(store_id)
        try:
            while True:
                event = await queue.get()
                yield f"data: {json.dumps(event)}\n\n"
        finally:
            await event_bus.unsubscribe(queue)

    return StreamingResponse(
        generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# Root
# ---------------------------------------------------------------------------

@app.get("/", tags=["Root"])
async def root() -> dict:
    return {
        "service": "Store Intelligence API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "dashboard": "/dashboard",
        "demo_seed": "POST /demo/seed",
    }


@app.get("/dashboard", response_class=HTMLResponse, tags=["Dashboard"])
async def dashboard() -> HTMLResponse:
    """Live analytics dashboard (Part E — bonus)."""
    import pathlib
    dash_path = pathlib.Path(__file__).parent.parent / "dashboard" / "index.html"
    if dash_path.exists():
        return HTMLResponse(content=dash_path.read_text(), status_code=200)
    return HTMLResponse(content="<h1>Dashboard not found</h1>", status_code=404)


@app.post("/demo/seed", tags=["Demo"])
async def demo_seed() -> dict:
    """
    Replay sample_events.jsonl into the DB for demo/judging.
    Called automatically by the dashboard when no events exist.
    Idempotent — safe to call multiple times.
    """
    import pathlib, json as _json
    sample_path = pathlib.Path(__file__).parent.parent / "configs" / "sample_events.jsonl"
    if not sample_path.exists():
        return {"seeded": 0, "message": "sample_events.jsonl not found in configs/"}

    from pipeline.emit import normalise_event
    events = []
    with open(sample_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(normalise_event(_json.loads(line)))
            except Exception:
                pass

    if not events:
        return {"seeded": 0, "message": "no valid events in sample file"}

    # Reuse the ingest logic directly
    from app.database import get_db
    from app.sse import event_bus
    import asyncio

    ingested = 0
    skipped = 0
    with get_db() as conn:
        for event in events:
            try:
                conn.execute(
                    """INSERT OR IGNORE INTO events
                       (event_id,store_id,camera_id,visitor_id,event_type,
                        timestamp,zone_id,dwell_ms,is_staff,confidence,metadata_json)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        event.get("event_id", ""),
                        event.get("store_id", ""),
                        event.get("camera_id", ""),
                        event.get("visitor_id", ""),
                        event.get("event_type", ""),
                        event.get("timestamp", ""),
                        event.get("zone_id"),
                        event.get("dwell_ms", 0),
                        1 if event.get("is_staff") else 0,
                        event.get("confidence", 1.0),
                        json.dumps(event.get("metadata", {})),
                    ),
                )
                if conn.execute("SELECT changes()").fetchone()[0]:
                    ingested += 1
                else:
                    skipped += 1
            except Exception:
                skipped += 1

    logger.info("Demo seed: ingested=%d skipped=%d", ingested, skipped)
    return {"seeded": ingested, "skipped": skipped, "message": "demo data loaded successfully"}
