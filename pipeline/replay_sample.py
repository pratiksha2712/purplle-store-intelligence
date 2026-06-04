"""
replay_sample.py — Replay sample_events.jsonl into the API at simulated real time.

Used when you don't have CCTV clips available locally but want to demo the
full pipeline → API → dashboard flow.

Usage:
    python pipeline/replay_sample.py --api-url http://localhost:8000
    python pipeline/replay_sample.py --api-url http://localhost:8000 --speed 5
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import requests

SAMPLE_EVENTS = Path(__file__).parent.parent / "configs" / "sample_events.jsonl"
FALLBACK_EVENTS = Path(__file__).parent.parent / "tests" / "fixtures" / "sample_events.jsonl"


def load_events(path: Path) -> list[dict[str, Any]]:
    events = []
    if not path.exists():
        # Try fallback
        if FALLBACK_EVENTS.exists():
            path = FALLBACK_EVENTS
        else:
            print(f"[ERROR] No events file found at {path}")
            sys.exit(1)
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def normalise_for_ingest(event: dict[str, Any]) -> dict[str, Any]:
    """Ensure every event has a unique event_id for idempotency testing."""
    e = dict(event)
    if "event_id" not in e or not e["event_id"]:
        e["event_id"] = str(uuid.uuid4())
    return e


def replay(api_url: str, speed: float = 1.0) -> None:
    events = load_events(SAMPLE_EVENTS)
    print(f"[replay] Loaded {len(events)} events from sample file")
    print(f"[replay] Sending to {api_url}/events/ingest at {speed}x speed")

    batch: list[dict] = []
    BATCH_SIZE = 10

    for i, event in enumerate(events):
        batch.append(normalise_for_ingest(event))

        if len(batch) >= BATCH_SIZE or i == len(events) - 1:
            try:
                resp = requests.post(
                    f"{api_url}/events/ingest",
                    json={"events": batch},
                    timeout=10,
                )
                status = resp.status_code
                summary = resp.json() if status < 300 else resp.text
                print(f"[replay] Batch {i//BATCH_SIZE + 1}: {len(batch)} events → HTTP {status}")
                if status >= 300:
                    print(f"         Response: {summary}")
            except Exception as exc:
                print(f"[replay] ERROR sending batch: {exc}")

            batch = []

            # Simulated pacing
            if speed > 0 and i < len(events) - 1:
                time.sleep(0.5 / speed)

    print("[replay] Done — check the dashboard at", api_url + "/dashboard")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Replay sample events into the API")
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--speed", type=float, default=1.0, help="Replay speed multiplier")
    args = parser.parse_args()
    replay(args.api_url, args.speed)
