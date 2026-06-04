"""
replay_events.py — Replay any JSONL events file into the API.

Usage:
    # Replay pre-generated events from detection pipeline
    python pipeline/replay_events.py \
        --events outputs/ST1008_all_events_merged.jsonl \
        --api-url http://localhost:8000

    # Replay the bundled sample events (demo mode)
    python pipeline/replay_events.py --demo
"""
from __future__ import annotations
import argparse, json, sys, time, uuid
from pathlib import Path

import requests

SAMPLE_PATH = Path(__file__).parent.parent / "configs" / "sample_events.jsonl"


def replay(events_path: Path, api_url: str, speed: float = 0.0, batch_size: int = 100) -> None:
    if not events_path.exists():
        print(f"[ERROR] File not found: {events_path}")
        sys.exit(1)

    events = []
    with open(events_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                e = json.loads(line)
                if "event_id" not in e or not e["event_id"]:
                    e["event_id"] = str(uuid.uuid4())
                events.append(e)
            except Exception as ex:
                print(f"[WARN] Skipping malformed line: {ex}")

    print(f"[replay] {len(events)} events from {events_path}")
    print(f"[replay] → {api_url}/events/ingest")

    total_ingested = 0
    for i in range(0, len(events), batch_size):
        batch = events[i:i + batch_size]
        try:
            resp = requests.post(
                f"{api_url}/events/ingest",
                json={"events": batch},
                timeout=15,
            )
            result = resp.json() if resp.status_code < 300 else {}
            ingested = result.get("ingested", len(batch))
            skipped  = result.get("skipped", 0)
            total_ingested += ingested
            print(f"  batch {i//batch_size + 1}: ingested={ingested} skipped={skipped} HTTP={resp.status_code}")
        except Exception as e:
            print(f"  [ERROR] batch {i//batch_size + 1}: {e}")

        if speed > 0 and i + batch_size < len(events):
            time.sleep(batch_size / (speed * batch_size))

    print(f"[replay] Done — {total_ingested}/{len(events)} events ingested")
    print(f"[replay] Dashboard: {api_url}/dashboard")
    print(f"[replay] Metrics:   {api_url}/stores/ST1008/metrics")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--events",  default=None, help="Path to .jsonl events file")
    p.add_argument("--demo",    action="store_true", help="Use bundled sample_events.jsonl")
    p.add_argument("--api-url", default="http://localhost:8000")
    p.add_argument("--speed",   type=float, default=0.0,
                   help="Replay speed (events/sec). 0 = as fast as possible")
    args = p.parse_args()

    if args.demo:
        path = SAMPLE_PATH
    elif args.events:
        path = Path(args.events)
    else:
        # Auto-detect: use merged output if it exists, else sample
        merged = Path("outputs") / "ST1008_all_events_merged.jsonl"
        path = merged if merged.exists() else SAMPLE_PATH
        print(f"[replay] Auto-detected: {path}")

    replay(path, args.api_url, args.speed)


if __name__ == "__main__":
    main()
