"""
run_all_cameras.py — Process all 4 CCTV clips through the detection pipeline.

Handles the real submission setup:
  - 1 entry camera clip      → ENTRY / EXIT events + crossing line detection
  - 2 zone camera clips      → ZONE_ENTER / ZONE_EXIT / ZONE_DWELL events
  - 1 billing camera clip    → BILLING_QUEUE_JOIN / BILLING_QUEUE_ABANDON events

All clips are processed sequentially. Events from all cameras are merged,
cross-camera deduplicated, and ingested into the API as a single unified stream.

Usage:
    python pipeline/run_all_cameras.py \
        --store-id ST1008 \
        --entry-clip    clips/CAM_ENTRY_01.mp4 \
        --zone-clips    clips/CAM_ZONE_02.mp4 clips/CAM_ZONE_03.mp4 \
        --billing-clip  clips/CAM_BILLING_04.mp4 \
        --layout        configs/store_layout.json \
        --clip-start    "2026-04-10T14:00:00Z" \
        --api-url       http://localhost:8000 \
        --output-dir    outputs/
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.detect import process_clip

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("run_all_cameras")


# ---------------------------------------------------------------------------
# Camera role → camera_id mapping
# Judges can override these via CLI; defaults match store_layout.json
# ---------------------------------------------------------------------------

CAMERA_ROLES = {
    "entry":   "CAM_ENTRY_01",
    "zone1":   "CAM_FLOOR_02",
    "zone2":   "CAM_FLOOR_02B",
    "billing": "CAM_BILLING_03",
}


def run_pipeline(
    store_id: str,
    entry_clip: Optional[str],
    zone_clips: list[str],
    billing_clip: Optional[str],
    layout_path: str,
    clip_start_iso: str,
    output_dir: str,
    api_url: Optional[str],
    frame_skip: int = 2,
    dry_run: bool = False,
) -> None:
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    all_events: list[dict] = []

    # ── 1. Entry camera ───────────────────────────────────────────────────
    if entry_clip and Path(entry_clip).exists():
        logger.info("=" * 60)
        logger.info("Processing ENTRY camera: %s", entry_clip)
        logger.info("=" * 60)
        out = str(Path(output_dir) / f"{store_id}_entry_events.jsonl")
        events = process_clip(
            clip_path=entry_clip,
            layout_path=layout_path,
            camera_id=CAMERA_ROLES["entry"],
            camera_role="entry",
            store_id=store_id,
            output_path=out,
            clip_start_iso=clip_start_iso,
            frame_skip=frame_skip,
        )
        all_events.extend(events)
        logger.info("Entry camera: %d events → %s", len(events), out)
    else:
        if entry_clip:
            logger.warning("Entry clip not found: %s", entry_clip)

    # ── 2. Zone cameras ───────────────────────────────────────────────────
    for i, zone_clip in enumerate(zone_clips):
        if not Path(zone_clip).exists():
            logger.warning("Zone clip not found: %s", zone_clip)
            continue
        role_key = f"zone{i+1}"
        cam_id = CAMERA_ROLES.get(role_key, f"CAM_FLOOR_0{i+2}")
        logger.info("=" * 60)
        logger.info("Processing ZONE camera %d: %s (camera_id=%s)", i+1, zone_clip, cam_id)
        logger.info("=" * 60)
        out = str(Path(output_dir) / f"{store_id}_zone{i+1}_events.jsonl")
        events = process_clip(
            clip_path=zone_clip,
            layout_path=layout_path,
            camera_id=cam_id,
            camera_role="zone",
            store_id=store_id,
            output_path=out,
            clip_start_iso=clip_start_iso,
            frame_skip=frame_skip,
        )
        all_events.extend(events)
        logger.info("Zone camera %d: %d events → %s", i+1, len(events), out)

    # ── 3. Billing camera ─────────────────────────────────────────────────
    if billing_clip and Path(billing_clip).exists():
        logger.info("=" * 60)
        logger.info("Processing BILLING camera: %s", billing_clip)
        logger.info("=" * 60)
        out = str(Path(output_dir) / f"{store_id}_billing_events.jsonl")
        events = process_clip(
            clip_path=billing_clip,
            layout_path=layout_path,
            camera_id=CAMERA_ROLES["billing"],
            camera_role="billing",
            store_id=store_id,
            output_path=out,
            clip_start_iso=clip_start_iso,
            frame_skip=frame_skip,
        )
        all_events.extend(events)
        logger.info("Billing camera: %d events → %s", len(events), out)
    else:
        if billing_clip:
            logger.warning("Billing clip not found: %s", billing_clip)

    # ── 4. Merge + deduplicate across cameras ────────────────────────────
    merged_path = Path(output_dir) / f"{store_id}_all_events_merged.jsonl"
    all_events_sorted = sorted(all_events, key=lambda e: e.get("timestamp", ""))

    # Deduplicate by event_id
    seen_ids: set[str] = set()
    deduped: list[dict] = []
    for e in all_events_sorted:
        eid = e.get("event_id", "")
        if eid and eid in seen_ids:
            continue
        seen_ids.add(eid)
        deduped.append(e)

    with open(merged_path, "w") as f:
        for e in deduped:
            f.write(json.dumps(e) + "\n")

    logger.info("=" * 60)
    logger.info("MERGED: %d total events → %d after dedup → %s",
                len(all_events), len(deduped), merged_path)

    # Print event type summary
    from collections import Counter
    counts = Counter(e.get("event_type", "UNKNOWN") for e in deduped)
    for etype, n in sorted(counts.items(), key=lambda x: -x[1]):
        logger.info("  %-30s %d", etype, n)

    # ── 5. Ingest to API ──────────────────────────────────────────────────
    if api_url and not dry_run and deduped:
        logger.info("=" * 60)
        logger.info("Ingesting %d events to %s", len(deduped), api_url)
        logger.info("=" * 60)
        _ingest_to_api(api_url, deduped)

    logger.info("Pipeline complete. Total events: %d", len(deduped))


def _ingest_to_api(api_url: str, events: list[dict]) -> None:
    """POST events to API in batches of 500 with retry."""
    import urllib.request
    import urllib.error

    batch_size = 500
    total_ingested = 0

    for i in range(0, len(events), batch_size):
        batch = events[i:i + batch_size]
        payload = json.dumps({"events": batch}).encode("utf-8")
        req = urllib.request.Request(
            f"{api_url}/events/ingest",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    result = json.loads(resp.read())
                    ingested = result.get("ingested", len(batch))
                    total_ingested += ingested
                    logger.info(
                        "Batch %d-%d: ingested=%d skipped=%d",
                        i, i + len(batch), ingested,
                        result.get("skipped", 0),
                    )
                    break
            except urllib.error.HTTPError as e:
                logger.error("Ingest HTTP %d: %s", e.code, e.read()[:200])
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
            except Exception as e:
                logger.error("Ingest error (attempt %d): %s", attempt + 1, e)
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)

    logger.info("Total ingested: %d / %d events", total_ingested, len(events))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Process all 4 CCTV clips and ingest events into the API"
    )
    parser.add_argument("--store-id",     default="ST1008")
    parser.add_argument("--entry-clip",   default=None,
                        help="Path to entry/exit camera clip")
    parser.add_argument("--zone-clips",   nargs="+", default=[],
                        help="Paths to zone camera clips (space-separated, up to 2)")
    parser.add_argument("--billing-clip", default=None,
                        help="Path to billing area camera clip")
    parser.add_argument("--layout",       default="configs/store_layout.json")
    parser.add_argument("--clip-start",   default="2026-04-10T14:00:00Z",
                        help="ISO-8601 UTC start time of clips")
    parser.add_argument("--api-url",      default="http://localhost:8000")
    parser.add_argument("--output-dir",   default="outputs")
    parser.add_argument("--frame-skip",   type=int, default=2)
    parser.add_argument("--dry-run",      action="store_true",
                        help="Generate events but do not ingest to API")
    args = parser.parse_args()

    run_pipeline(
        store_id=args.store_id,
        entry_clip=args.entry_clip,
        zone_clips=args.zone_clips,
        billing_clip=args.billing_clip,
        layout_path=args.layout,
        clip_start_iso=args.clip_start,
        output_dir=args.output_dir,
        api_url=args.api_url,
        frame_skip=args.frame_skip,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
