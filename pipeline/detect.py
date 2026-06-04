"""
detect.py — CCTV clip → structured events, with per-camera-role logic.

Camera roles:
  entry   — crossing-line ENTRY/EXIT detection (CAM_ENTRY_01)
  zone    — ZONE_ENTER/ZONE_EXIT/ZONE_DWELL (CAM_FLOOR_02, CAM_FLOOR_02B)
  billing — BILLING_QUEUE_JOIN/BILLING_QUEUE_ABANDON (CAM_BILLING_03)

Usage (single clip):
    python pipeline/detect.py \
        --clip clips/entry.mp4 \
        --camera-id CAM_ENTRY_01 \
        --camera-role entry \
        --store-id ST1008 \
        --layout configs/store_layout.json \
        --output outputs/entry_events.jsonl \
        --clip-start "2026-04-10T14:00:00Z" \
        --api-url http://localhost:8000

For all 4 cameras at once, use:
    python pipeline/run_all_cameras.py --help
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

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.emit import EventEmitter, normalise_event
from pipeline.staff_filter import StaffFilter
from pipeline.tracker import BBox, ByteTracker
from pipeline.zone_mapper import CrossingLine, ZoneMapper

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("detect")


# ---------------------------------------------------------------------------
# PersonDetector — YOLOv8 with motion-stub fallback
# ---------------------------------------------------------------------------

class PersonDetector:
    """
    Wraps YOLOv8n for person detection.
    Falls back to MOG2 motion-based stub when ultralytics is not installed.

    Key design decisions:
    - min_confidence=0.30 — never suppress; emit everything and let tracker handle noise
    - classes=[0] — person class only; no vehicles, no furniture
    - device=cpu — required for single-machine Docker deployment
    """

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        min_confidence: float = 0.30,
        device: str = "cpu",
    ) -> None:
        self.min_confidence = min_confidence
        self._model = None
        self._stub_mode = False

        try:
            from ultralytics import YOLO
            self._model = YOLO(model_name)
            self._model.to(device)
            logger.info("YOLOv8 loaded: %s on %s", model_name, device)
        except ImportError:
            logger.warning(
                "ultralytics not installed — using motion-based stub. "
                "Install with: pip install ultralytics==8.2.18"
            )
            self._stub_mode = True
            self._bg = cv2.createBackgroundSubtractorMOG2(
                history=100, varThreshold=40, detectShadows=False
            )

    def detect(self, frame: np.ndarray) -> list[BBox]:
        if self._stub_mode:
            return self._stub_detect(frame)
        return self._yolo_detect(frame)

    def _yolo_detect(self, frame: np.ndarray) -> list[BBox]:
        results = self._model(frame, classes=[0], conf=self.min_confidence, verbose=False)
        boxes = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                boxes.append(BBox(x1, y1, x2, y2, conf))
        return boxes

    def _stub_detect(self, frame: np.ndarray) -> list[BBox]:
        fg = self._bg.apply(frame)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k)
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 2000:
                continue
            x, y, cw, ch = cv2.boundingRect(cnt)
            if cw == 0:
                continue
            aspect = ch / cw
            if 1.2 <= aspect <= 4.0:
                conf = min(0.75, area / 15000)
                boxes.append(BBox(float(x), float(y), float(x + cw), float(y + ch), conf))
        return boxes


# ---------------------------------------------------------------------------
# Group detection
# ---------------------------------------------------------------------------

def detect_groups(bboxes: list[BBox], proximity_px: float = 80.0) -> dict[int, str]:
    """
    Link bboxes that are spatially adjacent (centres within proximity_px).
    Returns {bbox_idx: group_id}. Singletons not included.
    """
    group_map: dict[int, int] = {}
    counter = 0

    for i in range(len(bboxes)):
        for j in range(i + 1, len(bboxes)):
            cx_i = (bboxes[i].x1 + bboxes[i].x2) / 2
            cx_j = (bboxes[j].x1 + bboxes[j].x2) / 2
            cy_i = (bboxes[i].y1 + bboxes[i].y2) / 2
            cy_j = (bboxes[j].y1 + bboxes[j].y2) / 2
            dist = ((cx_i - cx_j) ** 2 + (cy_i - cy_j) ** 2) ** 0.5
            if dist < proximity_px:
                gi = group_map.get(i, -1)
                gj = group_map.get(j, -1)
                if gi == -1 and gj == -1:
                    group_map[i] = counter
                    group_map[j] = counter
                    counter += 1
                elif gi != -1:
                    group_map[j] = gi
                elif gj != -1:
                    group_map[i] = gj

    group_strs: dict[int, str] = {}
    result: dict[int, str] = {}
    for idx, gidx in group_map.items():
        if gidx not in group_strs:
            group_strs[gidx] = f"G_{gidx:04d}"
        result[idx] = group_strs[gidx]
    return result


# ---------------------------------------------------------------------------
# Cross-camera deduplication (entry cam overlap with zone cam near threshold)
# ---------------------------------------------------------------------------

class CrossCameraDeduplicator:
    def __init__(self, window_s: float = 10.0, thresh: float = 0.85) -> None:
        self._active: dict[str, tuple[float, np.ndarray]] = {}
        self.window_s = window_s
        self.thresh = thresh

    def check_duplicate(self, appearance: np.ndarray, ts: float) -> Optional[str]:
        from pipeline.tracker import _appearance_similarity
        self._active = {
            vid: (t, e) for vid, (t, e) in self._active.items()
            if ts - t < self.window_s
        }
        best_vid, best_sim = None, self.thresh
        for vid, (_, emb) in self._active.items():
            sim = _appearance_similarity(appearance, emb)
            if sim > best_sim:
                best_sim = sim
                best_vid = vid
        return best_vid

    def register(self, visitor_id: str, ts: float, appearance: np.ndarray) -> None:
        self._active[visitor_id] = (ts, appearance)


# ---------------------------------------------------------------------------
# Billing queue state tracker
# ---------------------------------------------------------------------------

class BillingQueueTracker:
    """
    Tracks which visitors are currently in the billing zone queue.
    Emits BILLING_QUEUE_JOIN on entry, BILLING_QUEUE_ABANDON if exit without purchase.
    """

    def __init__(self) -> None:
        self._in_queue: dict[str, float] = {}  # visitor_id → join_timestamp

    def on_enter_billing(self, visitor_id: str, ts: float) -> int:
        """Register a visitor joining the queue. Returns current queue depth."""
        self._in_queue[visitor_id] = ts
        return len(self._in_queue)

    def on_exit_billing(self, visitor_id: str, ts: float, was_purchased: bool = False) -> Optional[tuple[str, int, float]]:
        """
        Register a visitor leaving the billing zone.
        Returns (event_type, queue_depth, wait_ms) or None if visitor wasn't tracked.
        """
        if visitor_id not in self._in_queue:
            return None
        join_ts = self._in_queue.pop(visitor_id)
        wait_ms = int((ts - join_ts) * 1000)
        depth = len(self._in_queue)
        etype = "BILLING_QUEUE_ABANDON" if not was_purchased else "EXIT"
        return etype, depth, wait_ms

    @property
    def depth(self) -> int:
        return len(self._in_queue)


# ---------------------------------------------------------------------------
# Main processing function
# ---------------------------------------------------------------------------

def process_clip(
    clip_path: str,
    layout_path: str,
    camera_id: str,
    store_id: str,
    output_path: str,
    camera_role: str = "zone",        # "entry" | "zone" | "billing"
    clip_start_iso: str = "2026-04-10T14:00:00Z",
    frame_skip: int = 2,
    ingest_url: Optional[str] = None,
    visualise: bool = False,
    cross_cam_dedup: Optional[CrossCameraDeduplicator] = None,
) -> list[dict]:
    """
    Process one CCTV clip and produce structured events.

    camera_role controls which event types are emitted:
      "entry"   → ENTRY, EXIT, REENTRY (crossing-line based)
      "zone"    → ZONE_ENTER, ZONE_EXIT, ZONE_DWELL
      "billing" → BILLING_QUEUE_JOIN, BILLING_QUEUE_ABANDON + zone events for billing zones
    """
    clip_start = datetime.fromisoformat(clip_start_iso.replace("Z", "+00:00"))

    cap = cv2.VideoCapture(clip_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {clip_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    logger.info(
        "Clip: %s | role=%s | %.1ffps | %d frames | %dx%d",
        clip_path, camera_role, fps, total_frames, frame_w, frame_h,
    )

    # Components
    detector   = PersonDetector(min_confidence=0.30)
    tracker    = ByteTracker(
        high_thresh=0.60, low_thresh=0.30, iou_thresh=0.30,
        min_hits=3 if camera_role != "entry" else 2,
        max_lost_frames=int(fps * 2),
        re_entry_window_s=1800.0,
    )
    staff_clf  = StaffFilter(store_id=store_id)
    zone_mapper = ZoneMapper.from_json(layout_path, camera_id=camera_id)
    bq_tracker  = BillingQueueTracker()
    dedup       = cross_cam_dedup or CrossCameraDeduplicator()

    emitter = EventEmitter(
        store_id=store_id,
        camera_id=camera_id,
        clip_start_time=clip_start,
        fps=fps,
        output_path=output_path,
    )

    # Entry/exit line — loaded from store_layout.json if present
    entry_line = _load_entry_line(layout_path, camera_id)

    # State
    prev_pos: dict[int, tuple[float, float]] = {}   # track_id → (norm_x, norm_y)
    active_zones: dict[str, Optional[str]] = {}      # visitor_id → current zone_id
    entered: set[str] = set()                        # visitor_ids with ENTRY emitted
    exited:  set[str] = set()                        # visitor_ids with EXIT emitted
    in_billing: set[str] = set()                     # visitor_ids currently in billing

    frame_num = 0
    processed = 0
    t0 = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_num % frame_skip != 0:
            frame_num += 1
            continue

        frame_ts = clip_start.timestamp() + frame_num / fps
        detections = detector.detect(frame)
        confirmed = tracker.update(detections, frame, frame_ts)

        # Group detection (used for group_id metadata on ENTRY events)
        all_bboxes = [t.bbox for t in confirmed]
        groups = detect_groups(all_bboxes, proximity_px=max(80, frame_w * 0.06))
        bbox_to_group = {i: gid for i, gid in groups.items()}

        for i, track in enumerate(confirmed):
            vid  = track.visitor_id
            norm_x = track.bbox.foot_x / frame_w
            norm_y = track.bbox.foot_y / frame_h

            # Staff classification — run every 8 frames for performance
            if frame_num % 8 == 0:
                result = staff_clf.classify_frame(
                    frame, track.track_id,
                    track.bbox.x1, track.bbox.y1,
                    track.bbox.x2, track.bbox.y2,
                )
                if result is not None:
                    track.is_staff = result.is_staff

            group_id = bbox_to_group.get(i)
            group_size = sum(1 for g in bbox_to_group.values() if g == group_id) if group_id else None

            # ── ENTRY CAMERA: crossing-line ENTRY / EXIT ──────────────────
            if camera_role == "entry":
                prev = prev_pos.get(track.track_id)
                if prev is not None:
                    direction = entry_line.detect_crossing(prev[0], prev[1], norm_x, norm_y)
                    if direction == "entry" and vid not in entered:
                        # Cross-camera dedup: check if already seen on another camera
                        dup_id = dedup.check_duplicate(track.appearance_hist or np.zeros(180), frame_ts)
                        if dup_id is None:
                            is_reentry = vid in exited
                            emitter.emit_entry_frame(
                                frame_num, vid, track.confidence,
                                is_staff=track.is_staff,
                                group_id=group_id,
                                group_size=group_size,
                                is_reentry=is_reentry,
                            )
                            entered.add(vid)
                            dedup.register(vid, frame_ts, track.appearance_hist or np.zeros(180))

                    elif direction == "exit" and vid in entered and vid not in exited:
                        emitter.emit_exit_frame(frame_num, vid, track.confidence,
                                                is_staff=track.is_staff)
                        exited.add(vid)

                elif vid not in entered:
                    # Track appeared inside frame — if near entry threshold, fire ENTRY
                    if norm_y < 0.35:
                        emitter.emit_entry_frame(
                            frame_num, vid, track.confidence,
                            is_staff=track.is_staff,
                            group_id=group_id,
                            group_size=group_size,
                        )
                        entered.add(vid)
                        dedup.register(vid, frame_ts, track.appearance_hist or np.zeros(180))

            # ── ZONE / BILLING CAMERAS: zone transition events ─────────────
            if camera_role in ("zone", "billing"):
                assignment = zone_mapper.assign(
                    track.bbox.foot_x, track.bbox.foot_y, frame_w, frame_h
                )
                current_zone = assignment.zone_id if assignment else None
                prev_zone    = active_zones.get(vid)

                if current_zone != prev_zone:
                    # Zone exit
                    if prev_zone is not None:
                        pz = zone_mapper.get_zone_by_id(prev_zone)
                        if pz:
                            emitter.emit_zone_exit_frame(
                                frame_num, vid,
                                pz.zone_id, pz.zone_name, pz.zone_type,
                                pz.sku_zone, track.confidence,
                                track.bbox.foot_x, track.bbox.foot_y,
                                is_staff=track.is_staff,
                            )
                        # Billing abandon check
                        if prev_zone and "BILLING" in prev_zone.upper():
                            if vid in in_billing:
                                result = bq_tracker.on_exit_billing(vid, frame_ts, was_purchased=False)
                                if result:
                                    etype, depth, wait_ms = result
                                    if etype == "BILLING_QUEUE_ABANDON":
                                        emitter.emit_queue_abandon(
                                            frame_num, vid, prev_zone,
                                            track.confidence, wait_ms,
                                        )
                                in_billing.discard(vid)

                    # Zone enter
                    if current_zone is not None and assignment:
                        emitter.emit_zone_enter_frame(
                            frame_num, vid,
                            assignment.zone_id, assignment.zone_name,
                            assignment.zone_type, assignment.sku_zone,
                            assignment.is_revenue_zone, track.confidence,
                            assignment.hotspot_x, assignment.hotspot_y,
                            is_staff=track.is_staff,
                        )
                        # Billing queue join
                        if assignment.zone_type in ("BILLING", "BILLING_QUEUE"):
                            depth = bq_tracker.on_enter_billing(vid, frame_ts)
                            in_billing.add(vid)

                    active_zones[vid] = current_zone

                elif current_zone is not None and assignment:
                    # Same zone — periodic dwell check
                    emitter.check_and_emit_dwell(
                        frame_num, vid,
                        assignment.zone_id, assignment.zone_name,
                        assignment.zone_type, assignment.sku_zone,
                        track.confidence,
                        assignment.hotspot_x, assignment.hotspot_y,
                        is_staff=track.is_staff,
                    )

            prev_pos[track.track_id] = (norm_x, norm_y)

        # Clean up zones for tracks that disappeared
        active_vids = {t.visitor_id for t in confirmed}
        for vid in list(active_zones.keys()):
            if vid not in active_vids:
                prev_zone = active_zones.pop(vid, None)
                if prev_zone:
                    pz = zone_mapper.get_zone_by_id(prev_zone)
                    if pz:
                        emitter.emit_zone_exit_frame(
                            frame_num, vid,
                            pz.zone_id, pz.zone_name, pz.zone_type,
                            pz.sku_zone, 0.5, 0.0, 0.0,
                        )
                if vid in in_billing:
                    result = bq_tracker.on_exit_billing(vid, frame_ts, was_purchased=False)
                    if result:
                        etype, depth, wait_ms = result
                        if etype == "BILLING_QUEUE_ABANDON" and prev_zone:
                            emitter.emit_queue_abandon(
                                frame_num, vid, prev_zone, 0.5, wait_ms
                            )
                    in_billing.discard(vid)

        if visualise:
            _draw_debug(frame, confirmed, zone_mapper, entry_line, camera_role, frame_w, frame_h)
            cv2.imshow(f"[{camera_role}] {os.path.basename(clip_path)}", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_num += 1
        processed += 1
        if processed % 300 == 0:
            elapsed = time.time() - t0
            logger.info(
                "  %s: %d/%d frames (%.0f%%) | %.1f fps | %d events",
                camera_role, frame_num, total_frames,
                100 * frame_num / max(total_frames, 1),
                processed / max(elapsed, 0.01),
                len(emitter.events),
            )

    cap.release()
    if visualise:
        cv2.destroyAllWindows()
    emitter.close()

    logger.info("%s done: %d events from %d frames", camera_role, len(emitter.events), processed)

    if ingest_url and emitter.events:
        _ingest_events(ingest_url, emitter.events)

    return emitter.events


def _load_entry_line(layout_path: str, camera_id: str) -> CrossingLine:
    """Load the entry crossing line for a camera from store_layout.json."""
    try:
        import json as _json
        with open(layout_path) as f:
            layout = _json.load(f)
        for cam in layout.get("cameras", []):
            if cam.get("camera_id") == camera_id:
                el = cam.get("entry_line")
                if el:
                    return CrossingLine(el["x1"], el["y1"], el["x2"], el["y2"])
    except Exception as e:
        logger.warning("Could not load entry line from layout: %s", e)
    # Fallback: horizontal midline
    return CrossingLine(0.05, 0.50, 0.95, 0.50)


def _draw_debug(frame, tracks, zone_mapper, entry_line, role, fw, fh):
    for track in tracks:
        x1, y1, x2, y2 = int(track.bbox.x1), int(track.bbox.y1), int(track.bbox.x2), int(track.bbox.y2)
        col = (0, 0, 200) if track.is_staff else (0, 200, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
        label = f"{track.visitor_id[-6:]} {track.confidence:.2f}"
        if track.is_staff:
            label += " [S]"
        cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    for zone in zone_mapper._camera_zones:
        pts = [(int(x * fw), int(y * fh)) for x, y in zone.polygon_norm]
        cv2.polylines(frame, [np.array(pts)], True, (255, 140, 0), 1)
        if pts:
            cv2.putText(frame, zone.zone_name[:10], pts[0], cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 140, 0), 1)
    if role == "entry":
        x1e = int(entry_line.nx1 * fw); y1e = int(entry_line.ny1 * fh)
        x2e = int(entry_line.nx2 * fw); y2e = int(entry_line.ny2 * fh)
        cv2.line(frame, (x1e, y1e), (x2e, y2e), (0, 255, 255), 2)


def _ingest_events(api_url: str, events: list[dict]) -> None:
    import urllib.request, urllib.error
    for i in range(0, len(events), 500):
        batch = events[i:i + 500]
        payload = json.dumps({"events": batch}).encode()
        req = urllib.request.Request(
            f"{api_url}/events/ingest", data=payload,
            headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                logger.info("Ingested %d events: %s", len(batch), json.loads(r.read()))
        except Exception as e:
            logger.error("Ingest error: %s", e)


def main() -> None:
    p = argparse.ArgumentParser(description="Process single CCTV clip → events")
    p.add_argument("--clip",        required=True)
    p.add_argument("--camera-id",   default="CAM_FLOOR_02")
    p.add_argument("--camera-role", default="zone",
                   choices=["entry", "zone", "billing"])
    p.add_argument("--store-id",    default="ST1008")
    p.add_argument("--layout",      default="configs/store_layout.json")
    p.add_argument("--output",      default="outputs/events.jsonl")
    p.add_argument("--clip-start",  default="2026-04-10T14:00:00Z")
    p.add_argument("--frame-skip",  type=int, default=2)
    p.add_argument("--api-url",     default=None)
    p.add_argument("--visualise",   action="store_true")
    args = p.parse_args()

    process_clip(
        clip_path=args.clip,
        layout_path=args.layout,
        camera_id=args.camera_id,
        camera_role=args.camera_role,
        store_id=args.store_id,
        output_path=args.output,
        clip_start_iso=args.clip_start,
        frame_skip=args.frame_skip,
        ingest_url=args.api_url,
        visualise=args.visualise,
    )


if __name__ == "__main__":
    main()
