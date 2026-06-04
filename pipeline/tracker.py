"""
tracker.py — Multi-object tracker with Re-ID for store visitor sessions.

Implements a simplified ByteTrack-style tracker using IoU matching + Kalman filter
prediction. Re-ID uses appearance embeddings (colour histogram proxy when OSNet
is unavailable) to handle re-entry detection.

Design rationale (see CHOICES.md §2):
- ByteTrack chosen over DeepSORT: fewer false ID switches on partial occlusion
  because it uses all detection boxes (high + low confidence) in a two-round
  association rather than discarding low-confidence detections entirely.
- Re-ID window: 30 minutes before treating a re-appearing track as new session.
  Shorter windows inflate re-entry counts; longer windows risk false matches.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class BBox:
    """Bounding box in pixel coordinates."""
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float = 1.0

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2

    @property
    def foot_x(self) -> float:
        """Bottom-centre x — more accurate for zone mapping than centroid."""
        return self.cx

    @property
    def foot_y(self) -> float:
        """Bottom-centre y — more accurate for zone mapping than centroid."""
        return self.y2

    @property
    def area(self) -> float:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)

    def iou(self, other: BBox) -> float:
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def to_xywh(self) -> tuple[float, float, float, float]:
        return self.x1, self.y1, self.x2 - self.x1, self.y2 - self.y1


@dataclass
class Track:
    """
    A tracked person across frames with Re-ID state.

    visitor_id: stable across re-entries (Re-ID matched)
    track_id:   per-session integer ID (resets on new session)
    """
    track_id: int
    visitor_id: str
    bbox: BBox
    age: int = 0                    # frames since last matched detection
    hits: int = 1                   # total matched frames
    state: str = "tentative"        # tentative | confirmed | lost
    appearance_hist: Optional[np.ndarray] = None
    last_seen_ts: float = field(default_factory=time.time)
    session_start_ts: float = field(default_factory=time.time)
    is_staff: bool = False
    confidence: float = 1.0

    # Kalman state: [cx, cy, w, h, vx, vy]
    kf_state: Optional[np.ndarray] = None
    kf_P: Optional[np.ndarray] = None


# ---------------------------------------------------------------------------
# Kalman filter (simplified, no external dependency)
# ---------------------------------------------------------------------------

def _init_kalman(bbox: BBox) -> tuple[np.ndarray, np.ndarray]:
    """Initialise Kalman state for a new track."""
    cx, cy = bbox.cx, bbox.cy
    w = bbox.x2 - bbox.x1
    h = bbox.y2 - bbox.y1
    state = np.array([cx, cy, w, h, 0.0, 0.0], dtype=np.float32)
    P = np.eye(6, dtype=np.float32) * 10.0
    return state, P


def _predict_kalman(state: np.ndarray, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Constant velocity prediction step."""
    F = np.eye(6, dtype=np.float32)
    F[0, 4] = 1.0  # cx += vx
    F[1, 5] = 1.0  # cy += vy
    Q = np.eye(6, dtype=np.float32) * 0.1
    state_pred = F @ state
    P_pred = F @ P @ F.T + Q
    return state_pred, P_pred


def _update_kalman(
    state: np.ndarray,
    P: np.ndarray,
    bbox: BBox,
) -> tuple[np.ndarray, np.ndarray]:
    """Update Kalman state with observed bbox."""
    H = np.zeros((4, 6), dtype=np.float32)
    H[0, 0] = H[1, 1] = H[2, 2] = H[3, 3] = 1.0
    R = np.eye(4, dtype=np.float32) * 1.0
    z = np.array(
        [bbox.cx, bbox.cy, bbox.x2 - bbox.x1, bbox.y2 - bbox.y1],
        dtype=np.float32,
    )
    y = z - H @ state
    S = H @ P @ H.T + R
    K = P @ H.T @ np.linalg.inv(S)
    state_upd = state + K @ y
    P_upd = (np.eye(6, dtype=np.float32) - K @ H) @ P
    return state_upd, P_upd


def _state_to_bbox(state: np.ndarray, confidence: float = 1.0) -> BBox:
    cx, cy, w, h = state[0], state[1], state[2], state[3]
    return BBox(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, confidence)


# ---------------------------------------------------------------------------
# Appearance embedding (colour histogram proxy)
# ---------------------------------------------------------------------------

def _compute_appearance(frame: np.ndarray, bbox: BBox) -> np.ndarray:
    """
    Extract upper-body HSV colour histogram as appearance descriptor.

    Using HSV histogram instead of a deep Re-ID model (OSNet) because:
    - No GPU required; works on CPU in real time
    - Sufficient for distinguishing uniform-wearing staff from customers
    - Staff typically wear a consistent brand colour (see staff_filter.py)

    If OSNet (torchreid) is available, replace this with a 512-d embedding.
    """
    h, w = frame.shape[:2]
    x1 = int(max(0, bbox.x1))
    y1 = int(max(0, bbox.y1))
    x2 = int(min(w, bbox.x2))
    y2 = int(min(h, bbox.y2))
    if x2 <= x1 or y2 <= y1:
        return np.zeros(48, dtype=np.float32)

    crop = frame[y1:y2, x1:x2]
    # Use upper 60% of bounding box (above waist) for appearance
    upper_h = int(crop.shape[0] * 0.6)
    upper = crop[:upper_h]
    if upper.size == 0:
        return np.zeros(48, dtype=np.float32)

    hsv = cv2.cvtColor(upper, cv2.COLOR_BGR2HSV)
    h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], None, [16], [0, 256]).flatten()
    v_hist = cv2.calcHist([hsv], [2], None, [16], [0, 256]).flatten()
    feat = np.concatenate([h_hist, s_hist, v_hist]).astype(np.float32)
    norm = np.linalg.norm(feat)
    return feat / norm if norm > 0 else feat


def _appearance_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two appearance histograms."""
    if a is None or b is None:
        return 0.0
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a < 1e-9 or norm_b < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


# ---------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------

class ByteTracker:
    """
    ByteTrack-inspired multi-object tracker.

    Two-pass association:
    1. High-confidence detections (>= high_thresh) matched with active tracks via IoU
    2. Low-confidence detections matched with unmatched active tracks (catch slow movers)
    3. Unmatched tracks go to lost state; re-matched if seen within max_lost_frames
    4. Re-entry: lost tracks matched via appearance similarity within re_entry_window_s
    """

    def __init__(
        self,
        high_thresh: float = 0.6,
        low_thresh: float = 0.3,
        iou_thresh: float = 0.3,
        min_hits: int = 3,
        max_lost_frames: int = 30,
        re_entry_window_s: float = 1800.0,  # 30 minutes
        appearance_thresh: float = 0.75,
    ) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.iou_thresh = iou_thresh
        self.min_hits = min_hits
        self.max_lost_frames = max_lost_frames
        self.re_entry_window_s = re_entry_window_s
        self.appearance_thresh = appearance_thresh

        self._active: list[Track] = []
        self._lost: list[Track] = []
        self._finished: list[Track] = []
        self._next_track_id = 1

        # visitor_id → list of all tracks (for re-entry detection)
        self._visitor_history: dict[str, list[Track]] = defaultdict(list)

    def _new_visitor_id(self) -> str:
        return f"VIS_{uuid.uuid4().hex[:8]}"

    def _next_tid(self) -> int:
        tid = self._next_track_id
        self._next_track_id += 1
        return tid

    def update(
        self,
        detections: list[BBox],
        frame: np.ndarray,
        frame_ts: float,
    ) -> list[Track]:
        """
        Process one frame of detections.

        Args:
            detections: List of BBox from detector, any confidence level.
            frame:      BGR frame for appearance extraction.
            frame_ts:   Unix timestamp of this frame.

        Returns:
            List of confirmed active tracks.
        """
        # Separate high and low confidence detections
        high_dets = [d for d in detections if d.confidence >= self.high_thresh]
        low_dets = [
            d for d in detections
            if self.low_thresh <= d.confidence < self.high_thresh
        ]

        # Predict all active tracks
        for t in self._active:
            if t.kf_state is not None:
                t.kf_state, t.kf_P = _predict_kalman(t.kf_state, t.kf_P)
                t.bbox = _state_to_bbox(t.kf_state, t.bbox.confidence)

        # --- Round 1: match high-confidence dets to active tracks ---
        matched, unmatched_tracks, unmatched_high = self._iou_match(
            self._active, high_dets
        )

        for track_idx, det_idx in matched:
            t = self._active[track_idx]
            d = high_dets[det_idx]
            t.kf_state, t.kf_P = _update_kalman(t.kf_state, t.kf_P, d)
            t.bbox = _state_to_bbox(t.kf_state, d.confidence)
            t.confidence = d.confidence
            t.hits += 1
            t.age = 0
            t.last_seen_ts = frame_ts
            t.appearance_hist = _compute_appearance(frame, d)
            if t.hits >= self.min_hits:
                t.state = "confirmed"

        # --- Round 2: match low-confidence dets to unmatched active tracks ---
        remaining_tracks = [self._active[i] for i in unmatched_tracks]
        matched2, still_unmatched_tracks, _ = self._iou_match(
            remaining_tracks, low_dets
        )
        for track_idx, det_idx in matched2:
            t = remaining_tracks[track_idx]
            d = low_dets[det_idx]
            t.kf_state, t.kf_P = _update_kalman(t.kf_state, t.kf_P, d)
            t.bbox = _state_to_bbox(t.kf_state, d.confidence)
            t.confidence = d.confidence
            t.age = 0
            t.last_seen_ts = frame_ts

        # Mark fully unmatched active tracks as aging
        for track_idx in still_unmatched_tracks:
            t = remaining_tracks[track_idx]
            t.age += 1

        # Move aged-out tracks to lost
        still_active = []
        for t in self._active:
            if t.age > self.max_lost_frames:
                t.state = "lost"
                self._lost.append(t)
                logger.debug("Track %s → lost (visitor %s)", t.track_id, t.visitor_id)
            else:
                still_active.append(t)
        self._active = still_active

        # --- Spawn new tracks for unmatched high-confidence detections ---
        for det_idx in unmatched_high:
            d = high_dets[det_idx]
            appearance = _compute_appearance(frame, d)

            # Check if this matches a recently-lost track (re-entry)
            reentry_track = self._find_reentry(appearance, frame_ts)
            if reentry_track is not None:
                # Re-entry: restore original visitor_id, new track_id
                new_track = Track(
                    track_id=self._next_tid(),
                    visitor_id=reentry_track.visitor_id,
                    bbox=d,
                    confidence=d.confidence,
                    appearance_hist=appearance,
                    last_seen_ts=frame_ts,
                    session_start_ts=frame_ts,
                    state="tentative",
                )
                new_track.kf_state, new_track.kf_P = _init_kalman(d)
                self._active.append(new_track)
                self._visitor_history[new_track.visitor_id].append(new_track)
                logger.info(
                    "Re-entry detected: visitor %s → track %s",
                    new_track.visitor_id,
                    new_track.track_id,
                )
            else:
                # New visitor
                visitor_id = self._new_visitor_id()
                new_track = Track(
                    track_id=self._next_tid(),
                    visitor_id=visitor_id,
                    bbox=d,
                    confidence=d.confidence,
                    appearance_hist=appearance,
                    last_seen_ts=frame_ts,
                    session_start_ts=frame_ts,
                    state="tentative",
                )
                new_track.kf_state, new_track.kf_P = _init_kalman(d)
                self._active.append(new_track)
                self._visitor_history[visitor_id].append(new_track)

        return [t for t in self._active if t.state == "confirmed"]

    def _iou_match(
        self,
        tracks: list[Track],
        detections: list[BBox],
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """
        Greedy IoU matching between tracks and detections.
        Returns (matched_pairs, unmatched_track_indices, unmatched_det_indices).
        """
        if not tracks or not detections:
            return [], list(range(len(tracks))), list(range(len(detections)))

        iou_matrix = np.zeros((len(tracks), len(detections)), dtype=np.float32)
        for i, t in enumerate(tracks):
            for j, d in enumerate(detections):
                iou_matrix[i, j] = t.bbox.iou(d)

        matched, unmatched_t, unmatched_d = [], [], []
        used_t, used_d = set(), set()

        # Greedy: pick highest IoU pairs above threshold
        pairs = sorted(
            [(iou_matrix[i, j], i, j) for i in range(len(tracks)) for j in range(len(detections))],
            reverse=True,
        )
        for score, i, j in pairs:
            if score < self.iou_thresh:
                break
            if i not in used_t and j not in used_d:
                matched.append((i, j))
                used_t.add(i)
                used_d.add(j)

        unmatched_t = [i for i in range(len(tracks)) if i not in used_t]
        unmatched_d = [j for j in range(len(detections)) if j not in used_d]
        return matched, unmatched_t, unmatched_d

    def _find_reentry(
        self,
        appearance: np.ndarray,
        current_ts: float,
    ) -> Optional[Track]:
        """
        Find a recently-lost track that matches this appearance.
        Returns the best matching track, or None.
        """
        best_score = self.appearance_thresh
        best_track: Optional[Track] = None

        still_lost = []
        for t in self._lost:
            age_s = current_ts - t.last_seen_ts
            if age_s > self.re_entry_window_s:
                self._finished.append(t)
                continue
            still_lost.append(t)
            if t.appearance_hist is not None:
                sim = _appearance_similarity(appearance, t.appearance_hist)
                if sim > best_score:
                    best_score = sim
                    best_track = t

        self._lost = still_lost
        if best_track is not None:
            # Remove from lost — it's being reclaimed
            self._lost = [t for t in self._lost if t is not best_track]

        return best_track

    def get_active_confirmed(self) -> list[Track]:
        return [t for t in self._active if t.state == "confirmed"]

    def get_all_finished(self) -> list[Track]:
        return list(self._finished)

    def mark_staff(self, track_id: int) -> None:
        """Flag a track as staff (excludes it from customer metrics)."""
        for t in self._active:
            if t.track_id == track_id:
                t.is_staff = True
                logger.debug("Track %d flagged as staff", track_id)

    @property
    def active_count(self) -> int:
        return len([t for t in self._active if t.state == "confirmed" and not t.is_staff])


# ─── Standalone ReIDStore (testable interface over ByteTracker's re-entry logic) ─

class ReIDStore:
    """
    Standalone Re-ID gallery for unit-testing.
    In production, this is integrated into ByteTracker._find_reentry().
    """

    def __init__(self, threshold: float = 0.85, session_gap_s: float = 1800.0):
        self.threshold = threshold
        self.session_gap_s = session_gap_s
        # gallery: visitor_id → (appearance_hist, exit_time)
        self._gallery: dict[str, tuple[np.ndarray, float]] = {}
        # active: visitor_id → appearance_hist
        self._active: dict[str, np.ndarray] = {}

    def assign_visitor_id(self, appearance: np.ndarray, current_time: float) -> str:
        """Return matching visitor_id if appearance matches gallery, else new ID."""
        best_sim = self.threshold - 1e-9
        best_id: Optional[str] = None

        for vid, (hist, exit_time) in self._gallery.items():
            age = current_time - exit_time
            if age > self.session_gap_s:
                continue
            sim = self._cosine_sim(appearance, hist)
            if sim > best_sim:
                best_sim = sim
                best_id = vid

        if best_id is not None:
            # Reclaim from gallery
            del self._gallery[best_id]
            self._active[best_id] = appearance
            return best_id

        new_id = f"VIS_{uuid.uuid4().hex[:8]}"
        self._active[new_id] = appearance
        return new_id

    def record_exit(self, visitor_id: str, exit_time: float) -> None:
        hist = self._active.pop(visitor_id, None)
        if hist is not None:
            self._gallery[visitor_id] = (hist, exit_time)

    def _cosine_sim(self, a: np.ndarray, b: np.ndarray) -> float:
        return _appearance_similarity(a, b)
