"""
staff_filter.py — Classify store staff vs customers based on clothing appearance.

Design rationale (from CHOICES.md §1):
Considered three approaches:
  (A) VLM (GPT-4V / Claude Vision): prompt "is this person wearing a staff uniform?"
      on each bounding box crop. Accurate but 200-400ms/call → infeasible at 30fps.
      Would work for batch post-processing.
  (B) Deep person Re-ID model fine-tuned on staff/customer pairs: highest accuracy
      but requires labelled training data we don't have.
  (C) HSV colour histogram + aspect ratio rules: staff wear branded uniforms
      (consistent hue), customers wear varied clothing. This is the chosen approach.

The staff uniform colour must be calibrated per store (see STAFF_HUE_CONFIG below).
The calibration is done once from a reference frame showing a staff member, then
the dominant hue range is stored in store_layout.json.

If the store layout JSON specifies staff_uniform_hue_range, use that.
Otherwise fall back to a default (typical retail black/dark uniform range).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Default staff uniform hue ranges in HSV (Hue 0-180 in OpenCV).
# Purple/Purplle brand: hue ~140-160 (violet-magenta range).
# Black uniform: low saturation + low value → special case.
DEFAULT_STAFF_CONFIGS = {
    "ST1008": {
        "hue_low": 130,
        "hue_high": 165,
        "sat_min": 80,
        "val_min": 50,
        "min_fraction": 0.20,  # fraction of upper body pixels in hue range
    },
    "DEFAULT": {
        # Dark/black uniform: low saturation, any hue
        "hue_low": 0,
        "hue_high": 180,
        "sat_min": 0,
        "sat_max": 60,
        "val_min": 0,
        "val_max": 80,
        "min_fraction": 0.35,
    },
}


@dataclass
class StaffDetectionResult:
    is_staff: bool
    confidence: float
    dominant_hue: float
    reason: str


class StaffFilter:
    """
    Classifies persons as staff or customers using upper-body colour analysis.

    Usage:
        sf = StaffFilter(store_id="ST1008")
        result = sf.classify(frame, bbox)
        if result.is_staff:
            tracker.mark_staff(track_id)
    """

    def __init__(
        self,
        store_id: str = "DEFAULT",
        config: Optional[dict] = None,
        min_classification_hits: int = 5,
        staff_vote_threshold: float = 0.6,
    ) -> None:
        self.store_id = store_id
        self.config = config or DEFAULT_STAFF_CONFIGS.get(
            store_id, DEFAULT_STAFF_CONFIGS["DEFAULT"]
        )
        self.min_classification_hits = min_classification_hits
        self.staff_vote_threshold = staff_vote_threshold

        # Per-track vote accumulator: track_id → [is_staff_bool, ...]
        self._track_votes: dict[int, list[bool]] = {}

    def classify_frame(
        self,
        frame: np.ndarray,
        track_id: int,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
    ) -> Optional[StaffDetectionResult]:
        """
        Classify one frame of a track. Returns result after min_classification_hits.
        Accumulates votes to reduce per-frame noise.
        """
        result = self._classify_single(frame, x1, y1, x2, y2)
        if track_id not in self._track_votes:
            self._track_votes[track_id] = []
        self._track_votes[track_id].append(result.is_staff)

        votes = self._track_votes[track_id]
        if len(votes) >= self.min_classification_hits:
            staff_fraction = sum(votes) / len(votes)
            final_is_staff = staff_fraction >= self.staff_vote_threshold
            return StaffDetectionResult(
                is_staff=final_is_staff,
                confidence=staff_fraction if final_is_staff else 1 - staff_fraction,
                dominant_hue=result.dominant_hue,
                reason=f"vote_fraction={staff_fraction:.2f} over {len(votes)} frames",
            )
        return None  # Not enough votes yet

    def _classify_single(
        self,
        frame: np.ndarray,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
    ) -> StaffDetectionResult:
        """Single-frame heuristic classification."""
        h, w = frame.shape[:2]
        x1i, y1i = int(max(0, x1)), int(max(0, y1))
        x2i, y2i = int(min(w, x2)), int(min(h, y2))

        if x2i <= x1i or y2i <= y1i:
            return StaffDetectionResult(False, 0.0, 0.0, "invalid_bbox")

        crop = frame[y1i:y2i, x1i:x2i]
        bbox_h = y2i - y1i
        # Upper 55% of bounding box = torso/upper body
        upper_h = int(bbox_h * 0.55)
        upper = crop[:upper_h]

        if upper.size == 0 or upper.shape[0] < 5 or upper.shape[1] < 5:
            return StaffDetectionResult(False, 0.0, 0.0, "crop_too_small")

        hsv = cv2.cvtColor(upper, cv2.COLOR_BGR2HSV)
        total_pixels = hsv.shape[0] * hsv.shape[1]

        cfg = self.config
        hue_low = cfg.get("hue_low", 0)
        hue_high = cfg.get("hue_high", 180)
        sat_min = cfg.get("sat_min", 0)
        val_min = cfg.get("val_min", 0)
        sat_max = cfg.get("sat_max", 255)
        val_max = cfg.get("val_max", 255)
        min_fraction = cfg.get("min_fraction", 0.25)

        mask = cv2.inRange(
            hsv,
            np.array([hue_low, sat_min, val_min]),
            np.array([hue_high, sat_max, val_max]),
        )
        matched_pixels = int(cv2.countNonZero(mask))
        fraction = matched_pixels / total_pixels if total_pixels > 0 else 0.0

        # Dominant hue for debugging
        hue_channel = hsv[:, :, 0]
        dominant_hue = float(np.median(hue_channel))

        is_staff = fraction >= min_fraction
        return StaffDetectionResult(
            is_staff=is_staff,
            confidence=fraction,
            dominant_hue=dominant_hue,
            reason=f"hue_fraction={fraction:.2f}",
        )

    def reset_track(self, track_id: int) -> None:
        self._track_votes.pop(track_id, None)


# ---------------------------------------------------------------------------
# Utility: calibrate staff hue from a reference image
# ---------------------------------------------------------------------------

def calibrate_from_reference(image_path: str) -> dict:
    """
    Given an image of a staff member, compute the dominant hue range.
    Run this once per store to populate store_layout.json.

    Usage:
        config = calibrate_from_reference("staff_sample.jpg")
        # Add to store_layout.json as staff_uniform_config
    """
    frame = cv2.imread(image_path)
    if frame is None:
        raise ValueError(f"Cannot load image: {image_path}")

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0].flatten()
    sat = hsv[:, :, 1].flatten()

    # Filter to saturated pixels only (not white/grey/black background)
    saturated = hue[sat > 50]
    if len(saturated) == 0:
        return DEFAULT_STAFF_CONFIGS["DEFAULT"]

    p10, p90 = int(np.percentile(saturated, 10)), int(np.percentile(saturated, 90))
    return {
        "hue_low": max(0, p10 - 10),
        "hue_high": min(180, p90 + 10),
        "sat_min": 50,
        "val_min": 40,
        "min_fraction": 0.20,
    }
