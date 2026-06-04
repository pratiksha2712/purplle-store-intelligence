"""
zone_mapper.py — Map person foot-point coordinates to named store zones.

Uses polygon point-in-polygon testing via Shapely. Zone boundaries are defined
as normalised [0,1] polygon coordinates in store_layout.json, then scaled to
the actual frame resolution at runtime.

Design rationale (CHOICES.md §2):
Polygon mapping chosen over VLM-based zone classification because:
  - Deterministic: same input always gives same zone
  - Zero latency: < 1ms per person per frame
  - Auditable: zones visible in the layout JSON
  - VLM alternative would require a frame crop + API call per person per frame
    (~200ms), making real-time processing impossible without heavy parallelism.

The one trade-off: polygon boundaries must be manually defined from the floor plan.
This is a one-time setup cost of ~30 minutes per store.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

try:
    from shapely.geometry import Point, Polygon
    SHAPELY_AVAILABLE = True
except ImportError:
    SHAPELY_AVAILABLE = False
    logger.warning("Shapely not available; falling back to ray-casting zone mapper")


# ---------------------------------------------------------------------------
# Ray-casting fallback (no external dependency)
# ---------------------------------------------------------------------------

def _point_in_polygon_raycast(px: float, py: float, polygon: list[tuple[float, float]]) -> bool:
    """Ray casting algorithm for point-in-polygon test."""
    n = len(polygon)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ZoneDefinition:
    zone_id: str
    zone_name: str
    zone_type: str
    sku_zone: Optional[str]
    is_revenue_zone: bool
    camera_id: str
    polygon_norm: list[tuple[float, float]]  # normalised [0,1] coordinates

    def contains_norm(self, nx: float, ny: float) -> bool:
        """Check if normalised point (nx, ny) is inside this zone."""
        if SHAPELY_AVAILABLE:
            return Point(nx, ny).within(Polygon(self.polygon_norm))
        return _point_in_polygon_raycast(nx, ny, self.polygon_norm)

    def contains_pixel(self, px: float, py: float, frame_w: int, frame_h: int) -> bool:
        """Check if pixel point (px, py) is inside this zone."""
        return self.contains_norm(px / frame_w, py / frame_h)


@dataclass
class ZoneAssignment:
    zone_id: str
    zone_name: str
    zone_type: str
    sku_zone: Optional[str]
    is_revenue_zone: bool
    hotspot_x: float
    hotspot_y: float


# ---------------------------------------------------------------------------
# Zone mapper
# ---------------------------------------------------------------------------

class ZoneMapper:
    """
    Assign frame-coordinate points to named store zones.

    Usage:
        mapper = ZoneMapper.from_json("configs/store_layout.json", camera_id="CAM_FLOOR_02")
        assignment = mapper.assign(foot_x=320, foot_y=540, frame_w=1920, frame_h=1080)
        if assignment:
            print(assignment.zone_name)  # "MAKEUP_UNIT"
    """

    def __init__(
        self,
        zones: list[ZoneDefinition],
        camera_id: str,
        store_id: str,
    ) -> None:
        self.zones = zones
        self.camera_id = camera_id
        self.store_id = store_id
        # Filter zones to those covered by this camera
        self._camera_zones = [z for z in zones if z.camera_id == camera_id]
        logger.info(
            "ZoneMapper for %s/%s: %d zones",
            store_id,
            camera_id,
            len(self._camera_zones),
        )

    @classmethod
    def from_json(cls, layout_path: str, camera_id: str) -> "ZoneMapper":
        with open(layout_path) as f:
            layout = json.load(f)

        zones = []
        for z in layout.get("zones", []):
            poly = z.get("polygon_norm", [])
            # Convert [[x,y], [x,y]...] to list of tuples
            if poly and isinstance(poly[0], list):
                poly = [tuple(p) for p in poly]
            zones.append(ZoneDefinition(
                zone_id=z["zone_id"],
                zone_name=z["zone_name"],
                zone_type=z["zone_type"],
                sku_zone=z.get("sku_zone"),
                is_revenue_zone=z.get("is_revenue_zone", False),
                camera_id=z.get("camera_id", camera_id),
                polygon_norm=poly,
            ))

        return cls(
            zones=zones,
            camera_id=camera_id,
            store_id=layout.get("store_id", "UNKNOWN"),
        )

    def assign(
        self,
        foot_x: float,
        foot_y: float,
        frame_w: int,
        frame_h: int,
    ) -> Optional[ZoneAssignment]:
        """
        Assign a foot-point to a zone.

        Uses the bottom-centre of the bounding box (foot point) rather than
        the centroid because it better represents where a person is standing,
        especially near shelves (their head/torso may be in the aisle while
        their feet are at the shelf).
        """
        for z in self._camera_zones:
            if z.contains_pixel(foot_x, foot_y, frame_w, frame_h):
                return ZoneAssignment(
                    zone_id=z.zone_id,
                    zone_name=z.zone_name,
                    zone_type=z.zone_type,
                    sku_zone=z.sku_zone,
                    is_revenue_zone=z.is_revenue_zone,
                    hotspot_x=foot_x,
                    hotspot_y=foot_y,
                )
        return None  # Person is in the FOH / general floor area

    def get_billing_zones(self) -> list[ZoneDefinition]:
        return [z for z in self.zones if z.zone_type in ("BILLING", "BILLING_QUEUE")]

    def get_zone_by_id(self, zone_id: str) -> Optional[ZoneDefinition]:
        for z in self.zones:
            if z.zone_id == zone_id:
                return z
        return None


# ---------------------------------------------------------------------------
# Entry/exit line detector
# ---------------------------------------------------------------------------

@dataclass
class CrossingLine:
    """
    A virtual line that detects when a person crosses it and in which direction.

    The line is defined by two normalised endpoints. "Inbound" means crossing
    from negative to positive side (defined by the line normal).
    """
    x1_norm: float
    y1_norm: float
    x2_norm: float
    y2_norm: float

    def which_side(self, nx: float, ny: float) -> int:
        """
        Returns +1 or -1 depending on which side of the line the point is.
        Uses cross product of line vector with point-to-line vector.
        """
        dx = self.x2_norm - self.x1_norm
        dy = self.y2_norm - self.y1_norm
        cross = dx * (ny - self.y1_norm) - dy * (nx - self.x1_norm)
        return 1 if cross >= 0 else -1

    def detect_crossing(
        self,
        prev_nx: float,
        prev_ny: float,
        curr_nx: float,
        curr_ny: float,
    ) -> Optional[str]:
        """
        Returns "entry", "exit", or None.
        "entry" = crossed from side -1 to side +1 (inbound direction).
        """
        prev_side = self.which_side(prev_nx, prev_ny)
        curr_side = self.which_side(curr_nx, curr_ny)
        if prev_side == curr_side:
            return None
        return "entry" if curr_side == 1 else "exit"


# Alias for test compatibility
Zone = ZoneDefinition
