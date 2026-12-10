"""Is a predicted grasp a good one? Checked against the true object shapes.

A grasp (centre, closing direction) is counted as correct when
  1. the centre lies on a graspable part, within the middle 60% of its length
     and 60% of its width,
  2. the closing direction is within 30 degrees of across the part (any
     direction for a cylinder), and
  3. neither open finger would land on any object.
This is the same idea as the usual rectangle metric for grasp datasets
(angle within 30 degrees, overlap above 25%), adapted to known 3D shapes.
"""
from __future__ import annotations

import numpy as np

from .data import OPEN, fingers_clear, grasp_parts


def angle_diff_deg(a: float, b: float) -> float:
    d = (a - b) % np.pi
    return float(np.degrees(min(d, np.pi - d)))


def grasp_ok(center_xy, yaw, objects, max_angle=30.0) -> tuple[bool, int | None]:
    """Returns (correct, index of the object it is on or None)."""
    close = np.array([np.cos(yaw), np.sin(yaw)])
    for k, o in enumerate(objects):
        for c, cl, half_len, half_w in grasp_parts(o):
            d = np.asarray(center_xy) - c
            if cl is None:
                on = np.hypot(*d) < 0.6 * half_len
                ang_ok = True
            else:
                along = np.array([-cl[1], cl[0]])
                on = abs(d @ along) < 0.6 * half_len and abs(d @ cl) < 0.6 * half_w
                ang_ok = angle_diff_deg(yaw, np.arctan2(cl[1], cl[0])) < max_angle
            if on:
                clear = bool(fingers_clear(np.asarray(center_xy)[None], close[None], objects, OPEN)[0])
                return bool(ang_ok and clear), k
    return False, None
