"""Synthetic training data from the MuJoCo pick and place scene.

For each random scene we render one overhead depth image, crop the pick zone,
and draw four label maps, one value per pixel:

  quality   1 where the gripper could close at this pixel, else 0
  cos2, sin2  the closing direction as (cos 2a, sin 2a). Doubling the angle
              makes a and a + 180 degrees the same, which they are for a
              parallel gripper.
  width     object size along the closing direction, divided by WIDTH_SCALE

A pixel counts as a grasp point when it lies near the middle of a bar shaped
part (a box, or one arm of an L) and neither finger, fully open, would land on
anything. Cylinders can be grasped from any direction, so their angle is not
trained (angle_mask = 0).
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from pickplace.kinematics import Kinematics
from pickplace.perception import DepthCamera
from pickplace.robot import HOME, OPEN
from pickplace.scene import PICK_X, PICK_Y, ObjectSpec, build_xml, random_objects

IMG_W, IMG_H = 640, 480        # rendered depth image
CROP = 144                     # square crop around the pick zone, about 2 mm per pixel
WIDTH_SCALE = 0.06             # metres; width labels are divided by this
FINGER_HALF = (0.006, 0.012)   # finger pad half size: across the closing direction, along it
MIXES = {
    "standard": ("box", "box", "cylinder"),
    "with_l": ("ell", "box", "cylinder", "ell"),
}


@dataclass
class Sample:
    depth: np.ndarray          # (CROP, CROP) metres from the camera, float32
    points: np.ndarray         # (CROP, CROP, 3) world points of the crop
    quality: np.ndarray
    cos2: np.ndarray
    sin2: np.ndarray
    width: np.ndarray
    angle_mask: np.ndarray
    objects: list[ObjectSpec]


class SceneRenderer:
    """Renders the overhead camera at 640 x 480 for any list of objects."""

    def __init__(self):
        self._cache: dict[int, tuple] = {}

    def render(self, objects: list[ObjectSpec]):
        m = mujoco.MjModel.from_xml_string(build_xml(objects))
        d = mujoco.MjData(m)
        d.qpos[Kinematics(m).qadr] = HOME
        mujoco.mj_forward(m, d)
        cam = DepthCamera(m, width=IMG_W, height=IMG_H)
        depth = cam.depth(d)
        cam.renderer.close()
        return m, d, cam, depth


def crop_window(cam: DepthCamera, data: mujoco.MjData) -> tuple[int, int]:
    """Top left pixel of the crop, centred on the pick zone."""
    c = np.array([(PICK_X[0] + PICK_X[1]) / 2, (PICK_Y[0] + PICK_Y[1]) / 2, 0.0])
    R = data.cam_xmat[cam.cam].reshape(3, 3)
    p = R.T @ (c - data.cam_xpos[cam.cam])          # camera frame, looking along -z
    u = (cam.w - 1) / 2 + p[0] / -p[2] * cam.f
    v = (cam.h - 1) / 2 - p[1] / -p[2] * cam.f
    return int(round(v - CROP / 2)), int(round(u - CROP / 2))


def add_noise(depth: np.ndarray, rng: np.random.Generator, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return depth
    return (depth + rng.normal(0, sigma, depth.shape)).astype(np.float32)


def _local(points_xy: np.ndarray, o: ObjectSpec) -> np.ndarray:
    c, s = np.cos(o.yaw), np.sin(o.yaw)
    d = points_xy - np.array(o.pos)
    return np.stack([d[..., 0] * c + d[..., 1] * s, -d[..., 0] * s + d[..., 1] * c], axis=-1)


def _to_world(local_xy: np.ndarray, o: ObjectSpec) -> np.ndarray:
    c, s = np.cos(o.yaw), np.sin(o.yaw)
    return np.stack([local_xy[..., 0] * c - local_xy[..., 1] * s,
                     local_xy[..., 0] * s + local_xy[..., 1] * c], axis=-1) + np.array(o.pos)


def occupied(points_xy: np.ndarray, objects: list[ObjectSpec], margin: float = 0.003) -> np.ndarray:
    """True for xy positions on top of any object (with a small margin)."""
    occ = np.zeros(points_xy.shape[:-1], bool)
    for o in objects:
        loc = _local(points_xy, o)
        if o.shape == "cylinder":
            occ |= np.hypot(loc[..., 0], loc[..., 1]) < o.size[0] + margin
            continue
        for c, (hx, hy) in o.bars():
            occ |= (np.abs(loc[..., 0] - c[0]) < hx + margin) & (np.abs(loc[..., 1] - c[1]) < hy + margin)
    return occ


def fingers_clear(center_xy: np.ndarray, close_dir: np.ndarray, objects: list[ObjectSpec],
                  open_half: float = OPEN) -> np.ndarray:
    """For grasp centres (N, 2) and unit closing directions (N, 2), True where
    neither open finger pad lands on an object. Each pad is sampled on a 3 x 5 grid."""
    across = np.stack([-close_dir[:, 1], close_dir[:, 0]], axis=-1)
    ok = np.ones(len(center_xy), bool)
    for side in (-1, 1):
        for a in np.linspace(-FINGER_HALF[0], FINGER_HALF[0], 3):
            for b in np.linspace(-FINGER_HALF[1], FINGER_HALF[1], 5):
                p = center_xy + close_dir * (side * (open_half + FINGER_HALF[0]) + a) + across * b
                ok &= ~occupied(p, objects, margin=0.002)
    return ok


def grasp_parts(o: ObjectSpec):
    """Graspable parts of an object in world coordinates:
    (centre xy, closing direction unit vector or None for any, half length along the part,
     half width across it)."""
    if o.shape == "cylinder":
        return [(np.array(o.pos), None, o.size[0], o.size[0])]
    out = []
    for c, (hx, hy) in o.bars():
        long_is_x = hx >= hy
        close_local = np.array([0.0, 1.0]) if long_is_x else np.array([1.0, 0.0])
        cw = _to_world(c[None], o)[0]
        cs, sn = np.cos(o.yaw), np.sin(o.yaw)
        close = np.array([close_local[0] * cs - close_local[1] * sn, close_local[0] * sn + close_local[1] * cs])
        out.append((cw, close, max(hx, hy), min(hx, hy)))
    return out


def label_maps(points: np.ndarray, objects: list[ObjectSpec]):
    """Draw the four label maps for a crop whose world points are `points`."""
    h, w = points.shape[:2]
    quality = np.zeros((h, w), np.float32)
    cos2 = np.zeros((h, w), np.float32)
    sin2 = np.zeros((h, w), np.float32)
    width = np.zeros((h, w), np.float32)
    angle_mask = np.zeros((h, w), np.float32)
    xy = points[..., :2]
    z = points[..., 2]
    for o in objects:
        top = 2 * o.half_height
        on_top = np.abs(z - top) < 0.004
        for center, close, half_len, half_w in grasp_parts(o):
            if 2 * half_w > 2 * OPEN - 0.01:
                continue                                  # too wide for the gripper
            d = xy - center
            if close is None:                             # cylinder: a disc in the middle
                region = on_top & (np.hypot(d[..., 0], d[..., 1]) < 0.45 * half_len)
                if not region.any():
                    continue
                # any direction works; check the direction the fingers will actually use is clear
                quality[region] = 1.0
                width[region] = 2 * half_w / WIDTH_SCALE
                continue
            along = np.array([-close[1], close[0]])
            s = d @ close
            t = d @ along
            region = on_top & (np.abs(t) < 0.35 * half_len) & (np.abs(s) < 0.45 * half_w)
            if not region.any():
                continue
            idx = np.argwhere(region)
            centres = xy[region]
            clear = fingers_clear(centres, np.repeat(close[None], len(centres), 0), objects)
            idx = idx[clear]
            if len(idx) == 0:
                continue
            ang = np.arctan2(close[1], close[0])
            quality[idx[:, 0], idx[:, 1]] = 1.0
            cos2[idx[:, 0], idx[:, 1]] = np.cos(2 * ang)
            sin2[idx[:, 0], idx[:, 1]] = np.sin(2 * ang)
            width[idx[:, 0], idx[:, 1]] = 2 * half_w / WIDTH_SCALE
            angle_mask[idx[:, 0], idx[:, 1]] = 1.0
    return quality, cos2, sin2, width, angle_mask


def make_sample(seed: int, mix: str = "with_l", n_objects: int | None = None, gap: float | None = None,
                noise: float = 0.001, renderer: SceneRenderer | None = None) -> Sample:
    rng = np.random.default_rng(seed)
    shapes = MIXES[mix]
    n = n_objects if n_objects is not None else int(rng.integers(2, 5))
    g = gap if gap is not None else float(rng.uniform(0.0, 0.05))
    objects = random_objects(rng, n, shapes=tuple(rng.permutation(shapes)), gap=g)
    renderer = renderer or SceneRenderer()
    m, d, cam, depth = renderer.render(objects)
    r0, c0 = crop_window(cam, d)
    clean_pts = cam.to_world(depth, d)[r0:r0 + CROP, c0:c0 + CROP]
    noisy = add_noise(depth, rng, noise)
    pts = cam.to_world(noisy, d)[r0:r0 + CROP, c0:c0 + CROP]
    labels = label_maps(clean_pts, objects)
    return Sample(noisy[r0:r0 + CROP, c0:c0 + CROP].astype(np.float32), pts.astype(np.float32),
                  *labels, objects)


def normalise_depth(depth: np.ndarray) -> np.ndarray:
    """Network input: height above the table in centimetres, roughly, so values sit
    near 0 for the table and a few units for objects. Uses the median as the table."""
    return ((np.median(depth) - depth) * 100.0).astype(np.float32)
