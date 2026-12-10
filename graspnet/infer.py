"""Turning the network's maps into grasps the robot can use, plus the two grasp
sources compared in the evaluation (learned model and the PCA baseline from the
pick and place project). Both see exactly the same noisy 640 x 480 depth crop."""
from __future__ import annotations

import mujoco
import numpy as np
import torch
from scipy import ndimage

from pickplace.perception import DepthCamera, Detection, detect

from .data import CROP, IMG_H, IMG_W, WIDTH_SCALE, add_noise, crop_window, normalise_depth
from .model import GraspNet


def load_model(path: str) -> GraspNet:
    net = GraspNet()
    net.load_state_dict(torch.load(path, map_location="cpu"))
    net.eval()
    return net


@torch.no_grad()
def predict_maps(net: GraspNet, depth_crop: np.ndarray):
    x = torch.from_numpy(normalise_depth(depth_crop))[None, None]
    q, c, s, w = (t[0].numpy() for t in net(x))
    return ndimage.gaussian_filter(q, 1.5), c, s, w


def maps_to_grasps(q, c, s, w, points, threshold=0.3, min_dist=6, max_grasps=12) -> list[Detection]:
    """Local maxima of the quality map, best first, each turned into a world grasp.
    The robot executes the first one, so the ranking matters."""
    peaks = (q == ndimage.maximum_filter(q, size=2 * min_dist + 1)) & (q > threshold)
    rc = np.argwhere(peaks)
    rc = rc[np.argsort(-q[peaks])][:max_grasps]
    out = []
    for r, col in rc:
        r0, r1, c0, c1 = max(r - 1, 0), r + 2, max(col - 1, 0), col + 2
        ang = 0.5 * np.arctan2(s[r0:r1, c0:c1].mean(), c[r0:r1, c0:c1].mean())
        p = np.median(points[r0:r1, c0:c1].reshape(-1, 3), axis=0)
        out.append(Detection(center=p, top_z=float(p[2]), yaw=float(ang),
                             width=float(w[r, col] * WIDTH_SCALE), length=0.0, n_pixels=int(q[r, col] * 1000)))
    return out


class _Eyes:
    """Renders the overhead camera at 640 x 480 for a given simulation, adds
    sensor noise and returns the crop (depth and world points)."""

    def __init__(self, noise: float, seed: int):
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        self._cams: dict[int, DepthCamera] = {}

    def look(self, m: mujoco.MjModel, d: mujoco.MjData):
        cam = self._cams.get(id(m))
        if cam is None:
            cam = self._cams[id(m)] = DepthCamera(m, width=IMG_W, height=IMG_H)
        depth = add_noise(cam.depth(d), self.rng, self.noise)
        r0, c0 = crop_window(cam, d)
        pts = cam.to_world(depth, d)[r0:r0 + CROP, c0:c0 + CROP]
        return depth[r0:r0 + CROP, c0:c0 + CROP], pts


class LearnedGrasps:
    name = "learned"

    def __init__(self, net: GraspNet, noise: float = 0.001, seed: int = 0):
        self.net, self.eyes = net, _Eyes(noise, seed)

    def __call__(self, m, d) -> list[Detection]:
        depth, pts = self.eyes.look(m, d)
        return self.from_crop(depth, pts)

    def from_crop(self, depth, pts):
        return maps_to_grasps(*predict_maps(self.net, depth), pts)


class PCAGrasps:
    """Baseline: connected components plus PCA on the top surface."""
    name = "pca"

    def __init__(self, noise: float = 0.001, seed: int = 0):
        self.eyes = _Eyes(noise, seed)

    def __call__(self, m, d) -> list[Detection]:
        depth, pts = self.eyes.look(m, d)
        return self.from_crop(depth, pts)

    @staticmethod
    def from_crop(depth, pts):
        # PCA gives no confidence score, so the order is nearest the robot first,
        # the same rule the pick and place project uses
        return sorted(detect(pts, min_pixels=40), key=lambda e: float(np.linalg.norm(e.center[:2])))
