"""Draws results/example.png: one unseen test scene with L shaped parts, the
network's quality map, and the grasps each method would try first.

    PYTHONPATH=.:../robot-pick-and-place-sim MUJOCO_GL=egl python scripts/make_figure.py --seed 3000002
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from graspnet.data import make_sample  # noqa: E402
from graspnet.infer import PCAGrasps, load_model, maps_to_grasps, predict_maps  # noqa: E402
from graspnet.metrics import grasp_ok  # noqa: E402


def pixel_of(points, xy):
    d = np.linalg.norm(points[..., :2] - np.asarray(xy)[None, None], axis=-1)
    r, c = np.unravel_index(np.argmin(d), d.shape)
    return r, c


def draw(ax, points, g, colour, label):
    r, c = pixel_of(points, g.center[:2])
    # the closing direction in world xy, drawn in image coordinates; work out the
    # image direction of world +x and +y from neighbouring pixels
    dx = points[r, min(c + 1, points.shape[1] - 1), :2] - points[r, max(c - 1, 0), :2]
    dy = points[min(r + 1, points.shape[0] - 1), c, :2] - points[max(r - 1, 0), c, :2]
    m = np.linalg.inv(np.stack([dx, dy], 1) / 2.0)  # world step -> (col, row) step
    v = m @ np.array([np.cos(g.yaw), np.sin(g.yaw)]) * 0.02  # 2 cm each way
    ax.plot([c - v[0], c + v[0]], [r - v[1], r + v[1]], color=colour, lw=3, solid_capstyle="round")
    ax.plot(c, r, "o", color=colour, ms=5, label=label)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=3000002)
    ap.add_argument("--out", default="results/example.png")
    a = ap.parse_args()
    # same scene as the "spaced, with_l" offline test row for this seed
    gap = float(np.random.default_rng(a.seed + 7).uniform(0.0, 0.05))
    s = make_sample(a.seed, mix="with_l", n_objects=3, gap=gap, noise=0.001)
    net = load_model("models/graspnet.pt")
    q, c, si, w = predict_maps(net, s.depth)
    learned = maps_to_grasps(q, c, si, w, s.points)
    pca = PCAGrasps.from_crop(s.depth, s.points)
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.2))
    axs[0].imshow(s.depth, cmap="viridis_r")
    axs[0].set_title("Input: noisy depth image")
    axs[1].imshow(q, cmap="magma", vmin=0, vmax=1)
    axs[1].set_title("Network: grasp quality per pixel")
    axs[2].imshow(s.depth, cmap="gray_r")
    for i, g in enumerate(learned[:len(s.objects)]):
        draw(axs[2], s.points, g, "tab:green", "learned" if i == 0 else None)
    if pca:
        draw(axs[2], s.points, pca[0], "tab:red", "PCA first grasp")
    ok_l = grasp_ok(learned[0].center[:2], learned[0].yaw, s.objects)[0] if learned else False
    ok_p = grasp_ok(pca[0].center[:2], pca[0].yaw, s.objects)[0] if pca else False
    axs[2].set_title(f"Grasps (learned first: {'correct' if ok_l else 'wrong'}, PCA first: {'correct' if ok_p else 'wrong'})",
                     fontsize=10)
    axs[2].legend(loc="lower right", fontsize=8)
    for ax in axs:
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)
    print(a.out, "learned first correct:", ok_l, "pca first correct:", ok_p)


if __name__ == "__main__":
    main()
