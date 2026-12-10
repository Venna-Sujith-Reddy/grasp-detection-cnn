"""Compares the learned grasp detector with the PCA baseline.

    MUJOCO_GL=egl python scripts/evaluate.py --scenes 300 --episodes 40

Part 1, offline: on unseen scenes, is each proposed grasp correct (see
graspnet/metrics.py)? Reports precision of all proposals, the share of objects
that get at least one correct grasp, and whether the grasp the robot would
execute first is correct (learned: highest quality; PCA: nearest the robot,
since PCA gives no score).

Part 2, closed loop: the full pick and place pipeline from the pick and place
project runs with each grasp source on the same scenes, and we count objects
placed in the tray.

Both parts are run at two spacings ("spaced" and "tight", see CONDITIONS) and for two object mixes: "standard" (boxes and a cylinder, the
mix the PCA method was built for) and "with_l" (adds L shaped parts).
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from graspnet.data import MIXES, make_sample  # noqa: E402
from graspnet.infer import LearnedGrasps, PCAGrasps, load_model  # noqa: E402
from graspnet.metrics import grasp_ok  # noqa: E402
from pickplace.robot import PickPlace  # noqa: E402
from pickplace.scene import random_objects  # noqa: E402

TEST_SEED = 3_000_000
# gap between object footprints: "spaced" is the training range, "tight" packs them
# close enough that neighbouring parts touch in the depth image
CONDITIONS = {"spaced": (0.0, 0.05), "tight": (0.0, 0.006)}
MODEL = "models/graspnet.pt"
NOISE = 0.001


def offline_scene(args):
    seed, mix, cond = args
    torch.set_num_threads(1)
    gap = float(np.random.default_rng(seed + 7).uniform(*CONDITIONS[cond]))
    s = make_sample(seed, mix=mix, n_objects=3, gap=gap, noise=NOISE)
    rows = []
    for src in (LearnedGrasps(load_model(MODEL)), PCAGrasps()):
        t0 = time.perf_counter()
        grasps = src.from_crop(s.depth, s.points)
        ms = (time.perf_counter() - t0) * 1000
        checks = [grasp_ok(g.center[:2], g.yaw, s.objects) for g in grasps]
        covered = {k for ok, k in checks if ok}
        first = 0 if grasps else None       # the grasp the robot would execute
        rows.append(dict(seed=seed, mix=mix, cond=cond, method=src.name, objects=len(s.objects),
                         shapes=" ".join(o.shape for o in s.objects), proposals=len(grasps),
                         correct=sum(ok for ok, _ in checks), objects_covered=len(covered),
                         first_correct=int(first is not None and checks[first][0]), ms=round(ms, 2)))
    return rows


def episode(args):
    seed, mix, cond, method = args
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    gap = 0.03 if cond == "spaced" else 0.004
    objects = random_objects(rng, 3, shapes=tuple(rng.permutation(MIXES[mix])[:3]), gap=gap)
    src = LearnedGrasps(load_model(MODEL), NOISE, seed) if method == "learned" else PCAGrasps(NOISE, seed)
    ep = PickPlace(seed, objects=objects, grasp_source=src).run()
    shapes = {o.name: o.shape for o in objects}
    rows = [dict(seed=seed, mix=mix, cond=cond, method=method, object=p.object, shape=shapes.get(p.object, ""),
                 grasped=int(p.grasped), placed=int(p.placed), failure=p.failure,
                 wall_hit_steps=p.wall_hit_steps, tray_hit_steps=p.tray_hit_steps) for p in ep.picks]
    # objects never attempted (nothing detected any more) count as not placed
    for o in objects:
        if o.name not in {p.object for p in ep.picks}:
            rows.append(dict(seed=seed, mix=mix, cond=cond, method=method, object=o.name, shape=o.shape, grasped=0,
                             placed=0, failure="never attempted", wall_hit_steps=0, tray_hit_steps=0))
    return rows


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=300)
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    t0 = time.time()
    jobs = [(TEST_SEED + i, mix, c) for c in CONDITIONS for mix in MIXES for i in range(a.scenes)]
    with Pool(a.workers) as p:
        off = [r for rows in p.map(offline_scene, jobs, chunksize=8) for r in rows]
    write("results/offline.csv", off)
    jobs = [(TEST_SEED + 500_000 + i, mix, c, method) for c in CONDITIONS for mix in MIXES
            for i in range(a.episodes) for method in ("learned", "pca")]
    with Pool(a.workers) as p:
        eps = [r for rows in p.map(episode, jobs, chunksize=1) for r in rows]
    write("results/closed_loop.csv", eps)
    summary(off, eps, time.time() - t0)


def summary(off, eps, seconds):
    L = ["# Results", "",
         f"Run on {time.strftime('%Y-%m-%d')}, CPU only (4 threads), depth noise {NOISE * 1000:.0f} mm, "
         f"wall time {seconds / 60:.0f} min. Test scenes use seeds never used in training.", "",
         "Spacing: \"spaced\" draws the gap between object footprints from 0 to 5 cm (the training range); "
         "\"tight\" draws it from 0 to 6 mm offline and uses 4 mm in the closed loop, so parts nearly touch.", "",
         "## Offline: are the proposed grasps correct?", "",
         "| spacing | mix | method | scenes | proposals per scene | precision | objects with a correct grasp | robot's first grasp correct | ms per image |",
         "|---|---|---|---|---|---|---|---|---|"]
    for c in CONDITIONS:
      for mix in MIXES:
        for m in ("learned", "pca"):
            r = [x for x in off if x["cond"] == c and x["mix"] == mix and x["method"] == m]
            if not r:
                continue
            props = sum(x["proposals"] for x in r)
            L.append(f"| {c} | {mix} | {m} | {len(r)} | {props / len(r):.1f} | "
                     f"{sum(x['correct'] for x in r) / max(props, 1):.1%} | "
                     f"{sum(x['objects_covered'] for x in r)} of {sum(x['objects'] for x in r)} "
                     f"({sum(x['objects_covered'] for x in r) / sum(x['objects'] for x in r):.1%}) | "
                     f"{sum(x['first_correct'] for x in r) / len(r):.1%} | "
                     f"{np.median([x['ms'] for x in r]):.1f} |")
    L += ["", "## Closed loop: full pick and place in simulation", "",
          "| spacing | mix | method | objects | grasped | placed in tray | placed, L shapes only | wall contact picks |",
          "|---|---|---|---|---|---|---|---|"]
    for c in CONDITIONS:
      for mix in MIXES:
        for m in ("learned", "pca"):
            r = [x for x in eps if x["cond"] == c and x["mix"] == mix and x["method"] == m]
            if not r:
                continue
            ls = [x for x in r if x["shape"] == "ell"]
            lcell = f"{sum(x['placed'] for x in ls)} of {len(ls)}" if ls else "n/a"
            L.append(f"| {c} | {mix} | {m} | {len(r)} | {sum(x['grasped'] for x in r)} | "
                     f"{sum(x['placed'] for x in r)} of {len(r)} ({sum(x['placed'] for x in r) / len(r):.1%}) | "
                     f"{lcell} | {sum(1 for x in r if x['wall_hit_steps'] > 0)} |")
    L += ["", "Failure reasons (closed loop):", ""]
    for c in CONDITIONS:
      for m in ("learned", "pca"):
        reasons = {}
        for x in eps:
            if x["cond"] == c and x["method"] == m and not x["placed"]:
                reasons[x["failure"] or "other"] = reasons.get(x["failure"] or "other", 0) + 1
        L.append(f"- {c}, {m}: " + (", ".join(f"{k} {v}" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])) or "none"))
    open("results/summary.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
