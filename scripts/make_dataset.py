"""Renders the training and validation sets to data/*.npz.

    MUJOCO_GL=egl python scripts/make_dataset.py --train 3000 --val 300

Seeds: training 1_000_000 + i, validation 2_000_000 + i. The test scenes in
scripts/evaluate.py use 3_000_000 + i, so no test scene is ever seen in training.
"""
from __future__ import annotations

import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from graspnet.data import make_sample, normalise_depth  # noqa: E402

TRAIN_SEED, VAL_SEED = 1_000_000, 2_000_000


def one(seed: int):
    mix = "with_l" if seed % 2 == 0 else "standard"
    s = make_sample(seed, mix=mix)
    return (normalise_depth(s.depth), s.quality.astype(np.uint8), s.cos2.astype(np.float16),
            s.sin2.astype(np.float16), s.width.astype(np.float16), s.angle_mask.astype(np.uint8))


def build(seeds, path, workers):
    with Pool(workers) as p:
        rows = p.map(one, seeds, chunksize=16)
    cols = list(zip(*rows))
    np.savez_compressed(path, depth=np.stack(cols[0]), quality=np.stack(cols[1]), cos2=np.stack(cols[2]),
                        sin2=np.stack(cols[3]), width=np.stack(cols[4]), angle_mask=np.stack(cols[5]),
                        seeds=np.array(seeds))
    print(path, len(seeds), "positive pixels per image:", float(np.stack(cols[1]).sum((1, 2)).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=3000)
    ap.add_argument("--val", type=int, default=300)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.makedirs("data", exist_ok=True)
    build([TRAIN_SEED + i for i in range(a.train)], "data/train.npz", a.workers)
    build([VAL_SEED + i for i in range(a.val)], "data/val.npz", a.workers)


if __name__ == "__main__":
    main()
