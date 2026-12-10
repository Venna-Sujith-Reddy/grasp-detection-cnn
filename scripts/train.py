"""python scripts/train.py --epochs 20   (writes models/graspnet.pt and results/training.csv)"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from graspnet.train import train  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    net, hist = train("data/train.npz", "data/val.npz", epochs=a.epochs, log=lambda s: print(s, flush=True))
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    torch.save(net.state_dict(), "models/graspnet.pt")
    with open("results/training.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0]))
        w.writeheader()
        w.writerows(hist)


if __name__ == "__main__":
    main()
