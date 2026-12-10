"""Training loop. Augmentation: random 90 degree turns and mirror flips of the
whole image, with the angle maps turned to match (a turn by 90 degrees adds 180
degrees to 2a, so cos2 and sin2 both flip sign; a mirror flips sin2)."""
from __future__ import annotations

import time

import numpy as np
import torch

from .model import GraspNet, loss_fn


def load(path):
    z = np.load(path)
    return [torch.from_numpy(z[k].astype(np.float32)) for k in
            ("depth", "quality", "cos2", "sin2", "width", "angle_mask")]


def augment(batch, rng):
    d, q, c, s, w, m = batch
    k = int(rng.integers(4))
    if k:
        d, q, c, s, w, m = (torch.rot90(t, k, (1, 2)) for t in (d, q, c, s, w, m))
        if k % 2:
            c, s = -c, -s
    if rng.random() < 0.5:
        d, q, c, s, w, m = (torch.flip(t, (2,)) for t in (d, q, c, s, w, m))
        s = -s
    return d, q, c, s, w, m


def train(train_path, val_path, epochs=20, batch=32, lr=2e-3, seed=0, log=print):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, va = load(train_path), load(val_path)
    net = GraspNet()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * ((len(tr[0]) + batch - 1) // batch))
    history = []
    for ep in range(epochs):
        net.train()
        t0 = time.time()
        order = rng.permutation(len(tr[0]))
        tot = 0.0
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            d, q, c, s, w, m = augment([t[idx] for t in tr], rng)
            pred = net(d[:, None])
            loss, _ = loss_fn(pred, (q, c, s, w, m))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        net.eval()
        with torch.no_grad():
            vl, parts = 0.0, {}
            for i in range(0, len(va[0]), 64):
                b = [t[i:i + 64] for t in va]
                l, p = loss_fn(net(b[0][:, None]), b[1:])
                vl += l.item() * len(b[0])
                for k, v in p.items():
                    parts[k] = parts.get(k, 0.0) + v * len(b[0])
        n = len(va[0])
        row = {"epoch": ep + 1, "train_loss": tot / len(order), "val_loss": vl / n,
               **{f"val_{k}": v / n for k, v in parts.items()}, "seconds": time.time() - t0}
        history.append(row)
        log(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
    return net, history
