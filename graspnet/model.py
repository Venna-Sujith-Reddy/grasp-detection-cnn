"""A small fully convolutional network in the spirit of GG-CNN (Morrison, Corke,
Leitner, 2018): depth image in, four per pixel maps out (grasp quality, cos 2a,
sin 2a, width). Every pixel gets a grasp prediction in one forward pass, so it
runs in a few milliseconds on a CPU.

Encoder: three strided conv blocks (144 -> 72 -> 36 -> 18).
Middle: two dilated convs that see a wider area without shrinking the map more.
Decoder: three transposed conv blocks back to 144 x 144, with skip connections
from the encoder so the output keeps sharp object edges.
"""
from __future__ import annotations

import torch
from torch import nn


def block(cin, cout, stride=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=stride, padding=dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class GraspNet(nn.Module):
    def __init__(self, ch=(16, 32, 64)):
        super().__init__()
        c1, c2, c3 = ch
        self.enc1 = nn.Sequential(block(1, c1), block(c1, c1, stride=2))      # 72
        self.enc2 = nn.Sequential(block(c1, c2), block(c2, c2, stride=2))     # 36
        self.enc3 = nn.Sequential(block(c2, c3), block(c3, c3, stride=2))     # 18
        self.mid = nn.Sequential(block(c3, c3, dilation=2), block(c3, c3, dilation=4))
        self.up3 = nn.ConvTranspose2d(c3, c2, 2, stride=2)                     # 36
        self.dec3 = block(2 * c2, c2)
        self.up2 = nn.ConvTranspose2d(c2, c1, 2, stride=2)                     # 72
        self.dec2 = block(2 * c1, c1)
        self.up1 = nn.ConvTranspose2d(c1, c1, 2, stride=2)                     # 144
        self.dec1 = block(c1, c1)
        self.head = nn.Conv2d(c1, 4, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.mid(self.enc3(e2))
        d3 = self.dec3(torch.cat([self.up3(e3), e2], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e1], 1))
        d1 = self.dec1(self.up1(d2))
        out = self.head(d1)
        quality = torch.sigmoid(out[:, 0])
        cos2 = torch.tanh(out[:, 1])
        sin2 = torch.tanh(out[:, 2])
        width = torch.relu(out[:, 3])
        return quality, cos2, sin2, width


def loss_fn(pred, target):
    """Quality: binary cross entropy on every pixel, positives weighted up because
    they are only about 1% of the image. Angle and width: squared error, only on
    pixels that are grasp points (angle also skipped on cylinders)."""
    q, c, s, w = pred
    tq, tc, ts, tw, tm = target
    pos = tq.sum().clamp(min=1.0)
    weight = 1.0 + 20.0 * tq
    lq = nn.functional.binary_cross_entropy(q, tq, weight=weight)
    la = (((c - tc) ** 2 + (s - ts) ** 2) * tm).sum() / tm.sum().clamp(min=1.0)
    lw = (((w - tw) ** 2) * tq).sum() / pos
    return lq + la + lw, {"quality": lq.item(), "angle": la.item(), "width": lw.item()}
