import numpy as np
import torch

from graspnet.data import grasp_parts, label_maps, make_sample
from graspnet.metrics import angle_diff_deg, grasp_ok
from graspnet.model import GraspNet, loss_fn
from graspnet.train import augment
from pickplace.scene import ObjectSpec


def box(pos=(0.46, -0.21), yaw=0.3, size=(0.015, 0.035, 0.02)):
    return ObjectSpec("obj0", "box", size, pos, yaw, (1, 0, 0, 1))


def test_angle_diff_treats_opposite_directions_as_equal():
    assert angle_diff_deg(0.1, 0.1 + np.pi) < 1e-6
    assert abs(angle_diff_deg(0.0, np.pi / 2) - 90) < 1e-6


def test_a_box_is_grasped_across_its_short_side():
    o = box()
    (c, close, half_len, half_w), = grasp_parts(o)
    assert np.allclose(c, o.pos)
    assert abs(half_w - 0.015) < 1e-9 and abs(half_len - 0.035) < 1e-9
    # short side is the local x axis, so the fingers close along the box's yaw
    assert angle_diff_deg(np.arctan2(close[1], close[0]), o.yaw) < 1e-6


def test_metric_accepts_the_right_grasp_and_rejects_wrong_ones():
    o = box()
    assert grasp_ok(o.pos, o.yaw, [o])[0]
    assert not grasp_ok(o.pos, o.yaw + np.pi / 2, [o])[0]          # closing along the long side
    assert not grasp_ok((o.pos[0] + 0.06, o.pos[1]), o.yaw, [o])[0]  # next to the object


def test_metric_rejects_a_grasp_whose_finger_lands_on_a_neighbour():
    o = box()
    close = np.array([np.cos(o.yaw), np.sin(o.yaw)])
    neighbour = ObjectSpec("obj1", "cylinder", (0.015, 0.02), tuple(np.array(o.pos) + close * 0.06), 0.0,
                           (0, 1, 0, 1))
    assert grasp_ok(o.pos, o.yaw, [o])[0]
    assert not grasp_ok(o.pos, o.yaw, [o, neighbour])[0]


def test_labels_mark_the_middle_of_each_object():
    s = make_sample(1_000_000, noise=0.0)
    assert s.quality.sum() > 50
    pos = s.quality > 0
    for (r, c) in np.argwhere(pos)[::25]:
        ok, _ = grasp_ok(s.points[r, c, :2], 0.5 * np.arctan2(s.sin2[r, c], s.cos2[r, c]), s.objects)
        assert ok, (r, c)
    # angle maps are unit vectors where they are trained
    m = s.angle_mask > 0
    assert np.allclose(s.cos2[m] ** 2 + s.sin2[m] ** 2, 1.0, atol=1e-5)


def test_augmentation_keeps_angle_maps_consistent():
    rng = np.random.default_rng(0)
    q = torch.zeros(1, 8, 8)
    q[0, 2, 3] = 1
    ang = 0.4
    c = q * np.cos(2 * ang)
    s = q * np.sin(2 * ang)
    for _ in range(10):
        d2, q2, c2, s2, w2, m2 = augment([q.clone(), q.clone(), c.clone(), s.clone(), q.clone(), q.clone()], rng)
        assert q2.sum() == 1
        a2 = 0.5 * np.arctan2(float(s2[q2 > 0]), float(c2[q2 > 0]))
        # a turn adds 90 degrees, a mirror negates; either way the result is one of these
        candidates = [ang, -ang, ang + np.pi / 2, -ang + np.pi / 2]
        assert min(angle_diff_deg(a2, x) for x in candidates) < 1e-4


def test_network_shapes_and_loss_run():
    net = GraspNet()
    x = torch.zeros(2, 1, 144, 144)
    out = net(x)
    assert all(t.shape == (2, 144, 144) for t in out)
    tgt = [torch.zeros(2, 144, 144) for _ in range(5)]
    loss, parts = loss_fn(out, tgt)
    loss.backward()
    assert set(parts) == {"quality", "angle", "width"}
