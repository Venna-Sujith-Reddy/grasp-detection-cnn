# Grasp detection CNN

A small convolutional network that looks at an overhead depth image and predicts,
for every pixel, whether a parallel jaw gripper centred there would get a good
grasp, at what angle, and how wide to open. It runs in about 10 ms per image on a
CPU and plugs straight into my [robot pick and place simulation](https://github.com/Venna-Sujith-Reddy/robot-pick-and-place-sim)
as a drop in replacement for its hand written grasp detector.

The design follows GG-CNN (Morrison, Corke and Leitner, 2018). Training data is
generated in MuJoCo, so no image was labelled by hand.

![Depth input, predicted quality map, and the grasps each method tries](results/example.png)

One unseen test scene (seed 3000002). The network puts its high quality regions
on the straight bars of each L and skips the corners; PCA closes across the middle
of the bottom L, where the fingers would land on the bend. Drawn by
`scripts/make_figure.py`.

## Why

The pick and place project finds grasps with PCA: take each blob of points, find
its long axis, close the gripper across it at the blob centre. That is fine for
boxes and cylinders. On an L shaped part it fails, because the centre of an L can
be empty air inside the bend and its long axis runs diagonally across the corner.
The question this project answers: can a small learned model handle shapes the
hand written rule was not designed for, without losing anything on the easy ones?

## Results

All numbers below come from `scripts/evaluate.py` on scenes whose random seeds
were never used for training. Full tables are in [`results/summary.md`](results/summary.md),
raw rows in `results/offline.csv` and `results/closed_loop.csv`. Depth has 1 mm of
Gaussian noise added. CPU only.

**Offline** (300 scenes per row, 3 objects each). A grasp counts as correct when
its centre is on the middle of a graspable part, its angle is within 30 degrees of
across the part, and neither open finger lands on anything. "First grasp" is the
one the robot would actually execute.

| spacing | objects | method | first grasp correct | objects with a correct grasp |
|---|---|---|---|---|
| spaced | boxes, cylinder | learned | 95.7% | 95.4% |
| spaced | boxes, cylinder | PCA | 95.7% | 93.3% |
| spaced | with L shapes | learned | **94.7%** | **94.1%** |
| spaced | with L shapes | PCA | 55.3% | 60.0% |
| tight | boxes, cylinder | learned | 90.0% | 87.1% |
| tight | boxes, cylinder | PCA | 84.7% | 83.1% |
| tight | with L shapes | learned | **84.7%** | **86.7%** |
| tight | with L shapes | PCA | 52.0% | 52.9% |

"Spaced" gaps between objects are 0 to 5 cm, the training range. "Tight" gaps are
0 to 6 mm, so parts nearly touch.

**Closed loop** (40 scenes per row, 120 objects): the full simulated robot picks
every object and puts it in the tray, using either detector.

| spacing | objects | learned: placed | PCA: placed |
|---|---|---|---|
| spaced | boxes, cylinder | 120 of 120 | 120 of 120 |
| spaced | with L shapes | 120 of 120 | 120 of 120 |
| tight (4 mm gaps) | boxes, cylinder | 118 of 120 | 117 of 120 |
| tight (4 mm gaps) | with L shapes | 120 of 120 | 115 of 120 |

Every failure was a grasp that slipped (learned 2, PCA 8). In 4 of the 480 tight
picks the carried part brushed the wall for a few milliseconds of sim time; all
four were still placed.

**What this does and does not show.** Offline, the learned model is far better on
L shapes (95% vs 55% first grasp correct) and a little better everywhere else. In
the closed loop the gap is much smaller: with normal spacing PCA still placed all
65 L shapes, because the simulated gripper is forgiving and a grasp the strict
geometric metric calls wrong often holds anyway. The physical advantage only shows
up when parts are packed tight (120 vs 115 placed with L shapes), and at 120
objects per row that difference is suggestive, not conclusive. Speed: PCA takes
about 1 ms, the network about 10 ms.

**Training**: 4,000 generated scenes, 400 for validation, 20 epochs, about 55 s an
epoch on 4 CPU threads. Per epoch losses are in `results/training.csv`. The model
has 182,868 parameters and is saved in `models/graspnet.pt` (about 750 KB).

## How it works

1. **Data** (`graspnet/data.py`): random scenes of 2 to 4 objects are rendered as
   640 x 480 overhead depth images and cropped to 144 x 144 around the pick zone.
   Labels come from the known object poses: good grasp centres are the middle of
   each straight bar of an object (an L is two bars), kept only where the open
   fingers would not land on anything.
2. **Network** (`graspnet/model.py`): an encoder decoder with skip connections and
   dilated convs in the middle. Four output maps: quality (sigmoid), cos 2a and
   sin 2a (tanh), width (ReLU).
3. **Angle encoding**: a parallel gripper is the same at a and a + 180 degrees,
   so the network predicts cos 2a and sin 2a, which are identical for both.
4. **Loss**: weighted binary cross entropy for quality (good pixels are about 1%
   of the image), squared error for angle and width on good pixels only.
5. **Training** (`graspnet/train.py`): AdamW, one cycle schedule, random 90 degree
   turns and mirror flips with the angle maps transformed to match.
6. **Inference** (`graspnet/infer.py`): smooth the quality map, take local maxima,
   read angle and width there, return grasps best first.

The design choices and the questions an interviewer is likely to ask are written up
in [`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md).

## Run it

This repo uses the scene, camera and robot code from the pick and place project,
so clone both side by side:

```
git clone https://github.com/Venna-Sujith-Reddy/robot-pick-and-place-sim
git clone https://github.com/Venna-Sujith-Reddy/grasp-detection-cnn
cd grasp-detection-cnn
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=.:../robot-pick-and-place-sim MUJOCO_GL=egl

pytest -q                                              # 7 tests
python scripts/make_dataset.py --train 4000 --val 400  # a few minutes on 4 cores
python scripts/train.py --epochs 20                    # about 18 min on 4 CPU threads
python scripts/evaluate.py --scenes 300 --episodes 40  # about 10 min
```

The trained model is included, so you can skip straight to `evaluate.py`.
Use `MUJOCO_GL=glfw` on a machine with a display.

## Layout

```
graspnet/data.py     scene generation, rendering, labels
graspnet/model.py    network and loss
graspnet/train.py    training loop and augmentation
graspnet/infer.py    maps to grasps, and both grasp sources for the robot
graspnet/metrics.py  the grasp correctness check
scripts/             dataset, training and evaluation entry points
tests/               unit tests (labels, metric, augmentation, network)
results/             measured results
docs/HOW_IT_WORKS.md study notes
```

## Limits

- Simulation only. Real depth cameras have missing pixels, reflections and edge
  noise that this data does not model, so the model would need domain
  randomisation or fine tuning on real images before use on a robot.
- Top down grasps only, on a flat table with up to 4 well separated or loosely
  touching objects. Not a cluttered bin.
- Labels come from geometry rules, not from simulating each grasp, which is why
  the offline metric is stricter than what physically works.
