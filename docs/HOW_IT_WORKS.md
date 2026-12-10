# How it works, and what an interviewer will ask

Read this with the code open. Every section points at the file it talks about.
If you can explain each part out loud without looking, you are ready.

## 1. The problem

A robot looks down at a table with a depth camera. It has a parallel jaw gripper:
two fingers that close toward each other. For each object it needs a grasp:

- a point on the table (x, y) where the gripper centre goes,
- an angle: the direction the fingers close in,
- a width: how far apart the fingers are when they touch the object.

The pick and place project already does this with a hand written method (PCA on
each blob of points). That works when every object is a box or a cylinder,
because the long axis of a box tells you how to grab it. It breaks on an L shaped
part: the long axis of the whole L runs diagonally across the corner, and the
centre of the blob can sit in empty air inside the bend. This project trains a
small neural network that learns where to grasp from examples instead.

## 2. Where the training data comes from (`graspnet/data.py`)

There is no hand labelling. Every scene is generated in MuJoCo using the same
scene code as the pick and place project, so the true pose of every object is
known exactly.

1. `make_sample(seed)` drops 2 to 4 random objects on the table (boxes,
   cylinders and L shapes). The gap between them is random from 0 to 5 cm.
2. `SceneRenderer` renders a 640 x 480 overhead depth image (about 2 mm per pixel
   at table height), and we crop the 144 x 144 window around the pick zone.
3. `add_noise` adds 1 mm Gaussian noise to the depth, roughly what a real
   structured light sensor gives at this range.
4. `label_maps` turns the known shapes into four target images:
   - **quality**: 1 where a grasp centred on that pixel would work, 0 elsewhere,
   - **cos 2a and sin 2a**: the closing angle, encoded (see section 4),
   - **width**: the opening needed, divided by 6 cm so it sits near 0 to 1,
   - plus an **angle mask** that is 0 on cylinders, where any angle works.

What counts as a good grasp pixel: it lies in the middle part of one bar of an
object (within 35% of the half length and 45% of the half width from the bar
centre), and with the fingers fully open at that angle, neither finger would land
on any object (`fingers_clear`). An L shape is two bars, so it gets two separate
good regions and the corner gets none. That is exactly the knowledge we want the
network to pick up.

**Likely question: "Isn't this cheating, since you generate labels from ground
truth?"** No. Ground truth is only used to make labels for training. At test time
the network sees only the noisy depth image, never the object list.

**Likely question: "Will it work on a real camera?"** Not directly. This is the
sim to real gap. Simulated depth has no missing pixels, no reflections and no
edge artefacts. The usual fixes are adding those artefacts in simulation (domain
randomisation), fine tuning on a few real labelled images, or both. Say this
plainly; it is the honest answer.

## 3. The network (`graspnet/model.py`)

It follows GG-CNN (Morrison, Corke and Leitner, 2018). The key idea: predict a
grasp at **every pixel** in one forward pass, instead of sampling candidate
grasps and scoring each one. That makes it fast (milliseconds on a CPU).

- Encoder: three stride 2 conv blocks, 144 to 72 to 36 to 18 pixels.
- Middle: two dilated convs (dilation 2 and 4). They widen the area each output
  pixel can see, which it needs to tell whether a neighbour is in the way, without
  shrinking the map further.
- Decoder: three transposed convs back to 144, with skip connections from the
  encoder so edges stay sharp. This is the U-Net pattern.
- Head: a 1 x 1 conv gives 4 channels. Quality goes through a sigmoid (0 to 1),
  cos and sin through tanh (minus 1 to 1), width through ReLU (not negative).
- About 183,000 parameters. Small on purpose: the input is simple and there are
  only a few thousand training images.

**Likely question: "Why fully convolutional?"** It works on any image size, every
pixel gets an answer, and the same weights are shared across the image, which fits
the fact that a box looks the same wherever it sits.

## 4. Why cos 2a and sin 2a, not the angle itself

A parallel gripper is symmetric: closing at 10 degrees and at 190 degrees is the
same grasp. If you train on the raw angle, the network gets punished for saying
190 when the label is 10, even though both are right, and it learns to average
them into 100, which is wrong.

Doubling the angle maps 10 and 190 to 20 and 380, which are the same direction.
So cos(2a) and sin(2a) are identical for both, and the loss stops fighting itself.
At inference the angle is `atan2(sin2, cos2) / 2`.

This is a favourite interview question. Be ready to draw it.

## 5. The loss (`loss_fn` in `graspnet/model.py`)

- Quality: binary cross entropy on every pixel. Good pixels are only about 1% of
  the image, so they are weighted up. Without that the network learns to predict 0
  everywhere and still looks 99% accurate.
- Angle and width: squared error, but only on good pixels. There is no right
  answer for "which angle should you grasp empty table at", so those pixels are
  left out. Angle is also skipped on cylinders (the angle mask).

## 6. Training (`graspnet/train.py`, `scripts/train.py`)

- AdamW with weight decay, one cycle learning rate schedule, batch 32, 20 epochs.
- Data augmentation: random 90 degree turns and mirror flips of the whole image.
  The angle labels must turn with the image. Turning the image 90 degrees adds 180
  degrees to 2a, so cos2 and sin2 both flip sign. A mirror flips the sign of sin2
  only. Getting this wrong silently corrupts every rotated sample; there is a test
  for it in `tests/test_graspnet.py`.
- Train, validation and test scenes come from separate seed ranges (1,000,000+,
  2,000,000+, 3,000,000+), so no test scene was ever seen in training.
- Runs on a laptop CPU. `results/training.csv` has the loss per epoch.

## 7. From maps to grasps (`graspnet/infer.py`)

1. Smooth the quality map with a Gaussian (sigma 1.5 pixels). Single noisy pixels
   stop being peaks.
2. Find local maxima above 0.3, at least 6 pixels apart (`maps_to_grasps`).
3. Read angle and width at each peak, and turn the pixel into a 3D point using
   the camera intrinsics.
4. Return them best first, by quality.

`LearnedGrasps` plugs straight into the pick and place project as its
`grasp_source`, so the same robot, planner and controller run with either
detector. That is how the closed loop comparison works.

## 8. How it is judged (`graspnet/metrics.py`, `scripts/evaluate.py`)

A predicted grasp is correct when its centre is on a graspable bar (middle 60%),
its angle is within 30 degrees of across the bar, and neither open finger hits
anything. This mirrors the standard rectangle metric used on the Cornell and
Jacquard datasets (angle within 30 degrees and overlap above 25%).

Two kinds of test:

- **Offline**: unseen scenes, compare predicted grasps with ground truth. Reported
  as precision (share of proposals that are correct), coverage (share of objects
  that get at least one correct proposal) and "first grasp correct" (would the one
  grasp the robot actually tries work).
- **Closed loop**: run the whole pick and place in simulation and count objects
  that end up in the tray. This is what matters, because offline correctness and
  physical success are not the same thing. A grasp slightly off centre can still
  hold, and a "correct" grasp can still slip.

Both are run at two spacings: the training range, and a tight range where parts
nearly touch. Tight scenes are where the PCA baseline's connected components can
merge two objects into one blob.

## 9. Things I would do next, and you should be able to discuss

- Sim to real: depth dropout and edge noise in simulation, then a real camera.
- Grasp quality from physics: label grasps by actually simulating them instead of
  by geometry rules.
- 6 DoF grasps for cluttered bins (approach from the side, not only top down).
  Look up Contact-GraspNet and AnyGrasp.
- Uncertainty: the quality map is not a calibrated probability. Calibrating it
  would let the robot ask for a second look when unsure.

## 10. Questions to practise

1. Why predict per pixel instead of sampling and scoring grasps?
2. Why 2a in the angle encoding? What breaks without it?
3. Why weight positive pixels in the loss?
4. How do the angle labels change when you rotate the image 90 degrees? Mirror it?
5. What is the difference between your offline metric and closed loop success, and
   which one do you trust more?
6. Where would this fail on a real robot?
7. How did you keep test scenes out of training?
