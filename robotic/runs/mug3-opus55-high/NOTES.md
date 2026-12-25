# Mug-tree simulator — notes

**What it is.** `sim.py` builds a MuJoCo scene (UR5 + parallel gripper, a free rigid mug, a static wooden mug tree, the table),
replays the recorded robot motion and renders the mug silhouette through a calibrated camera with a small numpy z-buffer
rasterizer (`raster.py`, no GPU needed; the robot and tree occlude the mug). The arm is kinematic: each 1 ms substep the 6
joints are set to a cubic-spline interpolation of `joints` (position and velocity), so contacts see the true robot velocity.
The two fingers are slide joints driven by force-limited position servos (kp 2e4 N/m, 40 N) that track the recorded opening
`gripper`; the finger pair sits on a soft 2-axis hinge at the pinch point (0.5 N·m/rad), a lumped model of the compliant
fin-ray fingers. Whether the mug is lifted, hooked or dropped is decided only by contact and friction (elliptic cones,
condim 6). Nothing attaches the mug to the gripper or the tree, and its path is never corrected. The mask is one single run.

**Start state (fitted to the first frame, every run).** Mug: upright on the table; x, y, yaw fitted to `mask_mug.png` by
silhouette chamfer. Tree: x, y, yaw fitted to the wood-coloured pixels of `first.png` (the tree moves between recordings).

**Fitted offline on the three dev videos (stored in `params.json`).**
- Camera (f, rotation, translation, k1, principal point): joint fit of mug silhouettes in the first frame and during the
  carry (mug assumed rigid to the flange there), plus a weak term on the arm silhouette (background subtraction).
- Mug geometry: tapered cylinder (R 4.2/4.3 cm, H 8 cm, 3 mm wall) with a box-loop handle, from the same fit.
  Collision: 20 wall boxes + bottom cylinder + 3 handle boxes. Table height; finger wedges (roughly, from the orange fingers).
- Mug tree: base, pole, 4 dowels from the silhouettes in the 3 first frames. The dowel the mug hangs on was refined so that its
  image matches and the simulated mug hooks and comes to rest like in the videos, picked in the middle of the working range.
- Friction: fingers 1.0, table 0.5, mug–dowel 0.05 sliding (the mug slides down the dowel to the pole as in the videos) with
  rolling friction 0.014 (damps the swing after release). Finger hinge stiffness 0.5 N·m/rad.
- Robustness check: with start poses perturbed (σ 2 mm, 1° tree; 2 mm, 3° mug), 48/48 runs hooked.

**Dev result** (`score.py`): mean error 1.8 / 2.3 / 1.8 px vs 53.7 / 41.4 / 50.7 px for a static mug, skill ≈ 0.96
(≈0.958 averaged over perturbed start poses). Runtime ≈ 7 s for masks, ≈ 35 s with `--render`.

**What is wrong / limits.**
- Grasp: the real soft fingers let the mug twist and slip while closing. The rigid finger faces line the rim up with the
  fingers, so in the simulated grasp the mug is turned 7–19° about its axis and ~5–10 mm off. That is ≈4–5 px of error during
  the carry, the largest error left. Stiffness, friction, finger size and offsets did not fix it in a consistent way.
- Release: the real mug stays upright ~0.2 s after the fingers open (the soft fingers keep touching it); the simulated mug
  swings at once, so there are 2–3 frames of 10–15 px error.
- Hooking the handle over the dowel is a knife-edge in reality as well. Large changes in the approach can make the mug miss
  the hook and fall, which is physically plausible. The dowel geometry was tuned to the dev outcome, so it is not an
  independent measurement.
- The handle is a simple box loop (the real one is a ribbed D-loop); the mug–dowel friction is lower than physical.
- Arm visual = cylinders (only its silhouette matters). `camera.mp4` puts the shaded robot and mug over the first frame
  with the mug inpainted out (no shadows); `novel.mp4` is a fully synthetic render from another viewpoint with simple shadows.
