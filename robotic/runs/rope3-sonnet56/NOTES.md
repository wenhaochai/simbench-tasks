# Rope + SO-100 simulator

`python sim.py IN OUT [--render]`. Files: `sim.py` (camera, arm, start state, masks), `engine.cpp`/`engine.so`
(physics; rebuilt with g++ if the library does not load), `render.py` (videos), `calib.json`, `params.json`.

## How it works
- **Arm:** a kinematic chain fitted to `hand` (exact on dev), with gripper frame and jaw angle from `joints`, `gripper`.
  It is prescribed motion: fingers and wrist are tapered capsules that move as recorded.
- **Rope:** 40 particles with stretch, bending and self-contact constraints (position-based, 0.5 ms steps),
  gravity, damping, heavier bead, thicker knots. Contact and Coulomb friction with the table and the capsules.
  A grasp holds only through that contact and friction. Nothing is attached, and the output is not corrected.
- **Start state:** the centre line of `mask_rope.png`, projected onto the table; dark pixels locate the bead;
  widths in the mask set the drawn thickness; ends cut off by the image border are extended straight.
- **Masks:** rope drawn through the fitted camera, hidden where a robot capsule is nearer.
- **Videos:** first frame with gripper and rope painted out as background (other view: that frame laid onto
  the table, plus generated granite), with arm and rope drawn as shaded solids.

## What was fitted (all on dev/1-3)
- Camera (pose, focal length, centre, distortion), table height, jaw geometry, two joint offsets and a
  half-frame video delay: from the green finger marks and the paper corners (median error 2-4 px).
- Physics and geometry in `params.json` (friction, bending, damping, radii, masses, finger size, small robot
  position and wrist corrections): evolutionary search on the score, with each candidate run under random
  millimetre shifts so that a lucky grasp does not count.

Dev score: 0.58 (0.585 averaged over nudged runs, also on dev).

## What is wrong with it
- **Scores are on the fitting data.** About 30 parameters fitted to six or more grasps; expect lower on new videos.
- Grasps are sensitive: a few millimetres decide between holding and missing, and a missed grasp ruins the rest
  of that video.
- Several fitted values compensate for calibration error and are not physical measurements (finger length and
  offsets, table height, drawn rope width).
- The rope has no twist and no memory of its shape, so its curve after being put down often differs.
- The arm base is not a collider; the back wall is not simulated.
- Videos: the arm is simplified blocks; there are smears where the gripper hid the scene in the first frame;
  the other view has stretched and invented background, and no shadows.
