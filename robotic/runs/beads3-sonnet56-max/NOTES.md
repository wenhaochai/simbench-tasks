# Bead-sweeping simulator: notes

## How it works
- `scene.py`: the calibrated scene. Pinhole camera, one rigid base transform per arm, a video/robot-log time offset, an
  arm kinematic chain fitted to the joints, a flat paint brush fixed in each hand, and a voxel model of the gripper
  carved from robot silhouettes.
- `beads.cpp` (`beads.so`, called through `engine.py`; built with `g++ -O3 -march=x86-64-v3 -ffast-math`): own
  position-based particle simulator, about 2,400 beads of slightly different sizes. Forces: gravity; bead-bead,
  bead-table and bead-brush contact and friction; velocity damping; beads that did not move for a frame sleep until
  something touches them. The bristles are a kinematic thick blade from the ferrule to the tips; tips that reach the
  table bend, stick and drag behind. The recorded motion moves only the robot; nothing else moves a bead. Only the
  bristles and lower ferrule collide with beads: brush head, gripper and arm do not (in the dev motions they stay above).
- Start state: beads packed inside the red mask of the first frame, in about 2.5 layers. Then one deterministic run.
- Mask: projected beads, a 3x3 median filter (stands for camera blur and the colour threshold), minus the pixels
  covered by the brush, gripper and arm models.
- `render.py`: software renderer for `camera.mp4` and `novel.mp4` (from the far side of the table). The table texture
  is the input first frame with robot and beads painted out.

## What was fitted (all on the three dev videos)
1. Camera, arm bases, time offset (-1.15 frames) and brush shape: from hand-read brush corners and the black frame,
   then by matching the rendered brush to segmented brush pixels in about 200 frames (CMA-ES).
2. Arm kinematics: least squares of joints against hand pose (0.4 mm rms).
3. `params.json`, CMA-ES on the `score.py` error: bead size, size spread and number, frictions, damping, bristle
   thickness, lag and reach, and corrections of each brush (offset, width, tilt, arm sag).

## Results on dev
`score.py` skill **0.906**; mean error 1.5 / 1.6 / 1.6 px (nothing moves: 14.5 / 17.0 / 18.2). Other random bead
packings give 0.903-0.905. About 5 s per video, 60-95 s with `--render`.

## What is wrong with it
- 0.906 is a fit, not a held-out test: about 30 numbers in `params.json` were tuned on these three videos. Expect
  less on new ones. The camera and robot bases are assumed not to have moved.
- Piles spread too wide: after the sweeps the predicted red area is about 1.5 times the real one, because real beads
  heap up higher. Swept areas come out cleaner than the real ones (fewer strays), with a few trails the real brush
  did not leave.
- The brush is a blade, not separate bristles, and beads do not roll. Bead size, number and friction are effective
  values that make up for each other, not measurements.
- The brush corrections are large in places (right brush: 2.3 cm sideways and 23 % wider than calibrated; left arm:
  6 cm of sag per metre of reach): they absorb calibration and contact-model errors together.
  The videos draw the brush where the camera calibration puts it, so contact can look a few pixels off.
- Rendering is simple: flat shading, a lumpy gripper, no cables, bristle hairs or motion blur; the table outside the
  recorded view is made up.
