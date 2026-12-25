# Cube-throw simulator

## How it works
1. **Start state** (`vision.py`): the red cube's pose (x, y, yaw, resting on the table) is fitted to the outline in
   `mask_cube.png`; the black cube is found by colour in `first.png` and fitted the same way (absent = not simulated).
2. **Robot** (`scene.py`): a kinematic chain that reproduces `robot.npz` `hand` to < 0.1 µm. Joints are spline
   interpolated; video frame k shows the arm at about recorded index k − 1.05 (fitted).
3. **Physics** (`physics.py`, MuJoCo, 24 steps per frame): table plane, two free cubes, and the two jaws as box
   colliders. Only the robot is prescribed: the gripper's pose and velocity follow the joints; the moving jaw is a
   torque-limited position servo commanded from the recorded jaw angle. Grip, slip and release come out of contact and
   friction. The cubes move by MuJoCo forces only. One run from the first frame to the last.
4. **Masks** (`raycast.py`, `masks.py`): per-pixel ray casting of the simulated cube against the modelled gripper, arm
   and black cube gives the visible silhouette.
5. **Render** (`render.py`): camera view = objects, soft shadows and table reflections over a clean plate made from
   `first.png` (hidden table dots are repainted); novel view = table and wall rebuilt in 3D from that plate.

## What was fitted (offline, on the three dev videos)
- Camera (pose, focal length 609 px, centre, one distortion term), table height (−5 mm), cube edges (30.4 mm red,
  19.3 mm black), jaw pivot and angle per gripper unit: from clicked gripper landmarks and resting cube outlines.
  Jaw and arm shapes and the table-dot positions: traced from dev frames.
- About 35 contact, servo, timing and finger-geometry values: CMA-ES on a silhouette error of the three videos, with
  fresh random start-pose and timing jitter in every generation so lucky solutions are not preferred.

## How good to expect it to be (`score.py` skill)
- Dev, as submitted: **0.80** (mean error 15.3, 4.2, 3.4 px).
- Random jitter of the start pose (1 mm, 2°) and timing (0.1 frame): 0.80 on average (0.75–0.81), so the dev result
  does not hang on a lucky start.
- Also nudging gripper calibration (1 mm), jaw angle, friction and cube size: **0.62** on average (0.42–0.80).
  All of this is on the throws used for fitting; on new throws I expect about the lower figure, possibly worse.

## What is wrong with it
- Throw 1: the cube tumbles after landing but stops about 5 cm short of the real one.
- Some fitted values sit at the limit of the search range (table friction 0.1, rolling friction, edge bevel 4.5 mm,
  inertia 0.8). They stand in for effects that are not modelled (finger and servo compliance, backlash, soft edges)
  and are not material constants.
- The arm is infinitely stiff: a changed motion that drives the gripper down onto a cube can shoot it off metres away.
- Clearance at the fingers is tight: a few mm of start error can make a finger clip the cube on approach.
- Fingers are boxes, arm links do not collide, motion blur is not modelled. The rendered arm and wires are flat
  shaded approximations, and the background behind the arm's first position is a smooth guess.
