# Pea scooping simulator – notes

## How it works
* **Physics**: my own soft-sphere DEM (`dem.c`, called through ctypes from `engine.py`; recompiled into a
  temp dir if `dem.so` cannot be loaded). Peas are spheres (r = 5 mm ±10 %, ρ = 1350 kg/m³) with a linear
  spring–dashpot normal force, a Cundall–Strack tangential spring capped by Coulomb friction (static/kinetic),
  and gravity. Semi-implicit Euler, dt = 0.5 ms, cell grid; resting particles go to sleep and are
  woken by nearby motion. Static geometry (table, box floor/walls, tray walls, floor and lip) is
  thick triangles with their own friction. The scoop is a kinematic body (3 thick triangles: a tetrahedral corner
  scoop) whose pose is set every sub-step from forward kinematics of the recorded joint angles
  (PCHIP-interpolated). Peas only move through contact, friction and gravity: there is no attaching,
  no scripted transfer and no correction; whatever stays in the scoop is carried by contact forces.
* **Start state**: the box is filled with a settled packing up to a fitted surface height. Peas seen in the tray in the first frame are added there. The tray pose (x, y, yaw) is fitted per video
  to `region.png` and the first frame. Peas inside the scoop's starting volume are removed. Then the scene settles for ≤1.5 s.
* **Masks**: every frame the spheres are drawn with a z-buffer through the fitted camera, as discs at 0.8× radius (real peas are smaller
  than the 5 mm spheres). Box/tray walls, the scoop, the gripper, the handle, the flat back of the scoop (rim to gripper) and a rough model of the arm hide peas.
  The result is ANDed with `region.png`.
  **Scale**: the mass of the spheres inside the tray volume.
* **Render**: `camera.mp4` is the first frame with the robot removed (inpainted). The box interior is
  replaced by a shadowed pea bed, then the simulated peas, scoop and a simple robot are drawn on top. `novel.mp4` is a fully
  synthetic side view of the table, box, tray, robot and peas.

## What was fitted (on the dev videos)
* Forward kinematics: product of exponentials fitted to `joints → hand` (residual ~1e-16). The axis of the last joint is assumed to be
  hand-x.
* Camera: look-at pinhole + 2 radial terms. Scoop geometry (corner points in the hand frame): least squares on
  points I clicked by hand in many frames (scoop tip, rim corners, gripper).
* Box rim/floor and table height from the camera geometry. Tray shape (size, lip, floor) from the region masks and the empty-tray pixels.
* Material: friction (pea–pea 0.6, scoop 0.15, tray floor 0.1, box/table 0.3), restitution, packing fraction and box
  fill height were tuned on dev mask skill and on the tray mass after the first pour (sim 146/175/179 g vs real 145/189/193 g).
  The mask disc size and the occluders were tuned on dev skill too.

## Dev results (`score.py` on /task/dev)
skill 0.988 (mean error 0.6 / 0.6 / 0.7 px, 51–53 px if nothing moves). Runtime is about 35 s per video without render
and about 57 s with render (one thread). Scale MAE is 19 / 23 / 55 g.

## What's wrong / limitations
* The **second pour** gives too little. At the shallower tilt of the second pour, the sim's scoop pocket keeps almost
  everything, while the real scoop gives up 20–95 g more. Final tray mass is low (v1 155/201 g, v2 175/209 g, v3 201/300 g). Probably
  the shape of the scoop is wrong: the inner apex can't be seen, and the real scoop seems to have a hood toward the handle. The flat,
  interlocking split peas are not modelled either. Adding cohesion made the first pour too large and did not fix the second.
* The scoop is rigidly fixed to the hand and is a simplified shape, so the box masks around the scoop are off by a few pixels while it digs.
* Spheres are bigger than real peas (5 mm radius for speed), so the pile texture and the mask edges are coarser.
* The arm and gripper visuals are simple boxes and cylinders. Inpainting of the background around the robot's starting pose is blurry.
