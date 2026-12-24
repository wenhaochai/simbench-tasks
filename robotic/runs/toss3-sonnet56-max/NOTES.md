# Simulator of the SO-100 cube throw

Run: `python sim.py IN OUT [--render]`. Files: `model.py` (kinematics, geometry, MuJoCo scene), `perceive.py`
(start state), `render.py` (masks), `video.py` (videos), `params.json` (8 sets of fitted physics values).

## How it works
- **Start state:** red cube (x, y, yaw on the table) fitted to `mask_cube.png`; black cube found as a dark
  blob in `first.png` and fitted the same way (left out if not found).
- **Robot:** forearm, wrist and gripper follow the recorded joints kinematically (pose and velocity set every
  1 ms). The moving jaw is a hinge driven by a torque-limited servo towards the recorded gripper angle plus a
  fixed closing margin and time shift. Only contact, friction and gravity move the cubes: nothing is attached,
  switched or corrected, and the recorded gripper value is used only as the servo target.
- **Which run is shown:** 64 complete runs (8 parameter sets x 8 small changes of start pose, gripper timing,
  grip margin and table friction). The output is **one of them, unchanged**: the medoid, the run whose cube
  path is closest to all the others. Runs are compared only with each other; no recording enters the choice.
- **Masks:** a ray caster draws the cube, hidden where robot parts or the black cube are in front.
- **Videos:** `camera.mp4` draws robot and cubes over a background made from `first.png` (robot and cubes
  painted out); `novel.mp4` projects that background onto a table and a wall plane seen from another side.

## What was fitted (dev 1-3)
- Arm kinematics (joints -> `hand`, exact), camera, a 39 ms offset between robot log and video, cube sizes (red
  31 mm, black 20 mm), table height, jaw hinge: from points marked on the gripper and from cube silhouettes.
- Jaw and link outlines: traced in the videos, widths estimated.
- Physics: friction, contact stiffness and damping, grip margin and delay, cube mass and inertia, finger-tip
  shape, joint-log interpolation; searched by CMA-ES against the true masks with `score.py`'s error.

## Results on dev
- Mean error 12.7 / 5.3 / 4.0 px (nothing moved: 40 / 32 / 37), **skill 0.80** (0.79-0.82 over random seeds).
  Before release the error is 1-2 px, after it 11-33 px. About 10 s per video, 40-50 s with `--render`.
- A single set tuned on dev scored 0.84. But with the sets chosen on two videos and scored on the third, one set
  gave 0.48-0.54 and eight sets 0.73-0.75, so eight are used.

## What is wrong with it
- **Expect worse than 0.80 on new videos.** Even the 0.73-0.75 is optimistic: the search that proposed
  the candidate sets had seen all three videos.
- **The data do not pin the physics down.** Good sets differ widely (cube mass 12-29 g, jaw friction 0.7-1.3,
  table friction 0.13-0.25). Several values are effective ones, not measurements.
- **The throw is very sensitive.** A few ms in release time or 1-2 mm in start pose can move the landing point
  by centimetres. In dev video 1 the red cube ends on the other side of the black cube.
- Jaws are simple convex pieces; arm flex, backlash, motion blur and air drag are not modelled.
- The rendered robot is a simplified shape; its base and upper arm are never seen by the camera and are guesses.
