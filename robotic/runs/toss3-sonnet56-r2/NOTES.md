# SO-100 cube throw simulator

## How it works
- **Arm** (`model.py`): a 5-joint chain fitted to `(joints, hand)` of the dev data (residual < 0.05 mm).
- **Camera**: pinhole pose and focal length fitted to hand-marked finger tips and the red cube's silhouettes
  (tip error a few px, start-pose IoU 0.96).
- **Start** (`start.py`): the red cube (29.7 mm) is placed on the table by matching its silhouette to
  `mask_cube.png` (x, y, yaw). The black cube (19 mm) is found as a dark blob in `first.png`.
- **Physics** (`physics.py`): MuJoCo, 1 ms steps. Table and two free cubes. The gripper (convex parts traced
  from the video) is set to the recorded pose and velocity every step. The moving jaw is a torque-limited
  position servo towards the recorded opening, so the squeeze on the cube is bounded. The cube is moved only
  by contact, friction and gravity; one run, nothing attached or corrected.
- **Masks and video** (`render.py`, `video.py`): own ray caster (no OpenGL); robot and black cube occlude the
  red cube. The background is the first frame with robot and cubes painted out.

## What was fitted
- Geometry: camera, table height, cube sizes, jaw outlines, jaw angle per gripper unit.
- By random search (CEM) against the three dev masks, with jittered start poses (`params.json`): frictions,
  contact softness, masses, servo stiffness, torque and preload, delays between video and recording, and
  millimetre corrections of jaw position, jaw scale and cube start.

## Dev result
Skill 0.87 (mean error 10.6 / 2.9 / 1.5 px for dev 1 / 2 / 3). With the start poses jittered by about 1 mm it
averaged about 0.85. This is measured on the fitted videos, so it says little about new ones.

## What is wrong
- **Overfitted**: about 25 parameters on 3 videos. Expect clearly worse results than on dev.
- Dev 1 has the largest error: it ends in a collision with the black cube, and the late frames are off.
- Some fitted values absorb model errors (soft contacts, jaw scale, table friction) and are not measurements.
- **The throw and landing are sensitive**: a millimetre or a few ms can change the bounce and final resting
  place. A tight grasp can also fail and knock the cube away, which spoils the whole episode.
- Only the gripper collides; the arm links and wrist pass through objects.
- No lens distortion or motion blur. The rendered robot is a simplified model, the cable is cosmetic, the
  painted-out background can show faint smears, and the novel view's scenery is flat textures.
- The black cube detector assumes the dev scene (dark cube on the table, lower half of the image).
