# Box pick-up simulator

`python sim.py IN OUT [--render]` (numpy, scipy, opencv, mujoco, imageio-ffmpeg; CPU only, no GL)

## How it works
- **Robot.** xArm7 from its public joint offsets (reproduces the recorded flange pose; base at z = 0.12 m) and the
  LEAP right hand from its public URDF chain. `robot.npz` drives these bodies and nothing else.
- **Start.** Box pose (x, y, yaw, resting face) is fitted to `mask_box.png` through the calibrated camera.
- **Physics** (`physics.py`, MuJoCo, 2 ms). The hand follows the recorded flange pose through a stiff but finite
  spring-damper (arm and mount give under load). Each finger joint is a torque-limited position servo aimed at the
  recorded angle plus an offset that grows with how closed the finger is, plus two constant trims (finger base 0.11 rad,
  one thumb joint 0.2 rad): the log holds *measured* angles, and a servo pushing on something stops short of its
  unrecorded command. The box is a free rigid body; only contact, friction and gravity act on it. Nothing is attached,
  switched or corrected. One run from first frame to last.
- **Masks** (`render.py`). Ray casting of the simulated box, with the robot's shapes in front.
- **Video** (`video.py`). Same ray caster. Table, curtain and box textures come from `first.png` (robot and box painted
  out). `novel.mp4` looks from about 60 degrees round, with table and curtain reprojected.

## What was fitted (all on the three dev videos)
- Camera (pinhole + one radial term), table height, box size 15.6 x 9.7 x 10.1 cm, hand mounting, fingertip and thumb
  geometry: from hand-picked points and box silhouettes (IoU 0.97-0.98, points about 3 px).
- The video lags the log by about 0.1 s.
- Box mass, friction, contact softness, wrist stiffness, servo gain and torque limit, closing offsets and small changes
  to the hand's collision shapes and box size: CMA-ES on a copy of the score, then the candidate that held up best
  under small errors of start pose, lag and hand mounting.
- Dev result: skill 0.774 (mean error 8.7, 4.6, 3.7 px). With those small errors added: about 0.75, worst of 8 runs
  0.72. These are training videos, so this says little about new ones.

## What is wrong
- The physics is tuned to three trajectories; expect a clearly lower score on new ones. Grasp success is sensitive: a
  few mm of start pose or hand geometry can decide whether the box is picked up and how it lands.
- Several fitted values make up for geometry errors and are not measurements (wrist stiffness, closing offsets, hand
  shift of about 1.5 cm, box 3 % smaller, friction). The thumb's link frames were fitted, not taken from the URDF.
- The simulated hand gives more than a real arm would: typically 1 mm, at times 2 cm and 15 degrees under load.
- Landing is the least reliable part. In dev videos 2 and 3 the real box ends standing on end; the simulated one ends
  lying flat near the right place.
- Robot and box are plain boxes and cylinders; cables and the wrist camera mount are missing. In the first ~0.8 s the
  arm log does not match the video (the real arm is already at home); the log is followed as given.
- The new viewpoint has a flat reprojected background: what the real camera never saw is filled, repeated or dark.
