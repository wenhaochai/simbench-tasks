# SO-100 cube throw simulator: notes

**How it works.** `sim.py` builds a MuJoCo scene (timestep 0.25 ms) with the table, the SO-100 arm, the red cube
and, if `first.png` shows one, the black cube. It runs the recorded motion once, from the first frame to the last.
Then it draws the red cube from the calibrated camera with a numpy z-buffer, so the arm and the black cube can hide
it. The visible-cube pixels give the mask for each frame. The renders use the same rasteriser: flat-shaded boxes
and soft shadows from one light. `camera.mp4` draws over `first.png` after removing the arm and the cube.
`novel.mp4` uses a camera in front of the arm and to its right.

**Robot.** The chain is the public SO-100 model: base pan, shoulder, elbow, wrist pitch, wrist roll and the moving
jaw. Link lengths are 0.116, 0.135 and 0.160 m. It reproduces the given `hand` points to 1e-6 m. The recorded
joint angles, smoothed with PCHIP interpolation, drive the arm joints. Each step sets their position and velocity.
The arm joints have a large armature, so the cube cannot push the arm. The moving jaw is not set kinematically. A
torque-limited position servo (20 Nm/rad, limit 0.4 Nm) drives it toward the recorded gripper value. The arm acts
on the cube only through MuJoCo contacts with the box-shaped jaws and gripper body (friction 0.35). Nothing
attaches the cube to the gripper. The grasp holds because the servo squeezes the cube and friction carries its
weight. The cube is let go when the recorded gripper value makes the servo open the jaw.

**What was fitted to the dev videos**
- **Camera intrinsics and pose.** I clicked the fixed-jaw tip by hand in 16 frames and matched it to its forward
  kinematics position. I also matched cube silhouettes, resting on the table and held at grasp time.
  Result: f ≈ 520 px (only loosely constrained, 480–600), camera at (-0.41, -0.35, 0.12) m.
- **Joint offsets:** (-0.5°, 0.5°, 2.6°, -1.2°).
- **Sizes and timing:** red cube edge 2.98 cm, table at z = 0, and the video lags the joint data by 1 frame.
- **Jaw geometry:** jaw angle = gripper reading in degrees. The tips are 3 cm apart at reading 17.5, while the
  reading during a hold is 16.1, so the servo squeezes the cube.
- **Start state,** computed at run time from `first.png` and `mask_cube.png`:
  - red cube (x, y, yaw) from a silhouette fit;
  - black cube from a dark blob, then a fit of position, yaw and size (about 2 cm).
- **Cube–table contact:** μ = 0.16 and a bouncy normal contact (solref 4 ms, damping ratio 0.13), because the
  real cube hops and tumbles after landing.
- **Jaw torque limit (0.4 Nm):** chosen by a dev sweep together with μ. Because these two were tuned on the dev
  cases, the dev score is optimistic.

**What is wrong / limitations**
- The landing is chaotic. The real cube hops, tumbles and veers sideways, in a different direction in each throw.
  The bouncy contact gives that kind of motion, but the outcome is very sensitive. With timing shifts of 0.1–0.3
  frame, the dev skill ranges from about 0.65 to 0.78. A damped sliding cube is more repeatable but scores worse
  (about 0.62) and looks wrong.
- Final positions are off by 1–6 cm. In dev video 1 the real cube passes just behind the black cube, while the
  simulated cube hits the black cube's front face and stops (about 20 px mean error there).
- There is no lens-distortion model, and f is uncertain by about ±10 %.
- The robot is made of boxes. Only the jaws and the gripper body collide with the cube; the rest of the arm is
  visual only and can pass through the table.
- The release depends on the simple servo model. There is no gripper latency or backlash model.
- Dev `score.py` skill with the submitted settings: 0.725 (mean errors 20.4 / 7.6 / 3.2 px). Grasp and carry are
  accurate to 1–5 px; almost all of the error comes after the release.
