# Microwave & Dual-Arm Humanoid Simulator (`sim.py`)

## How It Works
The scene is simulated in 3D rigid-body physics with MuJoCo (`timestep = 2 ms`, elliptic friction cones, `implicitfast` integrator) using only contact, friction, gravity, and passive spring-damper forces—no scripted transitions, rules, or kinematic attachments:
- **Microwave mechanics**: Fixed at its frame-0 table pose `(X_h, Y_h, Z_b, yaw)`, the microwave has three passive joints:
  1. **Push-button (`btn_slide`)**: Spring-return horizontal slider (`k = 45 N/m`, `b = 1.8 N·s/m`) on the lower-right panel (`contype = 8`).
  2. **Cam-coupled beveled latch (`latch_slide`)**: Horizontal spring-return catch (`k = 15 N/m`) coupled to `btn_slide` via a unilateral `<tendon>` cam limit (`btn_slide - latch_slide <= 1.2 mm`). Depressing the button pulls the catch clear of a `2 mm` pin on the inner right edge of the door.
  3. **Hinged door (`door_hinge`)**: Vertical hinge (`-0.5°` gasket closed stop to `66.2°` open stop) driven by a preloaded torsion spring (`springref = 78.5°`) and viscous damper. Once unlatched, spring torque swings the door open against the damped `66.2°` stop. When pushed back toward `0°`, the door pin rides up the `16°` beveled ramp of `mw_latch`, deflecting the catch laterally until the door reaches `<= 0.1°`, where the catch snaps behind the pin to hold the door shut.
- **Robot actuation & occlusion**: Recorded wrist trajectories `(hand, hand_rot)` and `gripper` openings (`0..1000` mapped to `0..44 mm` per jaw) drive 6-DOF impedance-actuated wrists (`kp = 5000–8500 N/m`, `400–600 N·m/rad`), 2-jaw AG-95 fingers (`contype = 9 = 1 | 8`), and upstream RealMan RM75 links. If `joints` are modified without updating `hand`, a 7-DOF Product-of-Exponentials FK fallback computes wrist poses from `joints`.
- **Rendering**: `masks.npz` comes directly from MuJoCo's Z-buffer segmentation (`record_cam`), subtracting foreground robot arm occlusions. With `--render`, visual upper-arm/linkage bodies and an interlock-driven cavity light render `camera.mp4` and a three-quarter `novel.mp4` at 10 fps.

## What Was Fitted
From `dev/1..3`, we calibrated fixed physical constants:
- **Camera & robot**: Pinhole `f = 555 px`, camera extrinsics `(CAM_W, R_C)`, left/right shoulder transforms `(R_SH_L, R_SH_R, D_SH = 58.1 mm)` with extrinsic `'xyz'` wrist Euler angles, wrist LEDs (`1.1 px` median error), fingertip offsets, and 7-DOF PoE FK (`3.6 mm` median error).
- **Microwave & hinge**: Door size (`353 × 228 × 19.5 mm`), hinge inset, window margins, button release depth, and torsion spring-damper (`omega_n = 5.68 rad/s`, `zeta = 1.86`, `springref = 78.5°`, `theta_max = 66.2°`, `< 0.8°` opening RMSE).
- **Frame-0 pose**: At runtime, `fit_initial_pose` fits `(X_h, Y_h, Z_b, yaw)` (plus `theta_0` if starting open) solely to `IN/first.png` and `IN/mask_door.png` via silhouette XOR, the LED `'0'` display centroid, and the lid-door seam slope.

## What Is Wrong With It
1. **Button release timing in `dev/2`**: Monocular frame-0 pose depth uncertainty (`~3–4 mm`) and modeling the rocker button as a pure slider (ignoring tilt stiffness near the bottom bezel) cause `dev/2` to unlatch `~0.25 s` early (`4.3 px` mean error vs. `2.9 px` on `dev/1`, `4.1 px` on `dev/3`, overall `skill = 0.902`).
2. **Fixed cabinet base**: The microwave body does not slide on the table under extreme synthetic impacts.
3. **Simplified geometry**: Primitive arm/finger shapes leave `~2 px` occlusion-edge residuals during door closing, and `--render` uses procedural materials rather than textured meshes.
