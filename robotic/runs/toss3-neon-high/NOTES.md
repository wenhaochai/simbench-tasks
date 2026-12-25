# SO-100 Cube-Throwing Simulator Notes

## How the simulator works
`sim.py` runs a single continuous rigid-body MuJoCo simulation (`dt = 0.0005 s`, `implicitfast` integrator, elliptic Coulomb friction cone) from `t[0]` to `t[-1]`.

1. **Start state fitting (frame 0 only)**:
   - The red cube's initial `(x, y, yaw)` on the calibrated table plane `z = Z_TABLE` is fitted to `mask_cube.png` by multi-start Nelder-Mead IoU optimization (0.975–0.981 IoU on `dev/1..3`).
   - An optional black obstacle cube is detected in `first.png` by masking out the frame-0 robot silhouette and red cube, extracting any solid dark component resting on the table, expanding to its lit top face, and verifying a 3D cube fit (`IoU >= 0.65`).
2. **Physics-only actuation and contact**:
   - The SO-100 arm kinematics match the public model (`hand` error `2.2 um` across all 799 dev frames). Recorded `joints` and `gripper` are linearly interpolated (with a constant camera-sync latency `tau_cam`) as position targets for joint PD actuators; `robot.npz` drives only robot joints.
   - Grasping, lifting, release, bouncing, sliding, and red/black cube collisions arise solely from MuJoCo contact, friction, and gravity. The moving jaw pad is angled so that the two gripping faces become parallel near the closed-on-cube angle (`gripper ~ 16.1`), holding the cube purely via actuator compliance and pad friction, and releasing naturally as the gripper opens.
3. **Rendering**:
   - Without `--render`, `masks.npz` is produced by a perspective-correct `1/z` triangle z-buffer rasterizer (`~0.993` IoU vs. MuJoCo segmentation, `< 2 s` per video on 1 CPU thread).
   - With `--render`, the exact same physics run renders `camera.mp4` (calibrated camera viewpoint) and `novel.mp4` (elevated 3/4 viewpoint) via MuJoCo EGL/OSMesa at 30 fps (`~25–35 s` per video).

## What was fitted
- **Camera, table, and object geometry** (jointly calibrated on `dev/1..3` robot keypoints and resting cube silhouettes, mean 6-cube IoU `0.960`): pinhole focal length (`574.25 px`), camera pose, small robot-base tilt (`-1.48, -0.20 deg`), table height (`+4.13 mm`), red cube size (`29.39 mm`), and black cube size (`19.66 mm`).
- **Physical and actuator parameters** (fitted on `dev/1..3` in the numerically smooth, non-chaotic contact regime `table_tc >= 4 ms`, `table_dr >= 0.30` to avoid chaotic corner-bounce overfitting): camera latency `tau_cam = 38.1 ms`, table sliding/torsional friction (`mu_table = 0.109`, `spin_fric = 0.0069`), table contact compliance/damping (`solref = 0.0068 0.430`), jaw pad friction (`mu_jaw = 2.24`), jaw pad geometry/angle scale (`z_fixed_inner`, `gap_par`, `jaw_y_bot`, `sg_deg`), and gripper PD gains (`kp_grip = 24.3`, `kv_grip = 0.135`). On `dev/1..3`, this achieves `score.py` skill `0.718` (`dev/1`: `23.2 px`, `dev/2`: `7.3 px`, `dev/3`: `1.7 px`) with low perturbation sensitivity (`±0.7 px` std across `±1.5 mm`, `±3 deg`, `±5%` friction perturbations).

## What is wrong with it / known limitations
- **Corner-bounce sensitivity (`dev/1`)**: Rigid cubes have sharp corners; a `1–2 deg` orientation difference at release or first table impact can change which corner strikes first and deflect the lateral bounce by several centimeters. In `dev/1`, this causes the simulated cube to veer slightly closer to the camera than the real cube (which deflects behind the black cube). Real 3D-printed PLA cubes also have slightly rounded edges/corners not modeled by ideal MuJoCo boxes.
- **Gripper mechanics**: Real SO-100 jaws have toothed/compliant PLA fingers and servo backlash/current limits, approximated here by flat high-friction box pads and a linear PD actuator.
- **Visual simplification**: The rendered SO-100 arm and tabletop texture are procedural primitive approximations rather than CAD meshes and real lighting/camera lens distortion.
- **Black cube mass/friction**: Because the black cube never noticeably moved in `dev/1..3`, its mass (`0.15 kg`) and friction are conservative estimates rather than directly identified from motion.
