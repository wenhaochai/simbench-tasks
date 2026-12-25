# Simulator Notes — Two-Arm YAM Towel Folding

## How It Works
`sim.py` runs a single-threaded MuJoCo 4.2.0 physics simulation (`integrator="discrete"`, `timestep=0.002 s`, `iterations=30`, `impratio=10`) with two articulated 6-DOF + parallel-jaw YAM robot arms interacting with a deformable 2D elastic-shell towel (`<flexcomp type="direct" dim="2">`) on a rigid table plane (`z = 0`).

- **Initialization**: On frame 0, `IN/mask_towel.png` is used to extract subpixel lines for the four towel edges, intersect them into a quadrilateral, and backproject the corners onto `z = towel_radius + 0.0005` using the calibrated camera. A `17×13` triangle mesh is bilinearly interpolated inside that quad. For `--render`, `IN/first.png` is perspective-warped onto the mesh UV texture.
- **Physics & Rules**: The towel moves solely through gravity (`-9.81 m/s²`), MuJoCo `elastic2d="both"` shell membrane and bending elasticity, self-collision (`selfcollide="auto"`), and Coulomb friction against the table and gripper jaw pads. `IN/robot.npz` drives only the position-actuator targets of the arms (6 hinge joints and 2 linear jaw-slide joints per arm, interpolated linearly between 10 Hz frames). Grasps hold purely through jaw clamping force (`22 N` max per jaw) and contact friction (`μ_jaw = 3.0`, `priority=2`). Arm bodies use `gravcomp="1"` and high joint PD gains (`kp=2500`, `forcerange=±150 Nm`) so they track the recorded joint angles without sagging under gravity.
- **Outputs**: `OUT/masks.npz` (`towel`, bool `(len(t), 480, 640)`) is rendered via MuJoCo segmentation from the calibrated camera, naturally capturing occlusion by the robot arms. With `--render`, `OUT/camera.mp4` and an elevated 3/4 side view `OUT/novel.mp4` are written at 10 fps.

## What Was Fitted (on `dev/1..3`)
1. **YAM Forward Kinematics**: Recovered to machine precision (`5.5e-13 mm` max error against `hand_left`/`hand_right`): shoulder `(0.020, 0, 0.104)`, upper arm `(-0.264, 0, 0)`, forearm `(0.245, 0, 0.060)`, wrist pitch→yaw `(0.074, 0, 0)`, wrist yaw→TCP `(0.170, 0, 0)`, with joint axes `+z, +y, -y, -y, -z, -x` (roll sign verified visually against wrist cameras and jaws).
2. **Camera & Base Poses**: Fitted jointly against background-subtracted robot arm silhouettes across 25 frames of `dev/1..3` plus towel rectangle orthogonality: `fx = fy = 430.85`, `(cx, cy) = (320, 240)`, `cam_pos = (-0.031, -0.004, 0.539) m`, `(pitch, yaw, roll) = (34.0°, 2.0°, 0.95°)`, `left_base = (-0.001, 0.277, 0.0125) m`, `right_base = (0.000, -0.274, 0.0125) m`.
3. **Material & Contact Parameters**: Tuned via full-video `score.py` sweeps across `dev/1..3`: `towel_mass = 0.11 kg`, `towel_radius = 0.006 m`, `towel_thickness = 0.0012 m`, `towel_young = 2.2e5 Pa`, `towel_poisson = 0.30`, `towel_damping = 0.08`, `mu_table = 0.45`, `mu_towel = 0.70`, `mu_jaw = 3.0`, `jaw_force = 22 N`, `jaw_x_off = +0.010 m`, `z_base = 0.0125 m` (placed at the center of the `0.012–0.013 m` high-skill basin).

## Validation on `dev/` (1 CPU thread)
| Case | Mean err (px) | Static err (px) | Final err (px) | Final IoU | Time (no render / render) |
|------|--------------|----------------|---------------|----------|---------------------------|
| `dev/1` | 2.4 | 14.4 | 6.2 | 0.769 | 39.3s / 60.4s |
| `dev/2` | 1.9 | 11.5 | 4.1 | 0.793 | 38.0s / 57.7s |
| `dev/3` | 1.1 | 9.9 | 2.7 | 0.898 | 45.4s / 68.0s |

Overall `score.py` skill: **0.850** (identical masks with and without `--render`). Counterfactual check forcing both grippers open on `dev/1` keeps the towel flat (`IoU(f0, fend) = 0.933`).

## Known Limitations
- The fitted camera still shows minor perspective asymmetry on the flat towel corners (~2–3°), and the arm geometry omits the flexible black cables and exact curved shrouds, slightly affecting occlusion masks when the wrist crosses the towel.
- Because the towel is modeled as a `17×13` quad-warped mesh with isotropic elasticity and uniform thickness, it cannot capture small-scale waffle creases, initial wrinkles, or anisotropic weave stiffness; in `dev/1` and `dev/2` the folded corner slightly overshoots or lags the real hem by ~4–6 px after the mid-air drop.
- Contact-based pinching of a thin cloth off a rigid plane is sensitive to base height (`z_base`): shifting `z_base` by more than ~4–5 mm changes whether the jaws catch cleanly during the pinch.
- First-frame quad fitting assumes a roughly axis-aligned rectangular towel; heavily rotated or already-crumpled starting states would initialize less accurately.
