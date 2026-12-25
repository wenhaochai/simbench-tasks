# Moss Robot & Wooden Tea Box Simulator — Notes

## How the simulator works
`sim.py` runs a single self-contained MuJoCo rigid-body simulation (500 Hz, `timestep = 0.002 s`, `implicitfast`, elliptic friction cone, `noslip_iterations = 3`, gravity `-9.81 m/s²`).

- **Robot arm (`robot.npz` only):** A 5-DOF Moss arm anchored on the table (`z = 0`) with shoulder pan (`j0`), shoulder lift (`j1`), elbow flex (`j2`), wrist flex (`j3`), L-shaped wrist bend (`88.6°`), wrist roll (`j4`), and a two-jaw orange gripper (one fixed jaw, one moving jaw driven by `gripper`). Joint targets are linearly interpolated from `robot.npz` and tracked by position actuators (`a_j0..a_j4, a_grip`). Nothing else reads `robot.npz`.
- **Tea box:** A free rigid body (`<freejoint/>`) resting on the flat table plane (`z = 0`), with wooden base, side walls, back wall, top plank, and front-weighted lower bin inertia. It slides, yaws, tilts, and settles solely from table contact, Coulomb friction, and gravity.
- **Upper door & handle loop:** The upper door is a child body on a bottom hinge (`door_hinge`, axis `+y`, range `0..60.2°`). An explicit off-vertical inertial places its center of mass behind the hinge (`49.7°` behind vertical), modeling the quarter-circle flip bin: gravity closes it below the tipping point and holds it open past it. A compliant 3-capsule U-shaped ribbon loop (`door_loop`) is attached on a spring-damped hinge (`loop_hinge`) at the top center of the front panel. The robot opens the door solely by threading its jaws around the loop and pulling via contact and friction. No welds, attachments, magnetic forces, or post-hoc corrections are used.
- **Initial pose & masks:** `fit_initial_box_pose` fits the upright starting `(x, y, yaw)` of the box on the table from `mask_door.png` by fitting straight lines to its 4 clean outer edges (excluding the top-right ribbon notch) and minimizing corner reprojection error (with a grid + Nelder-Mead IoU fallback if IoU < 0.85). Each frame's boolean `door` mask projects the simulated `door_panel` slab, subtracting `box_side_near` and occluding gripper geoms.

## What was fitted
- **Camera & robot kinematics:** Calibrated jointly from `dev/1..3` door quads, base edges, servo horn positions, gripper pointing directions, and frame-0/grasp correspondences (metric scale anchored to STS3215 servo size, `L1 = 0.112 m`, `L2 = 0.112 m`, `L3a = 0.064 m`, `L3b = 0.096 m`, `fovy = 36.3°`, near-level camera at `[-0.121, -0.613, 0.080] m`). Opposite-direction fast-motion checks confirmed ~0 ms video-to-robot lag.
- **Box geometry & physics:** Fitted jointly across `dev/1..3` by maximizing mean mask IoU together with worst-case robustness across `±4 mm` in `(x, y)` and `±1°` in `yaw`:
  - Box/door: `door_w = 0.246 m`, `door_h = 0.089 m`, `box_depth = 0.128 m`, `box_h = 0.206 m`, `box_mass = 0.433 kg`, `lower_bin_mass = 0.017 kg`, `door_mass = 0.163 kg`, `door_com_r = 0.035 m`, `door_com_phi = 49.7°`, `door_max = 60.2°`.
  - Friction/damping: `door_frictionloss = 0.022 N·m`, `door_damping = 0.029 N·m·s/rad`, `mu_table_slide = 0.130`, `mu_table_spin = 0.0029`, `mu_grip = 2.0`, `grip_force = 5.0 N`.
  - Ribbon loop: `len = 0.037 m`, `half_w = 0.020 m`, `drop = 0.013 m`, `stiffness = 0.020 N·m/rad`, `damping = 0.004 N·m·s/rad`.
  - Fine joint zero offsets: `off0 = 58.19°`, `off1 = 88.99°`, `off2 = -8.95°`, `off3 = 82.58°`.

## Performance on `dev`
- `dev/1`: **3.1 px** mean error (42.8 px if still), `dev/2`: **2.1 px** (26.5 px), `dev/3`: **7.4 px** (19.6 px). **Overall skill: 0.868.**
- Robustness across 7 `±4 mm / ±1°` initial-pose perturbations: mean IoU `0.736`, worst-case `0.709` (nominal `0.753`).
- Counterfactual checks (`dev/2`): frozen arm → `0.0°`, `j0 + 20°` → `0.0°`, gripper held open `35°` → `0.0°` end, arm frozen at `f=72` → door drops back to `0.0°`.
- Runtime: ~1.9–2.1 s per video without `--render`.

## What is wrong with it
- **Pre-open box tilt in `dev/2` and `dev/3`:** In the real videos the box tilts forward ~8–9° while the door stays nearly closed before breaking free and falling back down; without a magnetic catch/detent, the simulated door begins opening slightly earlier (`tilt ≈ 0–1°`).
- **Residual yaw/position drift in `dev/3`:** Mean error is 7.4 px (vs 1.9–3.2 px on `dev/1,2`), mainly from a few degrees of extra yaw/side shift during the open phase and slight perspective mismatch of the recessed hinge thickness.
- **Rigid loop approximation:** The woven ribbon handle is modeled as one hinged rigid U-loop rather than a deformable cloth/rope, so soft bending/slipping during release (especially `dev/1` around `f=78–83`) is only approximated.
- **Visual rendering:** `camera.mp4` and `novel.mp4` use flat-shaded primitives (no wood-grain textures, servo stickers, or cable harnesses), and `novel.mp4` shows the simplified room backdrop.
