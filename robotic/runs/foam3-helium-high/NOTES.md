# Simulator Notes

## How the simulator works
[sim.py](file:///work/submission/sim.py) runs a single rigid-body MuJoCo simulation (`dt = 0.002 s`, `integrator = implicitfast`, `cone = elliptic`, `iterations = 60`, `impratio = 4`) of two 6-DOF WidowX AI arms tipping a white molded foam box on a flat table.
- **Robot kinematics & actuation**: The exact 6-DOF WidowX AI joint axis sequence (`zyYYZx`) and link translations (`TS`) were recovered from `joints_{left,right}` and `hand_{left,right}`/`hand_rot_{left,right}` in `robot.npz` (max FK error < 1e-15 m across all 894 dev poses). Each arm is driven solely by `<position>` actuators tracking linearly interpolated recorded joint angles; the gripper opening field is not used.
- **Interaction & physics**: The foam box is a single `<freejoint>` rigid body built from 6 boxes (bottom slab, central plateau, solid `-Y` front wall, `+X` rail, and `-X` rail split around the central notch). Each robot hand carries 8 boxes (two 2-segment jaw blades, palm housing, lateral wrist camera mounts, forearm stub) plus upper/forearm capsules. Explicit `<pair>` contacts separate table-foam friction from robot-foam friction. No rules, constraints, or post-hoc trajectory edits touch the box.
- **Start state**: `fit_initial_pose` projects the composite foam silhouette onto `IN/mask_foam.png` modulo 90° (excluding dark robot pixels), breaks the 4-fold ambiguity using unoccluded IoU plus the wood-colored through-slots in the `-Y` half of the side channels from `IN/first.png`, and polishes `(x, y, yaw)` at full resolution.
- **Outputs**: `OUT/masks.npz` (`foam`, bool `(len(t), 480, 640)`) is rasterized via depth-sorted convex faces of the foam box occluded by the robot hand boxes (~1.9 s/video, single thread). With `--render`, MuJoCo renders `OUT/camera.mp4` (calibrated overhead camera) and `OUT/novel.mp4` (elevated 3/4 view) at 10 fps using EGL (with an OpenCV shaded fallback if EGL is unavailable).

## What was fitted (shared across all videos)
1. **Camera & robot bases**: Jointly fitted pinhole intrinsics (`f = 511.57 px`, `cx = 320`, `cy = 240`, `k1 = 0`), table pose (`R_TAB`, `T_TAB`), and coplanar arm bases (`span = 0.916 m`, `yawL = -2.66°`, `yawR = 185.02°`) from 15 unoccluded fingertip observations spanning 30 cm of depth plus the 4 inner aluminum extrusion corners (`RMS = 1.59 px`, `MAX = 2.46 px`).
2. **Foam box outer geometry**: Fitted (`W = 0.3163 m`, `L = 0.3057 m`, `H = 0.1050 m`, initial `z_tab = 0.0165 m`) against flat and standing masks across `dev/1–3` (IoU 0.92–0.94 before cutout tuning).
3. **Physics & contact parameters**: Fitted with explicit basin-centering over `nominal`, `dt = 0.001 s`, and `±2 mm` / `±1°` start-pose perturbations using a fast EMD surrogate directly against `dev/1–3` masks:
   - `z_tab = 0.02036 m`, `mu_table = 1.448`, `mu_robot = 0.664`, `mu_spin = 0.0117`, `mu_roll = 0.0085`
   - `foam_mass = 0.153 kg`, `CoM_shift = (-0.4, -21.2, -6.9) mm`, `kp = 332.7`, `solref = 0.00594`
   - `T_BASE = 0.0340 m`, `W_RAIL = 0.0295 m`, `W_FRONT = 0.0420 m`, `NOTCH_Y = [-0.026, +0.014] m`
   - `JAW_HZ = 0.0062 m`, `JAW_DY = 0.0136 m`, `JAW_DZ = -0.0054 m`, `CAM_X = -0.0573 m`, `CAM_Y = 0.0733 m`, `CAM_S = 0.0267 m`

## Dev validation
Run from `/work/submission/sim.py` on `/task/dev/{1,2,3}` (no-render: ~1.9 s/video; `--render`: ~22 s/video; `masks.npz` matches identically with and without `--render`):
- `dev/1`: **11.6 px** (vs 19.9 px static)
- `dev/2`: **8.2 px** (vs 19.1 px static)
- `dev/3`: **9.7 px** (vs 17.7 px static)
- Overall skill: **0.478** (all three videos tip cleanly onto the narrow edge and remain standing; `dev/2` reproduces the mid-sequence fall-back and recovery into the notch).

## Known limitations
- **Sharp box collision edges**: Real molded EPS/EPE foam is slightly compliant and chamfered, and WidowX AI jaws are tapered triangles; box-on-box contact still produces slight yaw/position drift (~10–15 px) during tipping and landing on `dev/1` and `dev/3`.
- **Single rigid geometry & fixed gripper**: The two small through-slots and slight corner bevels are not cut out of the physics mesh, and the gripper opening is modeled as fixed at the visually observed slight gap (`gripper` in `robot.npz` is identically 0.0 across dev).
- **Sensitivity near tipping**: Tipping onto a narrow rail is physically close to an unstable balance edge; the parameters were deliberately centered in a flat basin (stable at `dt = 0.001 s` and `±2 mm` / `±1°` perturbations) rather than overfit to a single fragile nominal optimum (which scored 0.651 nominally but degraded sharply under perturbation).
- **Occlusion mask detail**: `masks.npz` occludes the foam box using the simplified robot hand boxes (not the full forearm capsules or flexible wrist cables), causing small (< 2 px) mask differences during heavy occlusion.
- **Visual rendering**: `camera.mp4` uses a procedural wood texture and simplified dark arm geometry rather than photorealistic textures/CAD meshes.
