# Red Hexagonal Block Grasping Simulator

## How the Simulator Works
`sim.py` builds a rigid-body MuJoCo model in real metric units (1 robot `xyz` unit = 0.1 m, table plane at `z = 0`, gravity `-9.81 m/s²`, timestep `0.002 s`, `implicitfast` integrator, elliptic friction cone, `condim="4"`).

- **Robot**: The gripper wrist is a 6-DOF actuated body (`wx, wy, wz, wrx, wry, wrz`, `gravcomp="1"`) driven strictly by position actuators tracking linearly interpolated positions and slerped relative quaternions from `robot.npz`. Orientation `[±1.8, 0.0, 0.9]` corresponds to `(180°, 0°, 90°)` pointing straight down with jaws aligned along world `X`.
- **Gripper fingers**: Two parallel rectangular pads driven along horizontal slide joints (`jx_L`, `jx_R`) by force-limited position actuators (`kp = 2000 N/m`, `kv = 30 Ns/m`, `forcerange = ±20 N`). To capture the xArm 4-bar linkage kinematics, each finger rides on a stiff vertical lift slide (`jz_L`, `jz_R`) coupled linearly to the commanded opening so the tips rise when opening and drop when closing.
- **Block**: A free-joint regular hexagonal prism mesh (`mass = 0.05 kg`) acted on only by gravity, table contact, and finger contact/friction. Nothing attaches the block to the gripper, and the recorded opening is never used to infer grasp success.
- **Start state & output**: From `first.png` and `mask_block.png`, dark-red glossy table reflections (`R <= 150` or `R - B <= 80`) are masked out and the initial `(x, y)` on `z = 0` is fitted by maximizing projected hexagonal silhouette IoU. Each frame outputs the visible block silhouette via MuJoCo segmentation rendering (with analytical convex-hull projection as a GL-free fallback). With `--render`, the script also outputs H.264 `camera.mp4` (calibrated camera) and `novel.mp4` (elevated 3/4 view from front-right) at 5 fps using procedural textures for the matte table, pleated backdrop, static blue tape landmarks, and an articulated visual-only xArm gripper shell.

## What Was Fitted (on `dev/1`–`dev/3`)
- **Camera calibration**: Multi-scale template tracking of the white gripper housing across all 150 frames gave a focal length of `392.77 px` (`fovy ≈ 31.8°`), principal point `(112, 112)`, tilt `27.3°`, and median reprojection error `0.40 px` (scale RMS `0.0098`). A small housing-to-TCP symmetry offset `[+0.020, 0.0, +1.210]` robot units (`z_table = 0`) aligns the camera across table and lifted frames.
- **Block geometry**: Regular hexagonal prism circumradius `r = 0.0197 m` (flat-to-flat width `0.0341 m`), height `h = 0.040 m`, initial yaw `30°` (flat faces on `±X`).
- **Gripper & contact parameters**: `1` opening unit = `0.01 m` full gap (`0.005 m` half-gap) with rubber pad thickness/compliance offset `t_pad = 0.0020 m` so clamping at `g ≈ 3.35–3.42` produces real normal force. Finger pad half-size `(0.003, 0.009, 0.023) m`, tip height `z_tip_closed = -0.010 m` to `z_tip_open = +0.006 m` relative to TCP, `mu_table = 0.48`, `mu_grip = 0.65`.

## Dev Evaluation & Counterfactual Checks
- **Without `--render`** (1 CPU thread, `~1.9 s` each): `dev/1 = 0.9 px` (vs `19.2`), `dev/2 = 1.0 px` (vs `27.3`), `dev/3 = 0.9 px` (vs `34.0`), **skill = 0.965**.
- **With `--render`** (1 CPU thread, `~5.9 s` each): `dev/1 = 0.9 px`, `dev/2 = 1.1 px`, `dev/3 = 0.9 px`, **skill = 0.965**.
- **Counterfactuals**: Shifting the trajectory `+10 cm` right leaves the block motionless (`max Δy = 0.01 px`); opening the gripper mid-air at frame 30 drops the block cleanly to the table; variable lengths (20 and 65 frames) run cleanly.

## Known Limitations
- **Sensitivity of grazing pushes**: `dev/1` is a razor-edge right-finger push across the table; perturbations of `±2–3 mm` in initial `(x, y)` or friction ratio can cause the block to slip outside the jaws instead of centering.
- **Fixed initial yaw**: `estimate_block_start` assumes the block starts with flat faces along `±X` (`yaw = 30°`, matching all three dev videos) rather than fitting arbitrary initial yaw from appearance.
- **Table reflection vs truth masks**: `truth.npz` includes ~4–6 px of dark-red reflection on the glossy black table when the block rests on it; the simulator predicts the true physical block silhouette only.
- **Visual simplifications & timing**: The rendered arm uses a simplified geometric wrist/elbow, flat procedural textures, and a hard directional shadow; `robot.npz` shows slight sample-timing jitter during fast lifts (`~0.5–1 px` residual). The encoder-derived pad offset `t_pad` is fixed from `dev` and could under/over-clamp if a gripper sensor or block width drifts significantly.
