# Simulator Notes

## How it works
`sim.py` builds a rigid-body MuJoCo model (SI units, 1 robot unit = 0.1 m, gravity −9.81 m/s², `dt = 0.0025 s`, `implicitfast`, elliptic cone, `condim = 6`) of the toy kitchen, the hollow pot, and a parallel-jaw gripper driven solely by `robot.npz`.

- **Camera & frame alignment:** From the kitchen's orthogonal vanishing points (countertop back/front edges, stove sides, cabinet door vertical edges) and the grasped-pot trajectory across the three dev recordings, the camera has focal length `360.9 px` (`fovy = 34.48°`) at `224×224`, and the robot `(x, y, z)` axes align directly with the kitchen axes (`+X` right, `+Y` back, `+Z` up).
- **Start state:** `fit_pot_init_pose` fits the pot's `(x, y, yaw)` (and supporting surface height: stove, counter, or sink floor) to `IN/mask_pot.png` via silhouette IoU using the calibrated camera projection (handles are symmetric mod π).
- **Pot model:** Collision geometry is a hollow 24-segment thin-walled ring plus a bottom cylinder and two protruding wooden tab handles (`mass = 0.04 kg` total). Visual rendering uses smooth watertight hollow procedural meshes in `group=2` (with proxy collision geoms hidden in `group=3`).
- **Robot control:** A gravity-compensated carriage (`ee_x/y/z` slide joints, `ee_rx/ry/rz` hinge joints tracking spike-rejected delta orientation from `state[:, 3:6]`) and two symmetric linear jaw fingers (`j_fl/j_fr`) are driven by position actuators interpolating `robot.npz` between frames. The pot moves purely through contact normal forces, gravity, and Coulomb + torsional/rolling friction.

## What was fitted
- **Geometry (from dev frames & vanishing points):** `f = 360.9 px`, `R_CV`, `T_POT`; countertop height `z_cnt = 1.05` (10.5 cm), stove plate thickness `h_stove = 0.02` (2 mm), sink opening `x ∈ [3.42, 5.72], y ∈ [1.65, 3.30]` and depth `0.70` (7.0 cm); pot radius `0.59`, height `0.56`, wall `0.045`, bottom `0.04`, handle `(len=0.14, w=0.30, h=0.10)`.
- **Gripper & physics (robust grid fit across dev 1–3):** finger-tip midpoint offset relative to `robot.npz[:, :3]` of `(-0.55, 0.0, -0.08)` units; finger dimensions `(0.46, 0.22, 0.07)`; open half inner gap `0.22` at `state[6] = 4` (closed `0.0` at `0`); `pot_mass = 0.04 kg`, `mu_pot_table = 0.25`, `mu_pot_grip = 1.25`, `mu_spin = 0.05`, `mu_roll = 0.01`, `grip_force = 50 N`.

## Results on `/task/dev`
- `dev/1`: **11.3 px** mean error (still baseline: 50.3 px)
- `dev/2`: **1.2 px** mean error (still baseline: 68.8 px)
- `dev/3`: **0.7 px** mean error (still baseline: 26.2 px)
- Overall skill: **0.909** (identical with and without `--render`).
- Runtime: ~1.1–1.3 s per video without `--render` (60 s limit), ~15–17 s with `--render` (600 s limit).

## Known limitations
- **Dev 1 initial bump & release:** In `dev/1` frames 7–9, the real robot's descending open finger flicks the pot ~5.5 cm right and ~4.5 cm back across the smooth stove. Our rigid box finger/wall contact pushes it only slightly there, leaving the pot slightly off-center during the subsequent grasp and release on the sink rim, accounting for most of the 11.3 px error in `dev/1`.
- **Sink/counter friction & geometry:** The stove, counter, and sink currently share one friction coefficient (`0.25`) and sharp rectangular sink corners rather than rounded fillets; the visual scene uses procedural solid-colored geometry rather than photo textures.
- **Unobserved pose variations:** Orientation tracking uses delta Euler angles relative to frame 0 with single-frame sign-flip rejection (for the `−1.8` wrap glitch in `dev/2` frame 1); large unobserved wrist rotations may differ in convention from the real robot logger.
- **State-to-video logger jitter:** Small half-step timing variations appear in `robot.npz` during fast carries (~1–2 px residual during carry).
