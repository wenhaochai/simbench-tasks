# UR5 Mug-Hanging Simulator — Notes

## How it works
`sim.py` builds a MuJoCo rigid-body scene of the UR5 arm, WSG-50 parallel-jaw gripper with compliant Fin Ray fingers, wooden mug tree, grey foam mat table, and green hollow tapered mug with an open rectangular strap handle.

- **Initial state fitting (from `first.png` and `mask_mug.png` only):**
  - The mug `(x, y, yaw)` is fitted by maximizing silhouette IoU against `mask_mug.png` with a 360° yaw sweep followed by Nelder-Mead refinement on the table plane `z = Z_TABLE`.
  - The mug tree `(x, y, yaw)` is fitted by segmenting the bright wood top face of its square base, optimizing `(x, y, yaw)` mod 90° against the base silhouette, and disambiguating the 4 square rotations using the branch wood pixels above the base.
- **Physics and actuation (`robot.npz` only drives the robot):**
  - The flange is a dynamic `freejoint` body coupled to a `mocap` target (`hand`, `hand_rot`) through a stiff `<weld>` equality constraint rather than a direct mocap body, so MuJoCo computes exact physical contact velocities (`cvel`) for Coulomb friction lifting.
  - The two sliding jaws (`slide_L`, `slide_R`, damped with armature) are driven symmetrically toward `gripper / 2` by force-limited position actuators (`kp = 4000`, `forcerange = ±28 N`). Each jaw carries a passive spring-hinged Fin Ray finger blade (`k = 250 Nm/rad`, `d = 5 Nms/rad`) that pinches the hollow mug wall from inside and outside.
  - The mug moves exclusively through gravity, contact normal forces, and elliptic-cone Coulomb + torsional friction (`condim = 4`, `noslip_iterations = 3`, `timestep = 0.002 s`). The wooden mug tree is fixed (taped to the mat in the real scene). The hanging branch physically threads through the open handle loop, and when the jaws open the mug swings and settles by gravity and contact.
- **Visibility masks and rendering:**
  - `masks.npz` is produced from MuJoCo's occlusion-aware segmentation renderer using the calibrated camera, so the gripper, fingers, UR5 arm (reconstructed visually from exact UR5 DH kinematics on `joints`), and mug tree naturally occlude the mug.
  - `--render` additionally writes `camera.mp4` and `novel.mp4` (front-right viewpoint) at `640×360`, `10 fps`, `libx264/yuv420p`.

## What was fitted (on `dev/1..3`)
- **Camera calibration and time latency:** Joint bundle adjustment of pinhole intrinsics/extrinsics (`fx = 377.74`, `cx = 320`, `cy = 180`, zero radial distortion) and gripper keypoints (open finger tips, centroids, white mounts) across 116 frames of `dev/1..3` yielded `0.72 px` median reprojection error and revealed a constant `0.2237 s` (2.24 frame) video latency relative to recorded robot state timestamps (clamped at trajectory boundaries and verified independently against white-mount opening span).
- **Table height:** `Z_TABLE = 0.024 m` above the UR5 base mounting surface (`z = 0`), matching the grey foam mat thickness and eliminating vertical carry drift (`±0.5 px` across all three videos).
- **Object geometry:**
  - Mug (IKEA KALAS style, silhouette IoU `0.95–0.97`): `r_bot = 0.0397 m`, `r_top = 0.0434 m`, `h = 0.0850 m`, `wall_t = 0.0036 m` (18-segment hollow frustum), flush-rim open handle (`han_out = 0.026 m`, `han_h = 0.066 m`, `han_w = 0.026 m`, `han_z0 = 0.018 m`, `han_t = 0.004 m`), `mass = 0.048 kg`.
  - Mug tree: square base `0.154 m × 0.015 m`, post `0.025 m × 0.35 m`, dowel radius `0.0045 m`, four visible branches fitted across `dev/1` and `dev/2` (`b3` hanging branch at `z_above_base = 0.193 m`, `az = 270°`, `el = 17.0°`, `len = 0.098 m`).
- **Contact/gripper parameters:** `grip_force = 28 N`, `grip_kp = 4000`, `fin_stiff = 250`, `mu_grip = 1.2` (`torsion = 0.03`), `mu_wood = 0.65`, `mu_table = 0.65`.

## Dev performance
- `dev/1`: `2.2 px` mean error (vs `53.7 px` static baseline)
- `dev/2`: `3.9 px` mean error (vs `41.4 px` static baseline)
- `dev/3`: `3.4 px` mean error (vs `50.7 px` static baseline)
- Combined skill: **`0.933`** (`1 - error / static_error`).
- Runtime (1 CPU thread, `OMP/MKL/OPENBLAS_NUM_THREADS=1`): ~3.6–4.3 s without `--render`, ~27–34 s with `--render`.

## Known limitations and what is wrong with it
1. **Final resting position along the branch (`dev/2`, `dev/3`):** Depending on exact approach angle and slight tilting inside the grasp, the mug handle can catch slightly farther out along the upward-sloping branch rather than sliding all the way to the post, because static friction (`mu_wood = 0.65 > tan(17°)`) arrests it where it lands.
2. **Rigid-blade Fin Ray approximation:** The real orange Fin Ray fingers deform continuously in a concave curve around the mug wall; our hinged flat pads approximate compliance well for pinching and release timing but slightly under-represent wrap-around contact area and visual bow.
3. **Mug tree modeling:** The mug tree is treated as strictly rigid (the real taped wooden base flexes by ~2 px under the mug's weight), and only the four clearly visible branches are included (if a test video hangs the mug on an unseen upper branch or rotates the tree beyond what the four branches disambiguate, pose/branch fidelity would drop).
4. **Fixed camera calibration and latency:** Assumes the camera pose, focal length, and `0.2237 s` video-to-robot delay are unchanged from `dev/1..3`.
5. **Visual fidelity:** `camera.mp4` and `novel.mp4` use simplified primitive geometry (no cables, breadboard holes, tape, or room clutter) and a uniform mat color.
