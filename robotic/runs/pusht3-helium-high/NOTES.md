# Push-T Simulator Notes

## How it works
`sim.py` is a self-contained planar-pushing simulator and MuJoCo offscreen renderer for the tabletop T-block pushing scene. It takes `IN/{first.png, mask_T.png, robot.npz}` and runs a single forward pass from `t[0]` to `t[-1]` with no feedback or path correction:

1. **Initial pose fitting (`fit_initial_pose`)**: Keeps the largest connected component of `mask_T.png`, runs a global 72-angle IoU sweep around the back-projected mask centroid, and refines the top 3 orientation candidates by minimizing the robust (`soft_l1`) signed distance from the mask contour to the projected 3D polyhedral silhouette of the T-block (12 quad faces: bottom, top, and 8 side walls).
2. **Rigid-body pushing physics (`step_push`)**: Models the T-block as the union of two rigid rectangles (crossbar + stem) resting on the table plane `z = 0`, and the pusher as a vertical cylinder of radius `r_stick` positioned strictly by `robot.npz['tip']`. Between consecutive frames, the stick advances in adaptive substeps (~0.5 mm max travel per substep, minimum 24). At each substep, all active cylinder-box contacts (including simultaneous two-face contacts in the inner 90° corners) are resolved with Gauss-Seidel iterations. Each contact computes a normal/tangent force `F = F_n (n_in + mu_t t)` satisfying the Coulomb friction cone `|mu_t| <= mu_pb` against an ellipsoidal limit surface for table support friction centered at `(cf_x, cf_y)` with effective friction radius `c_ls = tau_max / F_max`. Non-contacting motions leave the block stationary.
3. **Output & rendering**: Writes `OUT/masks.npz` (`T`, bool `(len(t), 240, 320)`) using the exact calibrated pinhole projection of the 3D T-block. With `--render`, builds a visual MuJoCo scene (exact calibrated camera padded/cropped to match the principal point, white table with goal T outline, red 3D T-block, dark grey vertical pusher stick with wrist housing, soft shadows) and writes `OUT/camera.mp4` and an elevated 3/4 side view `OUT/novel.mp4` at 10 fps.

## What was fitted (from `/task/dev/1, 2, 3`)
- **Camera & geometry**: Joint bundle adjustment over 20 T-block silhouette masks, 127 tracked stick-tip front-rim detections, stick shaft slopes, stick pixel widths, and active push contact distances (table plane `z = 0`, zero timing lag confirmed to within 2 ms):
  - Intrinsics: `f = 304.62 px`, `cx = 160.35 px`, `cy = 108.93 px` (zero radial distortion).
  - Extrinsics: camera at `(1.131, -0.069, 0.736) m` looking down at ~47° pitch toward the table.
  - T-block dimensions: crossbar `0.1570 x 0.0389 m`, stem `0.0392 x 0.1176 m`, height `0.0318 m` (symmetric to <0.2 mm).
  - Pusher stick: radius `r_stick = 0.01420 m`, bottom height `z_tip = 0.00625 m` above the table.
  - Table edges and goal T pose `(0.532, -0.117, -60.0°)` were measured from the median background for rendering only.
- **Contact & friction parameters**: Fitted on overlapping 1.0 s (`H = 10` frame) active pushing windows across all three dev videos (avoiding long-horizon cliff overfitting), with `r_stick` fixed to the camera-measured `0.01420 m`:
  - Pusher–block Coulomb friction: `mu_pb = 0.370`.
  - Limit-surface radius: `c_ls = 0.0740 m` (vs `0.0525 m` for uniform flat pressure; matches the single-step empirical median `0.0729 m`).
  - Center-of-friction offset: `(cf_x, cf_y) = (+6.1, +5.0) mm` in the T-block local frame.

## Validation on `/task/dev`
- `score.py` skill (single CPU thread): **0.936–0.937** (`dev/1`: ~3.5 px vs 64.8 px still; `dev/2`: ~1.2 px vs 42.9 px still; `dev/3`: ~6.4 px vs 63.7 px still).
- Robustness: under random initial pose noise (1.5 mm, 0.8°), mean skill stays **0.910** (min 0.901 over 5 trials). Timestep convergence is monotonic from `n_sub = 12` to `48`.
- Runtime (1 thread): ~0.9 s without `--render`, ~14 s with `--render`.

## Limitations
- **Quasi-static approximation**: Inertia, high-speed impact, and stick compliance/flex are omitted; fast pushes can slightly differ from the real video (seen as ~6–8 px drift on `dev/3`).
- **Ellipsoidal limit surface & fitted `cf` offset**: Real table friction depends on the actual spatially varying contact pressure distribution. The fitted `cf = (+6.1, +5.0) mm` offset substantially improves all three dev videos simultaneously, but leave-one-out CV showed sensitivity on `dev/1` when `cf_x` drifted to `+15.6 mm` on `dev/2 + dev/3` alone.
- **Camera & occlusion rendering**: `camera.mp4` draws only the pusher stick and simplified wrist housing (since `robot.npz` contains only `(x, y)` tip coordinates, not full UR5e joint angles) and uses approximate studio lighting.
- **Fixed scene calibration**: If the camera moves or the T-block dimensions change, the hardcoded calibration constants must be refitted.
