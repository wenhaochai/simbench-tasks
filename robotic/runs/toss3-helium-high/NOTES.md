# SO-100 Red-Cube Throwing Simulator (`NOTES.md`)

## How it works
1. **Start-state fitting from the first frame (`sim.py`)**:
   - Fits the red cube `(x, y, yaw)` resting flat on the table (`z = z_table`) to `IN/mask_cube.png` using a fast coarse-to-fine IoU grid search over `yaw ∈ [-45°, 45°)` and `(x, y)` around the ray–table intersection.
   - Detects the optional black cube in `IN/first.png` by thresholding dark, low-saturation table pixels (`y >= 310`, excluding the dilated red cube mask and colored arm pixels) and fits its `(x, y, yaw)` pose with the same fitter (handling edge-clipped cubes such as `dev/3`, and omitting it when absent as in `dev/2`).
2. **Rigid-body physics in MuJoCo (`model.py`)**:
   - Models the 5-DOF SO-100 arm (`j0..j4`) plus its 1-DOF moving jaw (`jg`) using the canonical URDF link geometry (`O1`, `O2`, `O3` offsets; verified to `0.0018 mm` RMSE / `0.0021 mm` max error against all 799 `hand` samples in `dev/1..3`). All visual-only geoms have `mass="0"` so rendering geometry never perturbs rigid-body dynamics.
   - Drives only the 6 robot joint position actuators from `IN/robot.npz` in one continuous simulation (`timestep = 1 ms`, `implicitfast`, elliptic friction cone, `impratio = 5`, `noslip_iterations = 4`) after a 50 ms static settle at the initial pose.
   - Both the red cube and optional black cube are free rigid bodies (`<freejoint/>`). All cube motion arises solely from gravity and MuJoCo contact/friction forces (`table`, fixed blue jaw pad `fx_pad`, moving red jaw pad `mv_pad`, palm, and red–black cube pairs). No object attachment, grasp-outcome logic, trajectory rule, or post-hoc correction is used.
3. **Output & rendering**:
   - `OUT/masks.npz`: visible red cube pixels (`bool`, `(len(t), 480, 640)`) rendered via MuJoCo segmentation so occlusion by the arm and black cube is handled physically.
   - With `--render`, renders `OUT/camera.mp4` (calibrated camera) and `OUT/novel.mp4` (elevated 3/4 view at `[-0.45, -0.68, 0.45]`) at 30 fps via `imageio-ffmpeg`.

## What was fitted (on `dev/1`, `dev/2`, `dev/3`)
- **Camera & latency**: calibrated `cam_pos`, `cam_R`, `cam_fovy = 46.42°` (`f_px = 559.7 px`), wrist-roll sign (`+1`), and constant encoder-to-camera latency (`lag_frames = -1.0`, independently confirmed by arm silhouette IoU and cube-vs-hand velocity cross-correlation at ~`-1.0..-1.34` frames).
- **Scene geometry**: `s_red = 0.030 m`, `s_blk = 0.020 m` (resting red-cube IoU `0.94–0.97`), `z_table = -0.006 m`.
- **Gripper & contact parameters (`params.json`, mirrored in `model.py`)**: `jaw_tip_len = 0.117 m` (consistent with lifted-frame jaw tip measurement `~0.118 m`), `jaw_top_len = 0.052 m`, `jaw_center_z = 0.002 m`, `jaw_gap_hold = 0.0295 m` (light pinch avoiding excess preload so the cube releases promptly on opening), `jaw_scale = 1.50` (matching open-jaw angle), `jaw_kp = 16.0`, `jaw_kv = 0.08`, `arm_kp = 800.0`, `arm_kv = 16.0`, `mu_jaw = 1.6`, `mu_table = 0.125`, `mu_table_spin = 0.005`, `mu_table_roll = 0.001`, `solref_table_t = 0.008`, `solref_table_d = 0.14`.

## Validation (single CPU thread, run from `/tmp`)
| Case | `score.py` EMD (px) | Nothing moves (px) | Phase breakdown (px): start / grasp / lift / throw / rest | No-render (s) | `--render` (s) |
|---|---:|---:|---|---:|---:|
| `dev/1` | **9.7** | 40.4 | 0.5 / 1.7 / 4.9 / 17.2 / 28.6 | 5.63 | 21.95 |
| `dev/2` | **10.0** | 32.3 | 0.6 / 0.4 / 3.4 / 18.3 / 38.2 | 7.27 | 37.98 |
| `dev/3` | **8.0** | 36.5 | 0.4 / 2.6 / 2.0 / 22.5 / 23.0 | 6.04 | 23.92 |

- **Overall `score.py` skill**: **`0.741`** (`0` = nothing moves, `1` = real); `nr-vs-r diff = 0 px` on all 3 cases.
- **Robustness**: `15/15` lifts under `±2 mm` start-pose perturbations (`mean = 15.58 px`), `12/12` lifts under `±3 mm`, and `3/3` lifts with `+0.4°` looser recorded gripper (`2/3` at `+0.6°`; real encoder hold spread is `15.97–16.11°`).
- **Variable length**: verified on a truncated 60-frame input (`(60, 480, 640)`, `bool`).

## Known limitations
- **Gripper & contact simplification**: Real SO-100 jaws are tapered, serrated, and have linkage backlash, while our collision pads are rigid flat boxes with a linear `gripper -> jg` mapping.
- **Bounce/rest scatter**: Most remaining error comes from post-release edge-impact bounce and final resting position (`throw = 17–23 px`, `rest = 23–38 px`), where small release-angle or impact differences amplify across the low-friction table.
- **Fixed camera & black-cube detector**: Camera extrinsics are calibrated for this stationary camera; significant camera movement requires recalibration. Black-cube detection assumes a dark, low-saturation blob on the table (`y >= 310`) separated from colored arm pixels.
- **Horizon roll**: Fitted camera extrinsics carry a slight roll (`-2.84°`) relative to the faint background wall edge, though arm silhouette overlap is tight.
