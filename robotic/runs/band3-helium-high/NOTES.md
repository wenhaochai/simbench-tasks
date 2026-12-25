# Elastic Band Simulator (`sim.py`)

## Overview
`sim.py` simulates an SO-101 robot arm picking up a flat white elastic ribbon loop from a black 2×2 tiled baseplate and stretching it around three green mushroom-shaped pillars mounted on a perpendicular perforated black wall. It is completely self-contained, single-threaded, deterministic, and uses no stored videos or post-hoc trajectory corrections.

- **Usage**: `python sim.py IN OUT [--render]`
  - Always writes `OUT/masks.npz` containing `band` (`bool`, shape `(len(t), 480, 640)`).
  - With `--render`, also writes `OUT/camera.mp4` (calibrated camera view with radial barrel distortion) and `OUT/novel.mp4` (3/4 side view) at 10 fps (H.264 `yuv420p`) via a lazy-imported MuJoCo EGL renderer.

## Model & Calibration (fitted on `/task/dev/1–3`)
1. **SO-101 kinematics**: Forward kinematics for the 5-DOF chain plus articulated fixed/moving jaws match `robot.npz['hand']` across all 686 dev frames with zero joint offsets (**0.146 mm max residual**).
2. **Camera & lens distortion**: Static pinhole camera with radial distortion (`fl = 573.09`, `cx = 320.0`, `cy = 240.0`, `k1 = -0.2492`, `R ∈ SO(3)`, `cpos = [0.2844, 0.0220, 0.3514]`) fitted jointly to SO-101 wrist silhouettes and straight edges of the 2×2 board (**0.439 px** edge RMS, down from 2.00 px undistorted).
3. **Environment geometry**: Horizontal board backprojection height `z_table = -0.064 m`, physics floor `z_floor = -0.068 m` (clearing the back-left shaft bottom at `-0.0569 m`), tilted back wall `x = 0.3595 - 0.02812·y + 0.02954·z`, and three identical green mushroom pillars (`shaft_len = 56.6 mm`, `cap_h = 15.1 mm`, `shaft_r = 12.3 mm`, `cap_r = 21.6 mm`; silhouette IoU **0.8825** against averaged dev green masks).
4. **Initial band state**: `_prune_and_trace_loop` extracts an evenly resampled closed centerline (`N = 40`) from `mask_band.png`, handling both complete loops (`dev/1, 2`) and partially occluded C-shaped loops (`dev/3`, where the wrist mount covers the top arc).

## Physics
All band motion comes exclusively from simulated forces and contact in `CosseratLoopSim` (XPBD, `28 substeps/frame × 14 iterations/substep`, `v_max = 0.9 m/s` anti-tunneling cap):
- **State**: Centerline positions `x (N, 3)`, velocities `v (N, 3)`, and smooth unit width directors `b (N, 3)` (`width = 16 mm`, `thickness = 2.8 mm`).
- **Internal elastic forces (purely local)**: Disjoint red-black Gauss-Seidel Hookean stretch constraints (`rest_circ = 0.400 m`, `alpha_stretch = 2.0e-5`) and local multi-hop bending compliance (`hops = (2, 4, 6)`, `alpha_bend_loc = 8.0e-4`) toward the uniform circular rest curvature. No non-local springs are used.
- **Contact & friction**: Analytic SDF projection against the floor, tilted wall, three mushroom pillars (with start-of-substep half-space tracking on cap undersides so stretched strands cannot tunnel through the 9.3 mm lip), wrist/servo palm body, and tapered bilateral gripper jaws (`jaw_L = 86 mm`, `jaw_t = 6 mm`, `jaw_hz = 14 mm`, `jaw_y_off = 2 mm`). Midpoint anti-tunneling is run on all ribbon edges each substep. Coulomb friction is applied once per substep using max penetration (`mu_table = 0.80`, `mu_wall = 0.50`, `mu_pillar = 0.65`, `mu_jaw = 2.0`). The recorded `gripper` angle moves only the moving jaw geometry; grasp holds solely from bilateral normal contact and friction.

## Rendering
- **`masks.npz`**: Fast Z-buffered CV2 rasterizer of ribbon quads (label 1) occluded by pillar cylinders (label 2) and SO-101 links, camera mount, and jaws (label 3) using the exact distorted camera model.
- **`--render`**: MuJoCo EGL `SceneRenderer` with tilted perforated wall, 2×2 board seams/screws, mushroom pillars, articulated robot arm, shadows, and live ribbon quad injection; `camera.mp4` applies inverse radial distortion remap to match the real lens.

## Dev Evaluation (1 CPU thread)
| Case | Frames | Mean Error (px) | Still Baseline (px) | No-render Time | `--render` Time |
|---|---:|---:|---:|---:|---:|
| `dev/1` | 216 | 37.8 | 74.3 | 23.8 s | 76.3 s |
| `dev/2` | 210 | 40.9 | 66.1 | 21.1 s | 70.9 s |
| `dev/3` | 260 | 36.2 | 70.7 | 25.9 s | 87.4 s |
| **Overall** | 686 | — | — | **< 26 s** (limit 180 s) | **< 88 s** (limit 600 s) |

- **Overall skill** (`/task/score.py`): **0.458** (resting frames `f = 0..60`: ~4–11 px error).
- **Parity & variable-length**: `masks.npz` is bit-identical between `--render` and no-`--render` runs. Truncated `T = 80` test completed in 7.5 s with shape `(80, 480, 640)` (`bool`).
- **Counterfactual tests (`dev/1`)**: With original motion the band shifts `217.0 px`; with `always_open_gripper` it shifts `3.7 px` on the table; with `stay_home` it shifts `3.9 px`; with `miss_grasp_shift_pan (+25°)` the arm sweeps the band away differently; with `release_early (f=95)` it drops early.

## Known Limitations
- **Grasp & release sensitivity**: Wrapping around all three pillars (`BL, FL, R`) is sensitive to millimeter-level jaw/pillar contact timing. On the dev set, `dev/1` and `dev/3` stay well aligned during wrapping (e.g. `dev/1` wraps `['BL', 'FL', 'R']` cleanly under tiny numerical perturbations at ~32.5 px), while on the final run `dev/1` loses `R` near `f=142`, and `dev/2` misses `FL` on the sweep across.
- **Axial depth after wrapping**: Because the bilateral jaw clamping limit holds the band until the jaws open, the gripper can drag the wrapped strand ~15–30 mm deeper down the pillar shafts toward the wall than in the real videos (where elastic tension slides it off the tapered plastic jaw tips slightly earlier).
- **Ribbon representation & appearance**: A centerline loop with smoothed width directors does not resolve local twist, out-of-plane buckling, or the physical knot. In `--render`, the arm links use box primitives and adjacent box-approximated ribbon segments can show small seams around sharp bends.
