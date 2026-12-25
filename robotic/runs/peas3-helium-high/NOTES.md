# Simulator Notes

## How it works
`sim.py` runs a single end-to-end MuJoCo 4.2.0 rigid-body granular simulation from the first frame to the last using only contact, friction, gravity, and the recorded joint motion of the YAM arm (`robot.npz`).

- **Robot & scoop:** A 6-DOF articulated YAM arm is driven exclusively by `<position>` actuators tracking `joints(t)` linearly interpolated across physics substeps (`dt = 5.56 ms`, ~18 substeps per 10 Hz video frame, PGS solver, `implicitfast` integrator, 10 iterations). The dark-green tapered pouring scoop is rigidly attached to the `hand` body as four watertight, outward-extruded convex-prism `<mesh>` plates (`scoop_bot`, `scoop_back`, `scoop_side_l`, `scoop_side_r`, collision thickness 14 mm, stiff contact `solref = 0.007 1.8` to prevent tunneling during fast scooping/lifting).
- **Scene & material:** The white storage box and red weighing tray are static 5-box containers. For each input video, `fit_tray_pose` fits the red tray's `(x0, x1, y0, y1)` footprint to `IN/region.png` (capturing episode-to-episode shifts on the scale). The peas are simulated as `N = 600` dynamic free-joint spheres (`r = 7.0 mm`, `2.00 g` each, overdamped contact `solref = 0.022 2.8` to prevent super-ball bouncing out of the tray) filling the active upper region of the white box (`z = 0.024..0.064 m`). The robot moves the peas only through contact and friction; `OUT/scale.npz` sums the mass of dynamic pea bodies physically inside the tray volume.
- **Mask & video rendering:** `OUT/masks.npz` is produced by a fast software depth-buffered projection of the simulated spheres and scoop meshes clipped to `IN/region.png`, including opaque occlusion by the scoop meshes and the red tray's front wall (`tray_wx1`). With `--render`, MuJoCo EGL renders `OUT/camera.mp4` (calibrated camera) and `OUT/novel.mp4` (elevated side-front 3/4 view showing the arm, scoop, box, tray, and scale).

## What was fitted (on `dev/1..3` only)
- **YAM forward kinematics:** Verified all 6 joint axes, signs, and link lengths against all 1,355 `(joints, hand)` pairs (`max error = 0.000000 mm`): axes `('z','y','y','y','z','x')`, signs `(1,1,-1,-1,-1,+1)`, base height `0.104 m`, links `(0.020,0,0), (-0.264,0,0), (0.245,0,0.060), (0.074,0,0), (0,0,0), (0.170,0,0)`.
- **Camera calibration:** Fitted intrinsics and extrinsics (`f = 450 px`, `cx = 320`, `cy = 240`, `pos = [0.654, 0.242, 0.459] m`) against auto-detected scoop tip pixels across 16 diverse frames from `dev/1..3` (`RMSE = 2.78 px`) and the horizontal rail/table edge line, plus `s5 = +1` and `dt_frame = 0`.
- **Container & scoop geometry:** Measured the white box (`x = [0.245, 0.455]`, `y = [-0.145, 0.030]`, initial pea top `z ≈ 0.05..0.065 m`), red tray size (`~0.165 × 0.116 m`, `z = 0.000..0.048 m`, back inset `0.006 m`, fitted IoU `0.94` against `region.png`), and scoop silhouette (`x = [-0.020, 0.140]`, `w_back = 0.064`, `w_tip = 0.017`, `z = [-0.055, 0.038]`, tip bottom `-0.032`, lateral offset `+0.010 m`).
- **Granular parameters:** Tuned active bed floor (`box_z_floor = 0.018 m`, `N = 600`), grain mass (`2.00 g`), contact friction (`pea = 0.65`, `scoop = 0.38`, `tray = 0.90`), overdamping (`solref = 0.022 2.8`), and mask projection (`vis_radius_scale = 1.15`, `mask_close_px = 3`).

## Dev results (`score.py` & `scale.npz`)
| Case | Mean error (px) | Nothing moved (px) | Final tray IoU | Scale MAE (g) | Final pred / true (g) | Runtime (no render) |
|---|---:|---:|---:|---:|---:|---:|
| `dev/1` | 7.2 | 51.2 | 0.823 | 25.2 | 246.0 / 200.5 | 81.8 s |
| `dev/2` | 4.4 | 52.6 | 0.818 | 19.9 | 180.0 / 209.0 | 84.7 s |
| `dev/3` | 4.6 | 53.1 | 0.851 | 26.2 | 260.0 / 300.5 | 70.9 s |
| **Overall** | **skill = 0.894** | — | **0.831** | **23.8** | — | **< 85 s** (1 thread) |

## Known limitations
- **Coarse spherical grains vs. flat split peas:** Simulating `N = 600` spheres (`r = 7 mm`, `condim = 3`) is fast on one CPU thread, but spheres lack rolling resistance and flat-disc interlocking, so they roll slightly farther into the bottom-left corner of the tray than real split peas (which heap steeper against the right wall) and have lower packing density.
- **Discrete scoop-2 sensitivity:** During slow, near-threshold trickling in the second scoop (`dev/1` pours `+46 g` too much, `dev/2` and `dev/3` pour `-29 g` and `-40 g` too little), small changes in the crater left by scoop 1 and the `14 mm` grain diameter cause discretization/jamming variance compared to 5 mm real peas.
- **Sub-bed & visual fidelity:** The deep packed peas beneath the scoop's reach inside the white box are approximated by a raised static bed floor in physics and filled box-region background in `masks.npz` (still occluded by the scoop). The `--render` videos use simplified MuJoCo primitive geometry/lighting for the arm, table, and boxes.
- **Camera distortion & lens:** A pinhole model (`f = 450 px`, zero radial distortion) was used; residual ~2–4 px edge curvature and subtle scoop-neck thickness differences remain.
