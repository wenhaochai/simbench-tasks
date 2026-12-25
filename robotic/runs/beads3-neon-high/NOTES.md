# Granular Bead-Sweeping Simulator — Technical Notes

## 1. How the Simulator Works
`sim.py` simulates the two-arm tabletop sweeping scene in 3D using **Projected Gauss-Seidel / Position-Based Discrete Element Dynamics (PBD/XPBD DEM)** coupled with 3D robot kinematics and calibrated camera projection:

- **Frame-0 Initialization**: Using the calibrated pinhole + radial-distortion camera model, a jittered hexagonal close-packed monolayer of ~1,800 3D spherical beads (`r_bead = 3.2 mm`) is spawned on the table plane (`z = z_table + r_bead`) wherever projected centers fall inside `mask_beads.png` (filtering small `< 150 px` reflections overlapping the frame-0 brush ferrule).
- **Robot Motion**: `robot.npz` moves only the two 6-DOF robot arms (AgileX PiPER kinematics fitted to `< 3.8 mm`, using exact recorded `hand` and `hand_rot`) and rigidly attached flat paint brushes, shifted by the measured `-1.0 frame` (`-100 ms`) camera capture latency. Each brush blade is a compliant 3D oriented box interpolated continuously across 8 substeps per 0.1 s frame (`dt = 12.5 ms`).
- **Computed Forces & Contact Dynamics**: Beads move exclusively via computed contact, friction, and gravity forces:
  1. **Gravity & Damping**: Downward gravity (`g = 9.81 m/s^2`) and velocity damping (`vel_damp = 0.70`).
  2. **3D Brush–Bead Contact & Friction**: Exact 3D oriented-box SDF contact projection (with continuous previous-pose side resolution preventing thin-blade tunneling), bristle compliance (`0.05`), and tangential Coulomb friction (`mu_brush = 0.25`).
  3. **3D Bead–Bead Contact & Friction**: Pairwise sphere–sphere repulsion (`bb_relax = 0.95`) and tangential Coulomb friction (`mu_bb = 0.35`) via Verlet neighbor list (`cKDTree`, 12 Gauss-Seidel iterations/substep), reproducing granular jamming and swept ridges.
  4. **Table Contact & Friction**: Flat-plane support at `z = 8 mm` with unconditionally stable Coulomb friction (`mu_table = 0.16`).
- **Visibility & 3D Rendering**: Each frame projects beads as continuous sub-pixel disks (`r_vis = 1.22 * r_bead = 3.90 mm`, closing hex-interstitial gaps) minus the projected 3D occluder mask of both arms, yellow tape collars, and brushes. With `--render`, MuJoCo EGL renders `camera.mp4` (remapped to calibrated intrinsics/distortion) and `novel.mp4` (elevated 3/4 oblique view).

## 2. What Was Fitted & Validated (on `dev/1..3`)
- **Robot FK & Camera/Brush Geometry (`params_calib.npz`)**: PiPER link lengths (`d6 = 91.0 mm, z0 = 122.9 mm, L1 = 285.2 mm`), anisotropic intrinsics (`fx = 125.2, fy = 152.3, cx = 112.9, cy = 160.2, k1 = -0.058`), camera pose, left-to-right base transform (`t_RL = [0.032, 0.597, 0.017] m`), black frame, `-1.0 frame` latency, and 3-part 3D visual brush geometry fitted jointly across 99 keyframes.
- **Granular & Contact Physics (`params_physics.json`)**: Bead radius, visual covering ratio, table height, Coulomb frictions, bristle compliance, and effective blade dimensions/angles fitted via coordinate search on `dev/1..3`.
- **Results**: Official `score.py` on `dev/1..3` reaches **`skill = 0.900`** (mean error `1.45 / 1.81 / 1.72 px` vs. `14.55 / 16.99 / 18.24 px` if nothing moved; final frame `1.54 / 1.86 / 2.43 px`; `20–25 s` per video on 1 CPU thread without `--render`, `43–56 s` with `--render`). Leave-one-video-out CV achieves `0.862` mean held-out full skill (`0.845 / 0.857 / 0.884`). Passes counterfactual tests (hover `+15 cm` `0.00 mm` drift, left-arm-only, reversed, 90°-rotated, and 45° diagonal sweeps) and stress tests (2x speed, bimanual sweep, read-only submission dir).

## 3. Limitations / What Is Wrong With It
- **Rigid-box bristle approximation**: Real bristles flex, splay, and split into tufts under pressure, occasionally letting beads slip under or catch; a single compliant box produces cleaner swept edges and occasional thin single-bead edge trails.
- **Monolayer spreading vs. multi-layer stacking**: Non-rotating spheres with low table friction (`mu_table = 0.16`) slide horizontally rather than buckling into 2-layer ridges, slightly inflating swept-pile 2D area (~8%).
- **Approximate occlusion & depth-scale coupling**: Single-view calibration trades off minor depth scale between hand and table height (absorbed by effective blade width scale `1.33–1.38`), and small wrist-camera/cable occlusions are unmodeled.
