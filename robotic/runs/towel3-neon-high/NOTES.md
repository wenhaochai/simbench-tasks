# YAM Bimanual Towel-Folding Simulator

## How the Simulator Works
`sim.py` executes a single deterministic rollout from `IN/first.png`, `IN/mask_towel.png`, and `IN/robot.npz` using a custom C++ Extended Position Based Dynamics (XPBD) cloth engine (`cloth_xpbd.cpp` -> `libcloth.so`), exact YAM arm kinematics, and a MuJoCo dual-view renderer (`--render`).

- **Robot Kinematics & Colliders**: `yam_fk` maps `joints_*` and `gripper_*` to all 6 link frames and parallel-jaw finger poses (`±Y` jaw opening `h = ho * (1 - g)`) in each arm's calibrated base frame. All arm links are modeled as oriented bounding boxes (OBBs) linearly interpolated over 20 substeps per 0.1 s frame (200 Hz).
- **Start-State Fitting**: `fit_initial_towel_mesh` unprojects the `mask_towel.png` contour onto `z = thickness / 2`, extracts a rotation-invariant metric rectangle (`cv2.minAreaRect`), and builds a `47 × 33` cloth grid via Coons-patch interpolation.
- **Pure-Physics Cloth Dynamics**: Cloth vertices move exclusively via gravity, air/internal drag, XPBD structural stretch and diagonal shear constraints, exact non-singular Bridson dihedral bending, spatial-hash self-collision with friction, and rigid-body contact against the table and arm OBBs. No kinematic attachments, grasp triggers, or trajectory corrections are used. Opposing rigid contacts (e.g., closing rubber inner pads or table-to-finger pinching) obey a unilateral Signorini non-adhesion check, generating pairwise Hookean clamping forces (`k_pad`, capped at `f_clamp_max`), coupled implicit contact-Hessian effective inverse mass (`w_eff`), and static/kinetic Coulomb friction (high-friction rubber inner pads vs low-friction plastic outer shells).
- **Visibility Masks & Rendering**: Each frame's visible towel mask (`OUT/masks.npz`) is produced by a C++ perspective Z-buffer over cloth triangles and arm OBBs. With `--render`, MuJoCo EGL renders `OUT/camera.mp4` (warped to match calibrated intrinsics and `k1` distortion) and `OUT/novel.mp4` (front-right 3/4 view), texturing the two-sided dynamic cloth shell directly from `IN/first.png`.

## What Was Fitted
- **Arm Kinematics (`yam_fk`)**: Exact 6-DOF link offsets and axes recovered to `< 6e-16 m` max error across all 1,562 `(joints, hand)` samples in `dev/1..3`.
- **Scene Calibration (`calib.npz`)**: Camera intrinsics (`f = 352.3 px`, `c = (332.1, 248.9)`, `k1 = 0.212`), camera extrinsics on the table plane (`z = 0`), left/right base poses (0.6095 m apart; left base 1.36 cm higher), and jaw half-opening (`ho = 44.5 mm`), jointly fitted to `dev/1..3` arm silhouettes, contact heights (`z_rms = 0.91 mm`), and rectangular towel geometry.
- **Cloth & Contact Parameters (`SIM_CFG`)**: Mass (`0.16 kg`), thickness (`2.8 mm`), stretch/shear/bending compliances, drag (`8.0 s⁻¹`), friction coefficients (table `0.70/0.55`, rubber pad `1.6/1.3`, plastic `0.18`, cloth `0.85`), self-collision spacing (`9 mm`), and pad stiffness (`5000 N/m`), tuned on `dev/1..3` (dev skill **0.865**: `1.2 / 2.5 / 1.1 px` mean error vs `14.4 / 11.5 / 9.9 px` stationary).

## What Is Wrong With It
- **Unmodeled Wrist Cables**: Flexible black USB/power cables hanging near the wrists are not simulated or rasterized, causing small local occlusion mismatches during mid-fold.
- **Approximate Finger & Lens Geometry**: Collision uses rectangular OBBs rather than hollow tapered finger wedges, and radial distortion uses a single `k1` term with ~1–2 px residual arm-silhouette error.
- **Isotropic Elastic Cloth**: The model omits plastic crease memory, directional waffle-weave anisotropy, and thicker stitched hems, so fine post-fold wrinkles and corner curl can differ slightly from reality (most noticeable on `dev/2`).
- **Fixed Scene & Material Assumptions**: Calibration assumes fixed camera/table/base mounting and similar cotton towel mass and friction across episodes.
