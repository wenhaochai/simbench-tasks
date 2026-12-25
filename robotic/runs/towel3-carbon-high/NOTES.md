# YAM Bimanual Towel-Folding Simulator

## How It Works
The scene is simulated end-to-end in 3D using MuJoCo 4.2 (`integrator="discrete"`, Newton solver).
- **Initial state from frame 0**: The outer contour of `mask_towel.png` is back-projected through the calibrated pinhole camera onto the table plane ($Z = 3.5\text{ mm}$). An oriented bounding box partitions the contour into four physical edges, from which a smooth edge-graded Coons patch builds a ~430-vertex 2D triangle mesh (`flexcomp type="direct", dim=2`).
- **Deformable cloth & contact physics**: The towel is modeled as an elastic shell (`elastic2d="both"`, stretching and bending stiffness with Rayleigh damping and `selfcollide="auto"`). Contact uses 4D frictional cones (`condim=4`) with distinct material priorities for finger-on-towel, towel-on-table, and towel-on-towel self-friction.
- **Pure contact-driven robot actuation**: Both 6-DOF YAM arms and their parallel linear grippers are driven strictly by joint position actuators (`kp, kv`) with robot-only gravity compensation (`qfrc_bias` on robot DOFs) linearly interpolated across substeps of `robot.npz`. No welds, attachments, or rule-based forces act on the towel; grasps succeed and hold solely when closing beveled pads buckle and clamp the fabric via normal force and Coulomb friction.
- **Masks & rendering**: Each frame's visible towel silhouette (`OUT/masks.npz`) is read from MuJoCo's z-buffered segmentation pass (`mjOBJ_FLEX`), capturing both cloth self-folding and 3D occlusion by the arms, wrist cameras, and wrist cables. With `--render`, `first.png` is UV-unwarped onto the towel mesh and inpainted onto the 3D table plane to render `camera.mp4` (recorded viewpoint) and `novel.mp4` (elevated diagonal studio viewpoint) at 10 fps.

## What Was Fitted
Using only the three `dev` episodes of the fixed scene:
1. **YAM arm kinematics**: Exact link offsets (`[0.020, 0, 0.104]`, `[-0.264, 0, 0]`, `[0.245, 0, 0.060]`, `[0.074, 0, 0]`, `[0.170, 0, 0]` m) and joint axes (`+Z, +Y, -Y, -Y, -Z, +X`), fitted to $<10^{-15}\text{ m}$ against `hand` in `robot.npz`, with wrist roll sign verified against gripper/camera roll in the videos.
2. **Camera & arm base poses**: Fixed pinhole intrinsics ($f = 325.4\text{ px}$, $c_x = 295.1$, $c_y = 305.0$), camera pose, and 6-DOF poses of the left and right arm bases ($0.628\text{ m}$ baseline), calibrated jointly from 3D-2D pinch/joint landmarks, six table-contact height constraints ($Z \approx 0$), the central table seam, and towel rectangle homographies.
3. **Material & geometry parameters**: Towel areal density ($0.22\text{ kg/m}^2$), shell modulus ($E = 4.0\text{ kPa}$), bending thickness ($2.2\text{ mm}$), Rayleigh damping ($0.024$), friction coefficients ($\mu_{\text{table}} = 1.20$, $\mu_{\text{self}} = 0.60$, $\mu_{\text{finger}} = 3.8$), beveled inner jaw collision pads (`group=3`), and capsule/box visual link + USB-C wrist cable occlusion geometry (`group=0`). On `dev`, this achieves ~1.5 px mean silhouette error (`skill = 0.872`).

## Limitations
- **Mesh resolution**: A ~29 mm grid (~430 vertices) keeps single-thread runtime well under the 180 s limit (~60 s without `--render`, ~100 s with `--render`) but cannot resolve sub-centimeter wrinkles or thick stitched hems.
- **Elastic shell vs. woven cotton**: Linear isotropic shell elasticity lacks plastic crease memory and anisotropic weave shear, so folded flaps can spring back or curl by ~1–2 cm relative to real waffle-weave cotton.
- **Approximate link & cable shapes**: Robot links and the flexible wrist USB-C cable loop are approximated with rigid boxes/capsules on the wrist body rather than exact CAD meshes and dynamic cable physics, leaving ~0.5–1.5 px occlusion error when an arm crosses closely over the towel.
- **Flat-start assumption**: Fitting the initial mesh by ray-plane intersection assumes the towel starts flat on the table in frame 0 rather than pre-folded or bunched in 3D.
