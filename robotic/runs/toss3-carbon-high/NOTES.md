# SO-100 Cube-Throw Scene Simulator (`sim.py`)

## How the Simulator Works
1. **First-Frame 3D Pose Estimation (No Stored Images/Videos)**:
   - From `IN/mask_cube.png`, the initial resting 3D pose `(x, y, yaw)` of the red cube on the calibrated table plane `z = z_table` is estimated by back-projecting the mask centroid for an initial guess, followed by Nelder-Mead optimization of the projected 3D convex hull against a signed Euclidean distance field + symmetric XOR loss.
   - From `IN/first.png`, any standing black cube is detected without a stored background image: we render the initial robot silhouette from `joints[0], gripper[0]` in MuJoCo to mask out the arm's dark servos, threshold low-saturation dark pixels below the table horizon (`v >= 312`), extract compact connected components, and fit the 3D pose `(x, y, yaw)` of the black cube (`dev/2` cleanly yields `None`; border-clipped cubes such as `dev/3` fit via visible ROI overlap).
2. **Rigid-Body Contact Dynamics (MuJoCo 4.2)**:
   - The scene is simulated in one continuous forward run from `t[0]` to `t[-1]` at `dt = 0.5 ms` using MuJoCo's `implicitfast` integrator and full elliptic friction cones (`cone="elliptic"`, `condim="4"`, torsional and rolling friction).
   - `robot.npz` drives **only** the 6 robot actuators (`5` arm joints + `1` moving-jaw hinge) via natural cubic-spline interpolation with velocity feedforward (`ctrl = q(t - t_delay) + (kv/kp) * q_dot(t - t_delay)`) and realistic STS3215 servo torque limits (`forcerange`).
   - All red-cube and black-cube motion arises strictly from physical contact forces, friction, restitution, and gravity (`9.80665 m/s^2`). No attachments, welds, script rules, gripper-threshold conditionals, or trajectory post-corrections are used.
3. **Occlusion-Aware Masks & Dual-View Rendering**:
   - At each frame timestamp `t[i]`, MuJoCo OpenGL segmentation rendering from the calibrated static camera extracts the visible pixels of `red_cube_geom`, naturally accounting for dynamic occlusions by both robot fingers and any black cube (`OUT/masks.npz['cube']`).
   - With `--render`, the simulator procedurally generates the 3D table texture (including the 47 photogrammetry ring targets on `z = z_table`), samples ambient wall/table color tone from unoccluded corners of `first.png`, and encodes 30 fps H.264 MP4 videos from the recorded camera (`OUT/camera.mp4`) and an elevated 3/4 studio overview (`OUT/novel.mp4`).

## What Was Fitted (on `dev/1..3`)
- **Kinematics & Gripper Calibration**: Exact SO-100 5-DOF link offsets and axes fitted to `robot.npz['hand']` (56 nm residual); STS3215 gripper mapping `theta_deg = 1.265625 * gripper` (`1440/4096 * 360 deg` full range, parallel pads at `gripper = 16.11`), inner pad plane `cz_loc = 15.5 mm`, pivot offset `27.5 mm`, and `0.8 mm` elastic pad preload.
- **Camera & Metric Geometry**: Pinhole intrinsics (`f = 606.97 px`, principal point `(320, 240)`), camera pose `(R_cam, cam_pos)` refined on multi-frame MuJoCo robot silhouettes + `3.5 deg` base-yaw alignment, table height `z_table = 9.56 mm`, cube side lengths `L_red = 28.59 mm` and `L_black = 18.88 mm`, and `47` table ring coordinates.
- **Contact & Sensor Timing**: Direct spring-damper table contact `solref = (-5500, -28)` for realistic bounce restitution (`e ~ 0.5`), sliding friction `mu_table = 0.21`, jaw friction `mu_jaw = 1.15`, and USB camera-to-serial bus latency `t_delay = 25 ms`.

## Limitations (What Is Wrong With It)
- **Chaotic Corner-Impact Sensitivity**: When a spinning cube strikes the table near a corner/edge at ~0.8 m/s, sub-degree release orientation errors can flip which edge catches first. In `dev/1`, the real cube's first bounce kicks slightly further away from the camera (`+X`) and grazes behind the black cube, whereas our simulated cube lands slightly closer (`-X`) against the black cube (~10.2 px mean error on `dev/1` vs ~3.5 px on `dev/2` and `dev/3`).
- **Rigid Approximate Jaw Pads**: The 3D-printed SO-100 fingers are modeled with rigid box + beveled-capsule collision pads rather than full compliant CAD meshes, and non- colliding jaw/table bitmasks are used so deep grasps (`dev/2`) do not snag the infinite table plane.
- **Simplified Visual Appearance**: Visual links approximate the SO-100 CAD meshes with composite primitives, lack motion blur, and sample single- bounce directional shadows rather than full global illumination.
