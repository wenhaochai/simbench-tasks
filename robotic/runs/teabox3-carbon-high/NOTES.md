# Simulator Notes

## How the Simulator Works
`sim.py` builds and steps a forward 3D rigid-body model of the scene in MuJoCo (`timestep = 2 ms`, `implicitfast` integrator, elliptic friction cones):

1. **Initial Pose Fit (`t = 0`)**: From `IN/first.png` and `IN/mask_door.png`, SVD line fitting extracts the perspective quadrilateral of the upper door panel and (when visible below it) the lower cyan door panel. Nonlinear PnP least-squares against the calibrated static camera recovers the initial 3D table pose `(x_box, y_box, yaw_box, door_angle_0)` before simulation starts.
2. **Free-Moving Box, Bistable Hopper Door & Flexible Loop**:
   - The wooden tea box (`32.3 x 8.6 x 20.2 cm`) rests freely (`freejoint`) on the `Z = 0` table via four bottom contact pads, enabling 3D sliding, clockwise/counter-clockwise yaw pivoting, and forward tipping under contact and gravity.
   - Inside the upper opening, the L-shaped 3-compartment tilt-out bin (`door_panel` + inner MDF cheeks/dividers) turns on a bottom horizontal hinge (`0°` to `60.0°` stop) with `±1.5 mm` pin clearance (`pin_x`, `pin_z`) against top/side frame surfaces (`roof_catch`, `jam_sideL/R`). Because the L-shaped bin's center of mass sits behind the hinge (`alpha_com = 53.5°`), gravity creates a natural bistable potential: released below `~53.5°`, the door falls shut (`0°`); pulled past `~53.5°`, gravity holds it open at `60.0°`.
   - The white woven D-loop handle is an unactuated 2-link flexible strap (`loop_pitch`, `loop_yaw`, `loop_flex`): stiff in lateral shear and tensile pull, while bending freely at the fingertip edge so pinching transmits pull force without artificial wrench torque.
3. **Actuated Robot & Single-Run Rollout**: The 5-DOF Moss arm (`j0..j4`) and 2-finger gripper (`jf_L`, `jf_R`) are driven solely by position actuators linearly tracking `robot.npz`. All object motion arises strictly from MuJoCo contact, dry friction, internal passive springs/limits, and gravity in one forward run from frame `0` to `N - 1`. Door masks (`OUT/masks.npz['door']`) come directly from MuJoCo's geom segmentation buffer (capturing occlusions by the box wall, gripper, and hanging loop); `--render` streams 10 fps `camera.mp4` and `novel.mp4`.

## What Was Fitted
- **Camera & Arm Kinematics (Multi-View Bundle Adjustment)**: Camera `fovy = 37.95°` and extrinsics; shoulder height/offset (`z1 = 73.5 mm`, `f1 = 3.1 mm`), link lengths (`L1 = 135 mm`, `L2 = 133 mm`), wrist L-bracket offset (`51.9 mm` normal, `25 mm` lateral, `L_tip = 128.8 mm`), joint zero offsets, and linear jaw linkage (`0.85 * gripper - 4.20°`).
- **Box & Contact Parameters**: Box/door dimensions, loop position (`53%` width, `21.2 mm` length), table friction (`mu_table = 0.18`, `mu_torsion = 0.001`), grip friction (`1.8`), frame jam friction (`0.90`), bin CoM angle (`53.5°`), open stop (`60.0°`), and hinge damping (`0.029 N·m·s/rad`).

## What Is Wrong With It
- **2-Link Strap Approximation**: Two rigid links approximate the woven fabric loop, so extreme off-axis twisting or edge hooking can differ slightly from continuous ribbon cloth mechanics.
- **Regularized Coulomb Table Friction**: Uniform regularized friction slightly smooths sharp stick-slip tipping transients during brief upward tugs compared to real wood-on-desk stiction.
- **Procedural Visual Assets**: `--render` uses deterministic procedural wood/cyan textures and simplified room props rather than full room photogrammetry.
