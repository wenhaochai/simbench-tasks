# Moss Tea-Box Simulator — Notes

## How the simulator works
`sim.py` runs a single continuous MuJoCo (`dt = 0.002 s`, `implicitfast`, elliptic friction cone) rigid-body rollout from frame 0 to `len(t) - 1`.

- **Start-pose fitting**: From `first.png` and `mask_door.png`, the simulator extracts the 4-corner quad of the upper door (convex hull polygon approximation with `minAreaRect` fallback) and, when cleanly visible directly below it, the cyan lower door quad. Multi-start bounded nonlinear least squares fits the resting table pose `(bx0, by0, yaw0)` on `Z = 0`, followed by direct mask-IoU Nelder–Mead refinement if the door touches an image border or is partially occluded.
- **Pure-physics simulation**: `robot.npz` drives only the 6 robot joint position actuators (`j0..j4`, `jaw`), linearly interpolated across substeps. The tea box moves freely on the table (`freejoint`), the upper tilt-out bin pivots on a limited hinge (`door_hinge`) with an offset COM creating gravity bistability (falling shut below `theta_tip`, resting open against `theta_max` above it), and the flexible fabric handle attaches via a 3-DOF ball joint plus an inward-buckling slide (`[-18.1 mm, 0]`) so approaching jaws do not push the box back while outward pulls remain taut. All box and door motion arises strictly from contact, Coulomb friction, gravity, and joint/material forces.
- **Outputs**: Each frame renders MuJoCo's geom-ID segmentation for `door_front` from the calibrated camera `cam` to produce `OUT/masks.npz` (`door`, `bool`, `(len(t), 480, 640)`), naturally capturing occlusion by the gripper, box walls, bin interior, and handle. With `--render`, the same rollout encodes `OUT/camera.mp4` and an elevated 3/4 `OUT/novel.mp4` at 10 fps (`libx264`).

## What was fitted
All calibration and physical parameters are fitted once on `dev/{1,2,3}` and fixed identically across all runs:
- **Camera & robot kinematics**: Fixed camera focal length (`fx = 499.8 px`), position, and orientation; Moss 5-DOF arm link offsets/lengths, joint signs/zero offsets, and single-moving-jaw gripper geometry and linear opening gain (`1.049 deg/unit`).
- **Box geometry**: Front-panel dimensions (`W = 17.21 cm`, upper door `Z = 11.51..20.71 cm`, lower door `Z = 1.16..10.04 cm`) anchored to `Z = 0`.
- **Shared physics**: Masses/COMs (`M_box = 0.687 kg`, `m_door = 0.233 kg`, `D_box = 14.0 cm`, `theta_tip = 45.6°`, `theta_max = 58.1°`), hinge friction/damping (`0.045 Nm`, `0.011 Nms/rad`), table sliding/torsional friction (`mu = 0.150`, `mu_spin = 0.004`), handle pose/length, and tapered jaw pads (`jaw_t = 5.1 mm`, `jaw_w = 11.0 mm`), chosen in a broad stable basin (`24/24` openings under ±10% physics perturbations; `19/21` under ±3 mm / ±1.5° start-pose shifts).
- **Dev score (`score.py`)**: overall **skill = 0.862** (mean EMD error `4.9 px`, `3.9 px`, `3.7 px` vs. static baselines `42.8 px`, `26.5 px`, `19.6 px`), reproducing pull-1 release/re-closing and pull-2 reopening in `dev/1` and opening in `dev/2` and `dev/3`.

## What is wrong with it
- **Closed-door box pitching**: Real upward pulls in `dev/2` and `dev/3` pitch the whole box `~7–12°` before the door opens. Because the modeled hinge uses uniform dry friction without a subtle closed-position detent, the simulated door begins opening slightly earlier and pitches less steeply in `dev/2`.
- **Residual slide/yaw drift**: Final box pose still differs slightly from reality (e.g., `dev/1` slides `+3.7 cm` vs. `+2.7 cm`; `dev/3` yaws `-6°` vs. `-12.7°`) due to approximating uneven wood-on-laminate contact with uniform flat-base Coulomb friction.
- **Rigid handle & smooth jaw approximation**: Modeling a deformable woven ribbon and serrated jaws as a ball+slide capsule and smooth pads remains sensitive to lateral/depth offsets beyond `~3–4 mm` near the jaw-opening clearance margin.
- **Simplified visuals**: Rendering uses untextured primitives without wood grain, cables, or background wall clutter.
