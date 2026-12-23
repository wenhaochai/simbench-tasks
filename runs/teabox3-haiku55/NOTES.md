# Door simulator: notes

Run: `python sim.py IN OUT [--render]`. Files: `sim.py` (the simulator, numpy + opencv only) and `params.json` (fitted constants).

## How it works
1. **Robot to gripper.** The gripper point in the image is a ridge regression on the five joints (linear) and sin/cos of joints 0-3 (`feats` in `sim.py`, weights `W` in `params.json`). It was fitted on the orange gripper segmented in the three dev videos. Leave-one-video-out error is about 10-15 px (median).
2. **Door geometry.** The upper door is a flat rectangle hinged on a fixed 3D axis, seen by a pinhole camera (focal length, hinge point, axis, in-plane direction, width, height: 13 numbers in `params.json["geo"]`). Its silhouette at hinge angle θ is the projected convex quad. Fitted to the dev masks by maximising IoU, with a free angle per frame.
3. **Start state.** The closed angle is chosen by IoU with the given `mask_door.png` (coarse 1° grid, then refined). Nothing else is taken from the first frame.
4. **Door dynamics.** One hinge DOF θ, integrated with 20 substeps per frame (dt 0.005 s, I = 1 in arbitrary units). Forces:
   - a bilateral spring contact (no contact damping): when the gripper point is within `r` (≈63 px) of a sample point on the door panel, a spring of stiffness `kc` pulls that panel point to the gripper point; the force is converted to a torque about the hinge;
   - a weak spring `ks` and damping `c` toward the closed state.
   No gravity term. The door moves only through this contact; nothing is attached to the gripper and the recorded gripper opening is not used.
5. **Output.** Each frame's silhouette is the projected quad at θ_k, written as `masks.npz`.

## Fitted
- Gripper regression `W` (ridge, λ = 0.1).
- Door geometry (IoU, Powell, 300 evals, 1/4 resolution).
- Dynamics `ks, c, kc, r`: first fitted to per-frame angle targets, then tuned on full-resolution IoU with Nelder-Mead (small gain).

## Results on dev (`score.py`)
- Skill **0.056** (mean error 42.3 / 22.7 / 18.6 px vs 42.8 / 26.5 / 19.6 px for "nothing moved"). This is a weak result.
- Frame 0 is good (about 6 px error). Error grows after the door opens (roughly frame 70 on): the predicted door opens less than the real one, and the 3D quad does not match the open-door shape.

## What is wrong
- The geometry is the main error. A single planar hinge fits the closed door, but the opened silhouette is not reproduced (IoU about 0.5-0.75 late in the video). A better model would need a proper camera calibration and a check of the hinge axis.
- The grasp model is crude. It works in image space with a depth-free lift to 3D, and no friction, slip or occlusion model. Contact is decided by distance only, so it can engage when the real gripper is not touching the door.
- The gripper position is a regression from joints fitted on three videos. It may not extrapolate to other motions.
- Occlusion by the arm is not modelled; the truth masks show the visible part only.
- `--render`: `camera.mp4` puts the first frame behind a warped copy of the door, with an orange dot at the gripper point. The arm is not drawn. `novel.mp4` is the same quad turned 35° about the vertical axis, flat-shaded. It is not a real second viewpoint of the scene.
- Tried and rejected: a constant gravity torque. It opened the door in the first second, before any contact. Removed, because it is a bias, not physics.
