# Box simulator: notes

**Status: partial.** On the three dev cases the official scorer gives skill **0.119** (static box = 0). The box does not move in the simulation: the hand proxy never touches it, so the grasp, carry and drop are not reproduced. The gain comes from the box-silhouette start fit and from removing pixels the hand occludes.

## What `sim.py` does
- **Camera:** fixed pinhole model fitted to annotated flange positions and first-frame box silhouettes (f≈558 px, principal point at image centre, C≈(0.99,-0.80,0.26) m, rotation vector (1.12,0.91,0.04)).
- **Box start:** grid + Nelder-Mead fit of (x, y, yaw) on the table plane to `mask_box.png`, using the fitted box size 0.166 × 0.136 × 0.126 m and table height z=0.15 m in the base frame.
- **Physics (MuJoCo 4.2):** box is a free body with mass 0.106 kg, friction 0.76 against the table and 1.07 against the hand. Gravity and table contact act on it. No force, attachment or path rule is applied to the box.
- **Hand proxy:** kinematic capsules and a palm box, driven at each substep by the recorded flange pose (interpolated) and the 16 finger angles through a simple planar-flexion forward model. Parameters (finger bases, link lengths, radius, palm box, flexion sign, joint scale) come from a CMA-ES search against the dev masks.
- **Output:** masks are the box convex hull at each recorded time, minus pixels covered by the hand proxy. `--render` writes `camera.mp4` (first frame as background, box and hand drawn on top) and `novel.mp4` (a camera moved 75° around the table, grey table). The arm is not drawn.

## What is wrong
- **No grasp.** Contact counts show only box–table contacts. The silhouette-fitted box lies about 0.2 m to the side of the flange in the palm-normal direction, where the proxy fingers do not reach. A camera fitted with the box forced under the grasp position reaches only IoU 0.58, so the two sources disagree.
- **Hand kinematics are guessed.** The recorded distal joints reach 3–4.5 rad, which the planar model cannot reproduce. Fingertip fits to annotated tips gave 6–11 px rms with parameters at their bounds.
- **Camera is weak near the table.** Only flange points above the table were annotated.
- **Search results.** Searches that rewarded lift raised lift but lowered the official skill (0.079), so they were not used.
- **Render.** The arm is missing, and the hand is a rough black proxy.

## Next steps
Use the real xArm7/LEAP geometry, or measure fingertip positions over more frames, then re-fit the camera with table-plane points near the box and re-check contact before tuning friction and mass.
