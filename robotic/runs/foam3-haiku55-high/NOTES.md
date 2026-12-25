# Foam box simulator: notes

**How it works.** `sim.py` runs a rigid-body simulation in MuJoCo. The foam is a rigid two-piece body: a base slab (0.33 x 0.31 x 0.13 m) with a thin wall along its +y edge (0.10 m thick, 0.03 m high). It sits on a table plane at z = 0 with gravity. The two arms are two mocap fingertip points that follow the recorded hand paths (`hand`, `hand_rot`) through a fitted base transform for each arm and a fitted fingertip offset in the hand frame. The box moves only through contact, friction and gravity. Nothing attaches it to the gripper, and the recorded gripper opening is not used. Each frame is 50 substeps of 2 ms.

The start pose (x, y, yaw on the table) is fitted to `mask_foam.png` only, by IoU of the projected footprint. The box is rendered by projecting the convex hull of each piece through a pinhole camera (principal point at the image centre) and filling the result as the mask. The arms do not occlude the box in the prediction, which the truth does take into account.

**What is fitted (dev videos only).**
- Camera (focal length, rotation, translation) and both arm bases (x, y, yaw; z = 0 plus a fitted offset), plus per-arm fingertip offsets. These come from template tracking of the gripper tip in the three dev videos, followed by a least-squares fit. Median tracking error is roughly 5 to 12 px. Depth is poorly constrained by a single camera, which is the main source of error.
- Foam shape, friction, mass, finger radius and base height offsets come from CMA-ES on the dev silhouettes (IoU). The fitted mass is at its lower bound (0.05 kg) and the fitted friction is about 0.8. Both are likely compensating for other errors.

**Results.**
- In-sample dev EMD skill (all three cases, the model used in `sim.py`): **0.31**. Per case: 14.9 / 12.7 / 11.3 px against 19.9 / 19.1 / 17.7 px if nothing moves.
- Leave-one-case-out (the physics parameters fitted on two cases and tested on the third, with the camera and bases fixed): **+0.21 (case 1), +0.25 (case 2), −0.09 (case 3)**, mean about +0.12. Without the base-height offsets the same test gave −0.29, −0.00, −0.12. So the expected test skill is probably around 0.1, and it may be negative on some videos. The camera and calibration were fitted on tracks from all three cases, so these holdout numbers are still somewhat optimistic.
- Sanity checks: with the arms held still the box does not move. With the hand paths shifted 5 cm in y the box moves and the output stays finite. A 60-frame robot file runs.
- Runtime: about 0.5 s without `--render` and about 7 s with it.

**What is wrong.**
1. Depth. From one camera, the distance of each fingertip from the camera is poorly determined (focal length fits ranged from 211 to 619 px with similar residuals). A 5 cm depth error moves contact by several centimetres, and the simulated push then goes the wrong way. Several held-out runs tip the box to the wrong side.
2. Foam shape. Two boxes approximate the notched foam; the standing shape and the top-view silhouette are rough.
3. Gripper geometry. Each finger is a single sphere. The real gripper body, which may push the box, is not modelled.
4. Occlusion. Truth excludes pixels hidden by the arms; the prediction does not.
5. Mass and friction are poorly identified. The optimizer pushes mass to its bound.
6. `camera.mp4` shows the box and two dots for the fingertips, over the first frame with the foam removed, which still contains the initial robot. The arms do not move in it. `novel.mp4` is a plain background with the same box and dots, turned 35 degrees about the vertical axis.

**Ideas not done.** Fit depth from contact events (the box starts moving when a finger touches it) instead of from tracks alone. Model the gripper as a box or capsule aligned with `hand_rot`. Draw the arms as links from the bases in the render.
