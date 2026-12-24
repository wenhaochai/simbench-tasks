# Foam box simulator — notes

**How it works.** `sim.py` is a rigid-body model in MuJoCo.
- The foam box is a solid block (half sizes `BOX_HS`) on a table plane, with gravity, box–table friction `MU_T`, box–gripper friction `MU_P` and soft contacts (`SOLREF`, a foam-like contact time constant).
- Each gripper is a kinematic (mocap) sphere of radius `R_P` at the recorded hand point. The hand point is moved from the arm base frame into the world with a fitted base pose (`BASE_L`, `BASE_R`: x, y, z, yaw) and linearly interpolated between frames. The sphere centre is kept at least `R_P` above the table, since a gripper cannot pass through it.
- The box moves only through contact, friction and gravity. Nothing is attached or moved by a rule, the path is not corrected, and the gripper opening is not used.
- Start state: the box stands on the table and its (x, y, yaw) is fitted to `mask_foam.png` by maximising the IoU of its projected silhouette. This is done for every input.
- Camera: fixed pinhole camera (`CAM_C`, `CAM_T`, `CAM_F`, principal point at the image centre). The predicted mask is the projected convex hull of the 8 box corners (exact for a convex box), minus a rough stand-in for the arms (polylines from base via an elbow to the hand, 12 px thick), because the real mask shows only the visible part of the box.
- `--render`: `camera.mp4` is the first frame with the box and the arms inpainted out, then the simulated box and arms drawn on top. `novel.mp4` is the same motion from a camera turned 40° about the table centre and raised by 25%.

**What was fitted (once, on the three dev videos; the same numbers are used for every input).**
1. Camera pose and focal length: a static fit of the three first-frame masks (camera, box size and start poses by IoU, no physics), then refined with the physics.
2. Arm base poses, box half sizes, both friction coefficients, gripper radius and contact time constant: Nelder–Mead, then basin hopping on the mean (1 − IoU) over all frames of the three dev videos, with the start pose re-fitted in every evaluation as `sim.py` does.
3. Two changes made after looking at the dev results. (a) Stiff contacts (time constant 0.005 s) let the box be flung off the table in case 2 around frame 130 (a numerical launch, not real physics). Softer contacts (0.02 s) removed it: dev skill went from 0.20 to 0.35 before re-fitting. (b) The gripper is kept above the table (see above).

**Dev result (official `score.py`, in-sample).** Skill 0.369. Mean error per video 11.3 / 11.9 / 12.6 px, against 19.9 / 19.1 / 17.7 px for "nothing moves". Mean IoU with the truth is about 0.62, against 0.56 / 0.59 / 0.53 for "nothing moves". The fit has about 20 parameters on three videos, so the test score will be lower; treat 0.37 as an upper estimate.

**What is wrong / missing.**
- The first part of each video (until the grippers touch the box, about frames 0–50) is reproduced well. The tipping and the final state are not: the simulated box often ends lying flat, or standing but displaced by 15–30 px from the real position. This is the main error.
- The box is a solid convex block. The real foam has a notch and the convex silhouette overestimates it.
- The grippers are spheres at the finger-tip point. Their orientation (`hand_rot`) and the arm links are not used for contact, and the table is an infinite plane.
- The arm occlusion stand-in is approximate. Its settings change the dev score by less than 0.005, so they were left as they are.
- The fitted constants come from the dev videos only. Base z and camera were not checked against any other video, so the test may need different values.
- Run times on dev: about 1 s without `--render`, about 2 s with it (one BLAS thread, set in the code).
