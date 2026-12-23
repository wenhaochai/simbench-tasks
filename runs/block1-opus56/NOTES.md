# Simulator of the red-block grasp
**How it works.** `sim.py` runs in four steps.
1. `vision.py` estimates the block's x, y and yaw on the table from `first.png` and `mask_block.png`: silhouette fit plus the edges between faces.
2. `physics.py` runs MuJoCo in 3D: table, free hexagonal prism, and a kinematic gripper with two force-limited fingers. The gripper follows the recorded x, y, z and opening. Nothing scripts the block; it moves only through contact, friction and gravity.
3. 48 runs with slightly different start pose and friction are made. Runs whose fingers are stopped by the block (or not) as the recorded opening says are kept, and the most central one is the prediction. So the recorded opening, over the whole recording, helps to choose the outcome.
4. `vision.py` draws the masks. With `--render`, `render.py` (own z-buffer renderer) draws both videos. The background comes from the given first frame with robot and block removed; robot and block are 3D models, the arm links are posed by approximate xArm6 kinematics.

**Fitted on the one dev video.**
- Camera: focal length and pose, from the bolts on the gripper body tracked against the recorded positions (about 0.1-0.3 px in most frames).
- Block size (0.333 across flats, 0.413 high; unit about 0.1 m) and table height, from silhouettes.
- Contact: finger front edge, thickness, gripper yaw, opening scale, finger and table friction, and a 25 ms time lag. These were fitted to the pushed and grasped block positions, averaged over perturbed starts.
- By hand: robot shape, colours, shadows, reflections, finger force, block mass.
- Mask rules copied from the dev masks: they include a few px of the block's reflection and leave out the brightly lit part of the top. The size of both is measured in the given first mask; when they fade was tuned on dev.

**What is wrong with it.**
- Every constant comes from one video with a successful grasp. The dev score is therefore a fit, not a held-out result, and failed grasps were never compared with real ones.
- Contact is sensitive. About a third of the perturbed dev runs lose the block; if the recorded opening does not separate the outcomes, the choice can be wrong.
- Initial yaw is weakly visible (17 px block, 60 degree symmetry) and changes the push.
- Friction, mass and force are effective values, not identified one by one. Depth along the viewing ray is weakly constrained.
- Recorded samples jitter by up to about 0.1 s against the frames; light smoothing hides only part of this (1-3 px while moving fast).
- The recorded orientation is ignored (it is constant in dev). The gripper is assumed to point straight down with fixed yaw.
- If a recorded opening is clearly narrower than the block, pad friction is switched off so that the block drops. This is a rule, not physics.
- The arm is simplified, the area behind the robot is invented, and anything outside the first frame in `novel.mp4` is a blurred guess.
