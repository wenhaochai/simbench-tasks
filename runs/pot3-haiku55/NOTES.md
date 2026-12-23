# Pot-on-stove simulator: notes

## How it works
- `sim.py IN OUT [--render]`. The pot is a rigid cylinder (radius 1.5, half height 0.5 units; 1 unit = 0.1 m) on a table plane at height 0.9, with the pot's centre at rest at 1.4.
- The robot hand is three servo-driven slide joints (x, y, z), each a position actuator that follows the recorded `state[:, 0:3]` by linear interpolation. Two finger slides along y follow a gap set by the recorded opening (gap = 1.6 + 0.4·opening, so 4 is open, 0 is pinched on the pot). The hand has real velocity, so friction acts.
- The pot is a free body. It moves only through contact, friction and gravity (MuJoCo, 2 ms steps). Nothing attaches it to the hand, and the opening is not used to decide whether the grasp succeeds. Runs take about 2 s of compute.
- Start: the pot's first-frame mask centroid is mapped to the table plane through the camera (below). The mask shape is the first-frame mask.
- Output: each frame's pot centroid and yaw are mapped to the image. The first-frame mask is rotated and translated accordingly (the rotation is conjugated by the camera Jacobian).
- `--render`: `camera.mp4` is the first frame with the pot inpainted out and the pot pasted at its simulated pose (its colours come from the first frame), plus a grey dot at the hand's projected position. `novel.mp4` is a fixed perspective warp of `camera.mp4`. Both are 2D approximations.

## What I fitted (from the dev truth)
- Camera: an affine map image (u, v) ← robot (x, y, z), with a constant term, fitted by least squares to the pot centroid during the frames where the gripper was closed (57 frames). Including z cut the v-residual from 5.2 px to 0.7 px. The fitted coefficients are in `W`.
- Pot size: from the mask area and the fitted scale. Hand servo gains, finger gains, friction (mu 1) and pot mass (0.5 kg) were set by hand, not tuned on the score.

## Results
- Dev skill (in-sample, camera fitted on all three dev videos): 0.80. Mean errors 16.2, 9.5 and 3.3 px against 50.3, 68.8 and 26.2 px for "nothing moves".
- Leave-one-episode-out (camera fitted on two episodes, tested on the third): skill 0.69, 0.86 and 0.87. This is the better guide to the test.

## What is wrong or missing
- The camera is affine, so perspective and the pot's tilt are ignored. A pot that tips or falls into the sink is shown as a rigid flat silhouette.
- The silhouette is a fixed template from the first frame. It does not show occlusion by the arm, and the arm itself is not drawn.
- The render is not a real render: the robot is a dot, and `novel.mp4` is only a 2D warp of the same view. The judge will see this.
- The pot's yaw comes from its own contacts; I did not check that the sign of the rotation mapping is right beyond the score.
- Grasps depend on finger geometry and the fitted pot size. A test episode where the fingers miss the pot will show a pot that stays put, which is the physics the rules ask for, but the image mapping and the initial pot size were never checked against a real miss.
- The start pose is taken from the first-frame mask only; no start-state fitting beyond that was done.
