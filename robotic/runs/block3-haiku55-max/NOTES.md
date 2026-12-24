# Grasp simulator: notes

**Run:** `python sim.py IN OUT [--render]`. Writes `OUT/masks.npz` (and with `--render` `camera.mp4`, `novel.mp4`). About 1 s per case without render and about 2 s with it.

## How it works
- **Camera (fixed, fitted).** A pinhole with rotation, translation, and focal 920 px, principal point at the image centre. It was fitted once to the visible block centroids of the holding frames in the three dev recordings (94 points, RMS 0.6 px). World units are the robot frame; the block centre is placed at the TCP at grasp (the gauge choice that the fit forces).
- **Block.** A rigid upright cylinder: radius 0.18 units, height 0.46, centre at rest height 0.155, mass 40 g, on a table at z = 0.155 − 0.23. Radius and height were chosen so that the projected silhouette area matches the first frames (about 420 px against 405–430 px), and so that the grip closes on the block.
- **Start.** The first-frame mask centroid is back-projected onto the plane of the block centre at rest height. The centroid is the same statistic the camera was fitted with, so this is consistent. The simulated silhouette centroid matches the truth within 0.2 px.
- **Gripper.** The hand is a dynamic body on three position-servoed slide joints. It follows the recorded TCP. Two finger pads sit on position servos and follow the recorded opening: the inner faces close to 1.5 mm inside the block radius at opening 3.4. A kinematic (mocap) hand was tried first and gave no friction at all, because the solver sees no velocity. So the hand is driven by servos.
- **Physics.** MuJoCo, timestep 1 ms. The block moves only through contact with the pads, the hand, and the table, plus friction and gravity. Nothing is attached, scripted, or corrected.
- **Mask.** Convex hull of the projected cylinder (top and bottom circles), filled. Occlusion by the hand and pads is not subtracted: testing showed that made the score worse (skill 0.95 without it, 0.93 with pad occlusion, 0.87 with hand occlusion).
- **Render (drawing only, does not feed the physics).** `camera.mp4` uses the first frame with the block and the white arm inpainted as background, and draws the block, the pads, and the hand over it; the arm is a stylised two-link limb, not a model of the robot. `novel.mp4` is a side view from +x on a plain grid, with the blue plates drawn from the first frame.

## What was tuned, and on what
Everything was tuned on the three dev recordings, so the dev score is optimistic. The tuned values are the grip servo gain (9000 N/m), pad friction (1.0), pad contact stiffness, pad half-width (0.025 units; 0.03 breaks dev case 1, which is pushed by the open pads during approach), and the block size. The camera and block size were fitted, not tuned by score.

## Results on dev (official `score.py`)
- Error (px): case 1 1.0, case 2 1.3, case 3 1.3. Nothing-moved baseline: 19.2, 27.3, 34.0.
- Skill 0.954.
- Sensitivity: skill stays between 0.91 and 0.96 for pad half-width 0.022–0.028, pad friction 0.8–1.2, block radius 0.17–0.19, grip gain 6000–12000 N/m.
- Camera, leave-one-episode-out: 0.8–1.6 px RMS on the held-out episode.

## What is wrong or uncertain
- **Gripper geometry is a guess.** Pad size, hand box position, and "TCP = block centre at grasp" are assumptions that fit the dev videos. A block more than about 0.2 units off the TCP in y is held only at the pad edge (tested with a y-shift of the whole path).
- **Slip in the grip.** During the lift the block sits about 0.07 units low in its grip, which costs 3–4 px late in the lift.
- **Silhouette size.** Predicted silhouettes are about 4% larger than the truth.
- **Camera.** Fitted on three episodes, and the depth direction (roughly world y) is weakly constrained. The test may move the block to a different depth than the dev episodes.
- **Pushing.** Dev case 1 is pushed about 6 cm during approach. The sim reproduces this only roughly, and pad width changes the outcome a lot.
- **Failed grasps** are not validated, since no dev case fails. A missed grasp leaves the block where it was (tested with the gripper never closing). But the grip is strong: a lift three times faster does not slip, so a slip-out failure is not reproduced unless the geometry misses the block.
- **Novel view and arm.** The novel view is geometrically right but has no arm. The camera-view arm is a stylised limb, not a model of the robot.
