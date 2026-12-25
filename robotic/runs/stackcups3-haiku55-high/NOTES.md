# Cup-stacking simulator: notes

Run: `python sim.py IN OUT [--render]`. Writes `OUT/masks.npz` (key `cups`, bool, len(t) x 480 x 640). With `--render`, also `OUT/camera.mp4` and `OUT/novel.mp4` (10 fps). Runtime is about 3 s without render and about 7 s with it (one CPU thread). Only numpy, scipy, opencv, mujoco and imageio-ffmpeg are used, and nothing is read from the dev data.

## How it works
1. **Camera (fixed, fitted offline).** Pinhole, principal point (320, 240), f = 574.6 px, pose as a rotation vector and translation. World = robot base frame (z up). The table plane is at z = 0.071 m.
2. **Start state (fitted to the first frame).** The three cups are surfaces of revolution, so yaw does not change the silhouette. Their (x, y) are fitted to `mask_cups.png` by IoU of projected silhouettes (k-means initialisation, then Nelder-Mead, 4 starts). Typical IoU is 0.91.
3. **Physics (MuJoCo).** Each cup is a rigid body: a frustum, closed end up, rim on the table (rim radius 0.037 m, closed-end radius 0.026 m, height 0.087 m, about 8 g). The gripper is a dynamic body with two finger pads on slide joints. It is welded to a mocap target that follows the recorded hand pose. The tool point is 0.086 m along the hand's approach axis. Finger position targets come from the recorded opening. Cups move only through contact, friction and gravity. Nothing is attached, and no cup path is scripted.
4. **Occlusion.** The truth shows only the visible cup area. The arm is approximated by two capsules (base to wrist, wrist to tip), projected with the camera. Their silhouette is removed from the predicted cups. This is a geometric model only.
5. **Rendering.** `camera.mp4` is the first frame with the cups inpainted out, with predicted cups and a simple dark arm drawn on top. `novel.mp4` uses a camera rotated 55 degrees about the table and the same predicted silhouettes, on a plain background.

## What was fitted, and how
- Camera and table height: joint fit of held-cup centroids, grasp positions and frame-0 silhouettes.
- Physics and geometry: 25 parameters (camera, table height, tool offset, cup geometry, friction, finger gain, hand and cup mass, occluder radii) fitted by Nelder-Mead on the three dev videos. The objective was mean (1 - IoU) of predicted versus true silhouettes, with the start state refitted per video.
- Leave-one-out check: parameters fitted on cases 1 and 2 scored 0.278 on case 3, against 0.246 in-sample and 0.472 for the starting values. So the dev score is somewhat optimistic.

## Results on dev (official score.py)
- Case 1: mean error 7.1 px (nothing moved: 64.8)
- Case 2: 7.5 px (63.0)
- Case 3: 7.9 px (62.7)
- Skill 0.882 (in-sample)

## Known problems
- The rendered arm is a crude capsule, not the real arm. The judge will see a black tube, not a Piper arm.
- Rendered cups are shaded white blobs. They do not show the rim or the closed end.
- Fine alignment is off by a few pixels, and the final stack sometimes differs in one cup's offset (case 3).
- The arm occluder is geometric and its radii are fitted, so occlusion errors remain where the real gripper is wide or rotated.
- The gripper's pads, grip force and release height are tuned, not measured. Grasps can fail for cup positions far from the dev layout; the test motion may differ.
- Calibration came from three videos. A different camera placement would need refitting.

## Checks done
- Idle robot: cups stay still (masks identical across frames).
- Truncated robot file: output length follows the input.
- Shifted hand path: cups respond physically and do not follow the input.
