# Cup simulator (AgileX Piper, three cups)

## How it works
- `sim.py` builds a MuJoCo scene: a table plane and three free cups (upright cylinders, r = 0.048 m, h = 0.09 m, 30 g). Initial cup centres come from `mask_cups.png` (distance-transform peaks, back-projected to the table, pushed apart if they overlap).
- The gripper is two dynamic pads (boxes), each driven by three position actuators (kp = 300) toward a target. The target is the recorded hand point, shifted down by HAND_TO_CUP = 0.30 m, with the pads separated by the recorded finger opening (a command: pad half-separation = 0.046 + 0.475 (g - 0.06), so closed on a cup the pads press 1 cm into it).
- Cups move only through contact and friction with the pads and table. Nothing is attached to the gripper, no path is set by a rule, and the gripper opening is used only as a command, never to judge a grasp. The robot joints are not used.
- Output: `masks.npz` holds each cup's footprint (a disc of radius CUP_R, projected by the fitted camera) at each recorded frame, from one simulated run. With `--render`, `camera.mp4` draws the simulated cups over the first frame with the cups inpainted out (the robot is not drawn); `novel.mp4` is a perspective warp of that video, not a 3D re-render.

## What was fitted (from the three dev videos)
- Camera: an affine map from base-frame (x, y) to pixels, least squares over 150 pairs of (recorded hand position while a cup is carried, peak of the carried cup's silhouette). Median residual about 21 px. A full pinhole fit was degenerate (depth and hand offset traded off), so height is ignored in the projection.
- HAND_TO_CUP, PRESS, PAD_HALF_X, PAD_KP and the pad and cup contact stiffness were chosen by a sweep on the dev score. **This is tuned on the same three videos that score it.**

## Results on dev (score.py)
- Skill 0.396 (mean error 34.1, 33.9, 46.7 px; nothing-moves 64.8, 63.0, 62.7).
- Sensitivity: changing HAND_TO_CUP to 0.28 or 0.32, PRESS to 0.008 or 0.012, or cup friction to 0.7 or 1.5 moves the skill between about 0.03 and 0.4. Most of the gain depends on the grasp working, so expect a lower score on new videos.
- Runtime: about 3 s per video without render; about 3 s with render.

## What is wrong
- Cups are rendered as discs with an affine camera: no perspective, no tilt, no upside-down cup shape.
- The robot is not simulated, so robot occlusion of the cups is not modelled, and the robot is not drawn in the videos.
- Grasps are fragile. In some runs a pinched cup tips onto its side and rolls, and a neighbouring cup is knocked over (dev video 3, cup 1). Such a cup can leave the table and disappear from the silhouette. Adding rolling friction (condim 6) lowered the dev score, so it is not used.
- Cup dimensions, mass and friction are assumed (the radius comes from the disc size), not measured.
- The camera fit has about 21 px residual, which is a real limit on accuracy.
