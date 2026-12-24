# Simulator notes

## What it does
`sim.py IN OUT [--render]` builds a small MuJoCo scene every run:
- **Table**: infinite plane at z = `zt` (0 in base frame), friction `mu`.
- **Box**: one free rigid body, a cuboid with half extents `box_half`, gravity on. Its initial pose (x, y, yaw on the table) is fitted to `mask_box.png` by maximising the IoU of the projected box silhouette (coarse-to-fine grid search). Only the start state is fitted to the first frame.
- **Hand**: kinematic (mocap) colliders only. A palm box and 12 finger capsules (4 fingers x 3 segments) are placed from `hand` / `hand_rot` (flange pose, fingers along flange z) and `fingers` (joint angles, crude planar flexion model, thumb curls the other way). They push, friction-hold, or let go of the box through contact only. Nothing sets the box pose.
- **Camera**: pinhole, look-at model with `f`, `cam`, `tgt`; image centre as principal point. The box is drawn as the projected convex hull of its 8 corners.
- **Output masks**: projected box minus a projected hand occluder (capsules + palm hull), since truth is the visible part.
- **Render** (`--render`): `camera.mp4` = first frame with the box inpainted as background, box drawn as cardboard, hand colliders drawn dark grey. `novel.mp4` = same state from a camera rotated 40 deg about the vertical axis, on a plain background. These are schematic, not photoreal. The ghost of the real arm in frame 0 stays in the background of `camera.mp4`.

No video, no gripper opening, and no hand-driven box motion is used. Dev data were used only to fit global parameters (below).

## What was fitted (on dev/1-3)
1. **Camera and box size**, by Nelder-Mead on first-frame IoU (mean 0.91) plus a penalty pulling the initial box to base-frame xy (0.43, -0.03). That xy is where the hand sits when it grasps in all three videos. Without the penalty the camera put the box 0.3 m away from the grasp.
2. **Hand/friction parameters**, by Nelder-Mead and by hand on the dev skill score: palm height 0.05 m along flange z, finger radius 5 mm, finger curl sign -1, mu 1.5.

## Result on dev (score.py skill)
- Box held still (first-frame pose, the trivial baseline): skill 0 by definition.
- Current submission: skill +0.067 on dev (score.py) (per video, sim error vs. still-box error: v1 ~27 vs 27, v2 ~21 vs 22, v3 ~22 vs 27). The gain is almost all from v3.

## What is wrong
- **No real grasp.** At grasp time the fingertips sit at the box's top height and push it sideways (middle and ring fingers in contact, thumb not). The box never gets lifted, turned, or carried, so the large late motion (the box carried to a new place, turned, and dropped) is missing. Lifting is the main thing the score needs and this model does not do it.
- **Hand geometry is a guess.** The LEAP hand is replaced by a palm box and 4 planar 3-segment fingers placed from the flange (offsets, lengths, curl direction all fitted or guessed). The xArm7 flange-to-palm transform is also a guess. Only the hand pose is from the data.
- **Camera is weakly determined.** Only the first-frame box silhouettes and one grasp-position prior constrain it. Focal length, distance and box size trade off, so absolute scale is uncertain.
- **Occlusion** uses the same crude hand model; it is only approximate.
- **Render** is schematic; the novel view is not a faithful robot.

## Next steps
A real LEAP-hand model (URDF, joint limits, real finger geometry) and a proper hand-eye calibration from more frames would be the first things to do. Then a grasp-check on dev before any more parameter tuning.
