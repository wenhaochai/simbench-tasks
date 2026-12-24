# Mug-on-tree simulator (UR5 and green mug)

Run: `python sim.py IN OUT [--render]`. Needs numpy, opencv, mujoco, imageio (ffmpeg). Runs in about 2 s (about 3.5 s with `--render`).

## How it works
- **Start state.** The mug's table position and handle direction are fitted to `mask_mug.png` by silhouette IoU
  (IoU about 0.92 on the dev first frames). The start search is centred on the mask's table point, so it does not depend on the dev positions.
- **Robot.** `hand` and `hand_rot` from `robot.npz` are interpolated and drive a mocap body. A free hand body
  follows it through a weld, so the fingers have real velocities (mocap-only children gave no friction).
  Two finger pads are slide joints on the hand, with position actuators limited to +-6 N. The gripper value only
  sets the pad separation (0.11 open, 0 closed). The pads are driven past the mug, so the force limit sets the grip
  and the mug centres itself between them. The gripper value is not used for any decision.
- **Mug.** Solid cylinder (radius 4.1 cm, height 9.2 cm, 0.25 kg) with a C-shaped handle made of capsules.
  Friction 0.9 (mug) and 1.0 (pads). It moves only through contact with the pads, the table and the tree, and gravity.
  Nothing is attached, moved by a rule or corrected. The pads ignore the handle (collision classes).
- **Tree.** Board, post and four dowels, static. Positions were read from the first frame through the camera.
- **Output.** `masks.npz`: the convex hull of the simulated mug outline (cylinder rims and handle), projected with the camera.
- **`--render`.** `camera.mp4` draws the mug, pads and a UR5 polyline (forward kinematics checked against the given flange) on the first frame with the mug inpainted out.
  `novel.mp4` draws the same motion from a viewpoint rotated 85 degrees, with the tree and a flat background.

## What was fitted (dev videos only)
- Camera, fixed for the scene: focal 507.6 px, centred principal point, rotation and translation. Fitted to the orange
  finger-pad centroids against the flange pose (median reprojection error about 5 px).
- Pad centre in the flange frame, TOOL_TIP = (-0.033, 0.057, 0.213) m. Set from the grasp geometry, then tuned on the dev skill.
  The skill is sensitive: 2 mm moves change it by about 0.03.
- Tree positions, from the first frame.

## Result on dev (score.py, all frames)
- Skill **0.70** (mean error 14.8, 12.7 and 15.5 px; if nothing moved, 53.7, 41.4 and 50.7 px).
- Errors are small until the release. The grasp, lift and carry of the mug track the video.

## What is wrong
- **Hanging is not reproduced.** After release the mug falls onto the board or table. In the video it hangs on a branch
  about 7 cm in front of the post. This is the largest error (about 40 to 50 px in the last quarter of each video).
  The simulated release point is about 5 cm too far from the post, and the handle does not reach a branch.
- The tree branch positions are rough (about 3 cm). A small grid over one branch's height and end point changed the dev skill by at most 0.01, because the mug never reached that branch.
- Pinch geometry is approximate: the real pads grip the top of the mug, with one pad inside its mouth. Here they grip at mid height.
- Occlusion by the gripper and arm is not modelled, but the truth excludes occluded pixels.
- Parameters were tuned on three videos, so they may not transfer well to other mug placements or motions.
