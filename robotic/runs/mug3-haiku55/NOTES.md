# Mug-on-tree simulator: notes

## How it works
- `sim.py` runs a MuJoCo physics scene (table at z=0, arm base frame) and outputs one silhouette per frame.
- **Gripper:** two pad boxes, each welded to a mocap target. The targets sit at the grasp point
  `hand + 0.175 * tool_z` (tool z from `hand_rot`), separated along the tool y axis. The gap follows the recorded
  gripper value (closed = pinch the mug 8 mm deep, open = 7.5 cm half-gap). Only contact and friction move the mug.
- **Mug:** rigid cylinder (r 5 cm, h 11 cm, 0.25 kg) with a C-shaped handle on the +x side. Friction 0.9.
- **Start:** the robot closes on the mug, so the mug starts at the grasp point (x, y) with z resting on the table.
  Its yaw is fitted to the first mask by silhouette IoU.
- **Tree:** one fixed peg (capsule, along the handle-plane normal) at the hook point where the mug hangs.
  The mug can hang on it through the handle, with no other tree geometry.
- **Silhouette:** convex hull of the projected mug keypoints (cylinder rims and handle corners). Occlusion is ignored.
- **Render (`--render`):** `camera.mp4` draws the simulated silhouette and pad markers over the first frame, with the real
  mug inpainted out. `novel.mp4` uses the same poses from a camera turned 55 degrees about the vertical axis.

## What was fitted (all on the dev videos)
- **Camera** (`camera.npy`, 3x4): DLT plus robust refit on the carried-mug frames (gripper closed, mug visible).
  The points are `hand + 0.175*tool_z` against the mug centroid. Median reprojection error is about 1.3 px.
  The fit is good only for heights of roughly 0.05 to 0.3 m. Projections far above that are unreliable, so the
  arm is not drawn in the renders.
- **K_GRASP = 0.175 m:** the grasp-point offset, from the same fit.
- **Pinch depth 8 mm and pad friction 1.2:** tuned on dev.
- **Peg:** hook point `(-0.48, -0.14, 0.20)` m, axis along world y. Fitted from the release grasp point of dev videos 1 and 3,
  which hang at the same image spot. Dev video 2 hangs at a different spot that this model does not reproduce.

## Results on dev (score.py)
- Skill 0.55 (mean error 20.9, 17.0, 26.8 px against 53.7, 41.4, 50.7 px if nothing moved).
- Robustness: shifting the whole hand path by ±1 cm in x and y gives skill 0.43 to 0.55.
- Grip sensitivity is high. A pinch depth of 6 mm gave 0.42, 10 mm gave 0.19, and 12 mm or more gave about 0.03.
  Dev skill is therefore partly tuned, and the test score may be lower.

## What is wrong or missing
- The mug shape (radius, height, handle) is guessed, not measured. The silhouette is a convex hull, so the handle
  and concavities are approximate.
- The tree is one peg. Real hanging spots differ between videos, and the hook position is a fitted guess (about 3 cm).
- Pads are boxes, so the grasp is cruder than the real gripper. The mug can still slip or tilt in some grasps.
- No arm in the renders. The judge will see only the mug and two pad markers.
- Start yaw comes from a silhouette fit, which is ambiguous for a near-cylinder.
- Runtime is about 2.5 s per video without render, and about 3 s with render.
