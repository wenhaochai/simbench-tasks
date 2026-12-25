# Mug-on-tree simulator: notes

## How it works
- `sim.py` builds a MuJoCo scene: table plane, the mug (cup cylinder + rectangular handle frame),
  the mug tree (vertical post and four pegs, static capsules), and a hand.
- The hand is a free body that tracks the recorded hand pose (`hand`, `hand_rot`) with a PD wrench
  (`xfrc_applied`, gravity compensated). Two slide-jointed finger boxes hang from it; each finger has a
  position servo whose target is set from the recorded gripper value (`-(0.11 - g)/2`, `+` for the other).
  The fingers therefore have real velocities, so friction acts on them.
- The mug is a free rigid body. It moves only by contact, friction and gravity. Nothing attaches it to
  the hand, and nothing moves it by rule. The gripper value only sets finger servo targets; it is not used
  to decide whether a grasp succeeds.
- The start pose (x, y, yaw) of the mug is fitted to `mask_mug.png` at run time: silhouette IoU of the
  mug outline (fixed shape, table height fixed) projected with the camera. The mask is rendered as the
  convex hull of the projected cup and handle outline, once per frame, from the simulated pose.
- `--render` also writes `camera.mp4` (first frame as background, real mug inpainted out, simulated mug
  and fingers on top) and `novel.mp4` (same simulated motion from a camera orbited 35 degrees, plain
  background, tree and fingers drawn).

## What was fitted (all on the three dev videos)
- Camera (pinhole, 9 parameters): fitted to the orange finger blobs (HSV threshold) at known hand poses,
  and checked against the carry-phase mug centroids (median 4 px).
- Mug shape and table height: silhouette IoU of the first-frame masks (median IoU about 0.9). Table top
  at z = 0.063 m in the base frame, cup radius 3.5 cm, height 6.9 cm, handle bar box.
- Tree: post base from a ray through the post foot onto the table; peg heights, directions and lengths
  from the image end points of the pegs.
- Calibration offsets: a global start-pose shift of (+0.015, 0) m applied to every video, and the finger
  x offset 0.005 m. Both were chosen by a grid on the dev score, not per video. They correct the table-plane
  position of the mug, which the camera fit does not pin down well.
- Dev score (official `score.py`): error 17.8 / 15.8 / 16.1 px against 53.7 / 41.4 / 50.7 px if nothing
  moved; skill 0.66.

## What is wrong
- The grasp is marginal. Small changes in finger offset, pad size, friction or servo gain flip a
  video between a good grasp (about 15 px) and a failed one (about 55 px, the mug never leaves the table).
  The values chosen are on a plateau, but that is not robust evidence.
- The mug slips down the pads during the carry (frames about 110 to 125 in video 1), and the simulated
  mug does not hang on the peg the real one hangs on. This is the largest error: the last 40 percent of
  frames score about 20 to 30 px against 8 to 13 px for the grasp and carry.
- The tree is approximate. Pegs are capsules fitted from image end points, so their 3D positions have
  depth uncertainty of several centimetres. The handle hook is not modelled as a closed loop.
- The mug is a solid cylinder plus a handle frame; the silhouette is the convex hull, so the hollow
  cup and the handle hole are not reproduced.
- Occlusion is not modelled: the real masks lose pixels behind the gripper and the tree; ours do not.
- The gripper body and the arm are not simulated, only the two fingers. The novel view is a rough
  drawing, not a photo-like render.
- Stronger finger servos (kp 1500 and up) made the grasp fail in all three videos; the chosen gain is
  400 with kv 4.
