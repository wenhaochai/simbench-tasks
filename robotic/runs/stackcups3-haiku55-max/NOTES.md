# Cup simulator: notes

## How it works
- **Start state.** The first-frame mask gives the three cups. k-means splits it into three
  blobs. Each blob centroid is back-projected onto the cup-centre plane (z = 0.172 m, base
  frame) to give the cup's table position. Cups that touch in the first frame are pushed
  apart to 2 R + 3 mm, so nothing overlaps at the start. Cups start upright.
- **Camera.** One fixed 3x4 projection `P`, pinhole with f = 2000 px and the principal point
  at the image centre. The grasp points fix the geometry: the tool point (hand position + 0.02 m
  along the approach axis) at the moment each cup is closed, against that cup's blob
  (9 pairs, about 5 px mean error). The cup-to-blob assignment came from a brute-force search.
  The focal length is not fixed by the grasp points (any f fits them), so I picked it on the
  first frames (IoU of the cup silhouettes with `mask_cups.png`, which rises with f and levels
  off above about 1500 px) and confirmed it on the dev score.
- **Physics (MuJoCo 4.2).** Three cups are convex-mesh cylinders (radius 32 mm, height 95 mm,
  mass 15 g, friction 0.8) on a table plane at z = 0.1245 m. The gripper is a dynamic body
  (freejoint) pulled by a stiff weld (solref 0.01) to a mocap target. The target follows the
  recorded hand position and orientation. Two finger pads (2 x 3 cm half sizes, 0.6 cm half
  thickness) are slide joints along the hand's y axis, driven by position servos (kp 150,
  2 N limit) to the recorded opening minus 3 mm. Only contact, friction, gravity and the
  table act on the cups. Nothing is attached or scripted, and no decision uses the gripper trace.
- **Silhouettes.** At each frame the cup geoms are read from MuJoCo. Their mesh vertices are
  projected with `P` and the convex hull is filled. One simulation covers the whole robot
  motion (about 3-5 s per video, single thread).
- **Rendering (`--render`).** `camera.mp4`: the first frame with the cups inpainted out, the
  simulated cups in white, and a rough gripper and arm drawn from the recorded pose.
  `novel.mp4`: the simulated cups and gripper from a viewpoint about 60 degrees to the side,
  on a plain grey table.
- **Failure guard.** If the physics diverges, the last valid silhouette is held for the rest
  of the run.

## What was fitted, and on what
- Camera `P` and f: dev videos only (grasp points, first-frame blobs and IoU).
- Tool offset 0.02 m: grid search on the homography residual.
- Cup radius 32 mm, pad size, squeeze 3 mm: small sweeps on the dev score, each checked with
  random 3 mm start-position errors (3 seeds). The score is sensitive: radius 30 mm gave 0.64,
  finger thickness 8 mm gave about 0, and squeeze 0 gave 0.55. The radius 32 mm gave 0.75 in
  all three seeds.

## Dev result
`score.py` skill: 0.752 (per-video mean error 16.3, 15.2, 15.7 px against 64.8, 63.0, 62.7 px
for "nothing moved"). Start errors of 3 mm (random) give 0.75 at radius 32 mm. The dev videos
were used for every choice above, so the test score will be lower.

## What is wrong
- Cups are cylinders. Real paper cups are frustums; a frustum tipped over during transport
  because the pads clamp its wide lower part.
- The grasp is fragile. Small changes in geometry or grip (finger thickness 8 mm, cup radius
  30 mm) can knock a cup over before the grasp. The dev runs do not show this, but test videos
  with other cup positions might.
- No arm model and no occlusion. The masks include cup pixels that the arm hides. A crude
  occluder (arm line plus palm and pads) lowered the dev score, so it is off (`OCCLUDE`).
- The arm in the rendered videos is a stick figure.
- Stacking: the top cup is released from the recorded height onto the two bottom cups. It
  settles on top in dev 1, but the real stack is not checked in detail.

## Things that did not work
- Mocap-driven fingers never lift a cup: MuJoCo gives mocap bodies zero velocity, so friction
  never drags the cup. The hand has to be a dynamic body welded to the target.
- Solver options (elliptic cone, impratio, more iterations, smaller time step) changed nothing.
- Torsional and rolling friction (condim 4 and 6) made the dev score worse.
- Stronger grip (kp 300, 4 N) broke every grasp. A weaker one (kp 75, 1.5 N) also did badly.
- Refining cup positions by silhouette IoU on the first frame moved cups by up to 2.4 cm, away
  from the grasp points. Rejected.
