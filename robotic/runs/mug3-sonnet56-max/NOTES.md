# Mug-on-tree simulator

`python sim.py IN OUT [--render]`; about 6 s of CPU without rendering, 40-50 s with it (one thread).

## How it works
1. **Start state from the first frame** (`perceive.py`). Mug (x, y, yaw): best silhouette match to `mask_mug.png`.
   Tree (x, y, yaw): wood-colour blob for a coarse search, then the model outline is aligned with image edges.
2. **Physics** (`physics.py`, MuJoCo, 1 ms). The mug is a free body built from boxes (wall ring, handle) and a disc. The mat
   and tree are static. The flange follows the recording; the two fingers are slide joints with position actuators that track
   the recorded opening with at most 12 N, so they stall on the mug wall. The mug is grasped, turned, carried, threaded and
   released only by contact, friction and gravity. Nothing is attached or corrected, and there is one run per input.
3. **Images** (`raster.py`, `masks.py`, `video.py`). A numpy z-buffer draws tree, arm, gripper and mug from the fitted camera.
   `camera.mp4` draws the moving things over the first frame (mug painted out); `novel.mp4` is a full 3D view.

## What was fitted, all on the three dev videos (constants in `scene.py`, `physics.py`)
- **Camera**: pinhole (f = 363 px) and pose from >1000 detections of the screws on the finger mounts, plus the robot base.
- **Timing**: video frame i shows the robot 0.22 s earlier than `t[i]`, with a 4-frame sawtooth of -37/+45/-4/-4 ms.
- **Shapes**: finger profile and mug dimensions from silhouettes; mat height 12 mm; tree dimensions from pixel points.
- **Hanging peg**: one view cannot fix its depth, so height, elevation and azimuth were fitted to the pixels and to where the
  robot takes the handle. Then chosen for reliable threading: peg 3.5 mm sideways on the post, handle reaching 4.4 mm
  further for collisions than drawn, slimmer collision handle, grip torsion friction, low wood friction.

## Results on dev
`score.py` skill 0.97; mean error per video 1.3-1.5 px; all three mugs end up hanging. With the fitted start poses perturbed
(mug up to ±8 mm, ±7°; tree ±9 mm, ±3°) 18 of 18 runs still hung. With the gripper never closing or the path moved 5 cm the
mug stays put; opened early, it drops. These numbers are optimistic for new videos: the geometry and several physics settings
were chosen on these three. The start-pose fit on our own renders is within 2 mm and 1° (mug at any yaw, tree moved or turned).

## What is wrong
- Threading depends on a few millimetres. A tree far from the two dev places is untested against real video: the one-view
  peg geometry could be off there, and a missed peg costs most of the score for that video.
- During the carry the mug sits about 5 mm off in the gripper compared with the video (3-5 px over the worst stretches, single frames up to 13 px). The
  real fin-ray fingers bend; mine are rigid, and their sloped backs are thinner in collision than drawn. Moving the finger
  midline 3 mm from its screw calibration scored slightly better but dropped the mug in some perturbed runs, so it was not done.
- The tree cannot move. Only its pose is estimated; its shape is fixed.
- The dev masks count the peg and the handle openings as mug; mine show what the model says is visible.
- Rendering is flat-shaded, the arm is made of cylinders, `camera.mp4` keeps the first frame's lighting and shadows, and the
  painted-out spot where the mug stood looks smooth.
