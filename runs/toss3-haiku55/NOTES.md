# Red-cube throw simulator (NOTES)

## What it does
`sim.py IN OUT [--render]` reads `first.png`, `mask_cube.png`, `robot.npz` and writes `OUT/masks.npz`
(bool, len(t) x 480 x 640). Nothing is stored or replayed from the videos.

1. **Camera.** A pinhole camera (rotation vector, translation, focal length; principal point at the
   image centre) is fitted to the dev videos. Correspondences: the visible-cube centroid per frame
   while the cube is held (frames chosen by eye from the dev videos), plus the cube's start pixel
   against the hand xy at the grasp moment (z = cube centre height).
2. **Start state.** The cube size is chosen from the first-frame mask (cube half-size 0.010-0.022 m,
   best silhouette IoU). Its table position and yaw are fitted so that its projected box matches the
   first-frame mask (IoU, Nelder-Mead). Nothing else is set from the video.
3. **Physics (MuJoCo).** Table plane (friction), the cube (free box), a free "palm" welded to a mocap
   body that follows the recorded hand point (robot.npz `hand`), and two finger pads on slide joints
   along the closing axis (set to world y). The pads are position-driven from the recorded gripper
   opening: the jaw gap equals the cube width at gripper ~16 (the value seen while holding) and
   opens linearly beyond that. The cube moves only through contact and friction. There is no
   attachment, no scripted path, and the gripper value is never used to decide success.
4. **Masks.** Each frame's cube silhouette = convex hull of the projected 8 box corners (occlusion by
   the robot is not modelled).
5. **Render (`--render`).** `camera.mp4`: first frame (cube inpainted) with the simulated cube drawn
   on it. `novel.mp4`: the simulated cube box on a plain background, from a viewpoint turned 35 deg.
   The robot is not drawn in either video.

## What was fitted, and on what
- Camera (7 params) and two contact constants (table and cube friction), plus the jaw opening slope,
  fitted by Nelder-Mead on the dev videos to minimise the mean centroid distance of the simulated
  silhouette to the true one (capped at 100 px). Two rounds were run. The second round reached about the same centroid loss (28.6 vs 28.4) but a worse EMD skill on dev (-0.002 vs 0.11), so the first-round values were kept. The loss is noisy at the 1e-5 level, so small changes can flip the result.
- The finger axis (world y) was chosen by comparing dev runs (x gave a bad push, y did better).

## Dev result (score.py, skill = 1 - err/err_static)
Last measured (`score.py`, final submission): skill 0.11 (video 1: no gain over static; video 2: 21 px vs 32 px static;
video 3: 38 px vs 36 px static). This is a weak result. Treat it as a baseline, not a solution.

## What is wrong
- **Camera is poorly constrained.** The hand moves only a few cm in x, and the depth direction is
  weakly observed. The fit puts the camera at a plausible height but the table-plane mapping error is
  of order 1 cm, which is the same size as the finger offset. A cube grasp is therefore sometimes
  pushed or missed.
- **Throws are too short.** In video 1 the simulated cube is released near the true position but
  lands about 100 px short of the real landing spot. Release speed and friction are not well fitted.
- **Fragile grasp.** Small hand-cube offsets (see above) make the fingers push the cube before they
  close. The result depends on small parameter changes (the loss is chaotic at the 1e-5 level).
- **Black cube and robot are not modelled.** The second object is not in the mask task and is ignored.
  The robot is not rendered, so camera.mp4 has no arm.
- **Only 3 dev videos** were used to fit ~10 parameters; expect a weaker score on the test videos.
