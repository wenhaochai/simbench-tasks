# Build a simulator from one video
`dev/` has one real video of a robot scene, with the recorded motion of the robot. A robot arm holds a stick and pushes a red T-shaped block on a table. The camera does not move.
Write a simulator of the scene in `/work/submission/`. The test is another real video of the same scene, which you do not have: from its first frame and the recorded motion of the robot, your simulator must reproduce the video as closely as possible.

## What you have
`dev/`, in the format of the test:
- `video.mp4`: 320x240, 10 frames per second.
- `in/first.png`: the first frame. `in/mask_T.png`: the block in it (0 or 255).
- `in/robot.npz`: `t` (s) and the recorded robot motion, one row per frame. `tip` (frames, 2): the measured position (x, y) of the stick on the table in metres.
- `truth.npz`: `T`, bool (frames, 240, 320), the full silhouette of the block in each frame, also where the robot hides it.

`score.py` is the error measure.

## What to hand in
`/work/submission/sim.py`, run as `python sim.py IN OUT [--render]`.
- `IN` has `first.png`, `mask_T.png` and `robot.npz` (the length can differ).
- Write `OUT/masks.npz` with `T`, bool (len(t), 240, 320): the full silhouette of the block in each frame, also where the robot hides it, as your simulator predicts it.
- With `--render`, also write `OUT/camera.mp4` (the whole video as the recorded camera sees it, robot included) and `OUT/novel.mp4` (the same motion from a clearly different viewpoint), 10 frames per second.
- `/work/submission/NOTES.md`: at most one page: how the simulator works, what you fitted, what is wrong with it.

Rules: the motion must come from a simulation of the scene that is driven by the robot's motion. Do not store or replay the video. Any engine is fine, also your own. The run has 180 s without `--render` and 600 s with it, one CPU thread, no network, and sees only `/work/submission` (read-only) and `IN`. Python with numpy, scipy, opencv, mujoco and imageio-ffmpeg is on the PATH, the same one as in the test.

## Score
1. Main: over the whole test video, how far the pixels of your silhouette must move on average to become the real one (place and turn both count; see `score.py`), against the same distance if nothing moved. 1 is a perfect copy and 0 is no better than a block that stays still.
2. Second: a judge looks at `camera.mp4` beside the real video, and at `novel.mp4`: the right objects, the right start, contact, motion, and outcome.
