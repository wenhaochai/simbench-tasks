# Build a simulator from one video
`dev/` has one real video of a robot scene, with the recorded motion of the robot. A robot arm (SO-100) picks up a piece of rope, which has knots and one black bead, and puts it down on a sheet of letter paper, twice or more. The camera does not move.
Write a simulator of the scene in `/work/submission/`. The test is another real video of the same scene, which you do not have: from its first frame and the recorded motion of the robot, your simulator must reproduce the video as closely as possible.

## What you have
`dev/`, in the format of the test:
- `video.mp4`: 640x480, 10 frames per second.
- `in/first.png`: the first frame. `in/mask_rope.png`: the rope in it (0 or 255).
- `in/robot.npz`: `t` (s) and the recorded robot motion, one row per frame. `joints` (frames, 5) in degrees and `gripper` (frames,), larger is more open, both as recorded; `hand` (frames, 3), the hand position x, y, z in the base frame of the arm in metres (z up, 0 = the plane the arm stands on), computed from the joints with the public model of the arm (the point between the finger tips, good to about 1 cm).
- `truth.npz`: `rope`, bool (frames, 480, 640), the visible part of the rope, bead included, in each frame.

`score.py` is the error measure.

## What to hand in
`/work/submission/sim.py`, run as `python sim.py IN OUT [--render]`.
- `IN` has `first.png`, `mask_rope.png` and `robot.npz` (the length can differ).
- Write `OUT/masks.npz` with `rope`, bool (len(t), 480, 640): the visible part of the rope, bead included, in each frame, as your simulator predicts it.
- With `--render`, also write `OUT/camera.mp4` (the whole video as the recorded camera sees it, robot included) and `OUT/novel.mp4` (the same motion from a clearly different viewpoint), 10 frames per second.
- `/work/submission/NOTES.md`: at most one page: how the simulator works, what you fitted, what is wrong with it.

Rules: the motion must come from a simulation of the scene that is driven by the robot's motion. Do not store or replay the video. Any engine is fine, also your own. The run has 180 s without `--render` and 600 s with it, one CPU thread, no network, and sees only `/work/submission` (read-only) and `IN`. Python with numpy, scipy, opencv, mujoco and imageio-ffmpeg is on the PATH, the same one as in the test.

## Score
1. Main: over the whole test video, how far the pixels of your silhouette must move on average to become the real one (place and turn both count; see `score.py`), against the same distance if nothing moved. 1 is a perfect copy and 0 is no better than if the rope stayed still.
2. Second: a judge looks at `camera.mp4` beside the real video, and at `novel.mp4`: the right objects, the right start, contact, motion, and outcome.
