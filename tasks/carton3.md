# Build a simulator from three videos
`dev/1`, `dev/2` and `dev/3` are three real videos of one robot scene, with the recorded motion of the robot. A robot arm (xArm7) with a four-finger hand (LEAP hand) picks up a cardboard box on a table, turns it over and lets go. The camera does not move.
Write a simulator of the scene in `/work/submission/`. The test is three other real videos of the same scene, which you do not have: from the first frame and the recorded motion of the robot, your simulator must reproduce each video as closely as possible.

## What you have
Each folder of `dev/`, in the format of the test:
- `video.mp4`: 640x480, 10 frames per second.
- `in/first.png`: the first frame. `in/mask_box.png`: the cardboard box in it (0 or 255).
- `in/robot.npz`: `t` (s) and the recorded robot motion, one row per frame. `joints` (frames, 7) of the arm in rad; `fingers` (frames, 16) in rad as recorded, four joints for each of the index, middle and ring finger and the thumb; `hand` (frames, 3) and `hand_rot` (frames, 3, 3), position and rotation matrix of the flange of the arm, to which the palm is screwed, x, y, z in metres in the base frame of the arm (z up), computed from the joints with the public model of the arm.
- `truth.npz`: `box`, bool (frames, 480, 640), the visible part of the box in each frame.

`score.py` is the error measure: `python score.py /task/dev OUT_DIR` scores `OUT_DIR/1/masks.npz`, `OUT_DIR/2/masks.npz` and `OUT_DIR/3/masks.npz`.

## What to hand in
`/work/submission/sim.py`, run as `python sim.py IN OUT [--render]`.
- `IN` has `first.png`, `mask_box.png` and `robot.npz` (the length can differ).
- Write `OUT/masks.npz` with `box`, bool (len(t), 480, 640): the visible part of the box in each frame, as your simulator predicts it.
- With `--render`, also write `OUT/camera.mp4` (the whole video as the recorded camera sees it, robot included) and `OUT/novel.mp4` (the same motion from a clearly different viewpoint), 10 frames per second.
- `/work/submission/NOTES.md`: at most one page: how the simulator works, what you fitted, what is wrong with it.

Physics rule: the object may move only through forces that your simulation computes: contact, friction, gravity and the inner forces of the material.
- `robot.npz` moves the bodies of the robot and nothing else. The robot acts on the object only by touching it. A grasp holds only if contact and friction hold it.
- Do not attach the object to the gripper, move it by a rule, or correct its path before or after the simulation. Do not use the recorded gripper opening to decide whether a grasp succeeded or to choose between runs.
- `masks.npz` shows one run of the simulation from the first frame to the last, not a mean or a mix of runs. The start state may be fitted to the first frame.
- We read the code and also run it with changed robot motions. A submission that breaks this rule fails.

Other rules: do not store or replay the videos. Any engine is fine, also your own. The run has 60 s without `--render` and 600 s with it, one CPU thread, no network, and sees only `/work/submission` (read-only) and `IN`. Python with numpy, scipy, opencv, mujoco and imageio-ffmpeg is on the PATH, the same one as in the test.

## Score
1. Main: over the three whole test videos, how far the pixels of your silhouette must move on average to become the real one (place and turn both count; see `score.py`), against the same distance if nothing moved. 1 is a perfect copy and 0 is no better than if the cardboard box stayed still.
2. Second: a judge looks at `camera.mp4` beside each real video, and at `novel.mp4`: the right objects, the right start, contact, motion, and outcome.
