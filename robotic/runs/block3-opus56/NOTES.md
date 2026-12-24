# Simulator of the block-grasp scene

**How it works.** `sim.py` runs `physics.py` (MuJoCo) and draws with `render.py` (own z-buffer renderer, no GPU/OpenGL).
1. The start pose (x, y, yaw) of the upright block is fitted to its red outline in `first.png`.
2. The recorded x, y, z drives the gripper body. The recorded opening sets the target of two force-limited finger motors, always `target = half gap - 2 mm`. This rule never looks at the block or at the outcome.
3. The block is a free rigid body: gravity, contact and Coulomb friction with table and fingers only. There is no weld, no attachment and no path correction. If the fingers miss it, it stays; if friction is too low, it slips.
4. One run is made. The mask is the rendered block minus what the robot covers.
5. Video: background taken from `first.png` (robot and block painted out, split into a table plane and a curtain plane), modelled robot, shadows and blurred table reflections. `novel.mp4` views the same run from about 48 degrees to the right and higher.

**What was fitted (on the three dev videos).**
- Camera: from six screw dots on the gripper housing tracked over all frames, against the recorded motion (typical residual 0.4 px). The images lag the state by about 0.15 frame, so the state is smoothed with a fixed 3-sample kernel.
- Block: hexagonal prism, 36 mm across flats, 44 mm high, from outlines on the table and in the gripper.
- Finger geometry, table height (30 mm in the robot frame), friction (finger 1.07, table 0.36) and squeeze: random search on the score, including runs with the block start shifted by 2 mm so that a lucky setting is not chosen. In a separate check with 4 mm shifts and changed friction or mass, all dev grasps still held.
- Mass (45 g) and motor stiffness and force limit are guesses, not measurements.
- Robot shape and colours: by eye.

**What is wrong with it.**
- All three dev videos are successful grasps, so failures were never seen: slip and miss behaviour is untested against real data.
- Dev 1 (a finger first pushes the block, which then slides between the fingers) is sensitive; the simulated block lags by up to about 6 px during the push. Its yaw there is less certain.
- Finger front edge, tip height and table height are partly confounded in one camera view. Fitted values are effective, not measured.
- In the real videos the held block seems to tilt by up to about 10 degrees; here the rigid flat pads keep it upright.
- The given masks include some of the block's reflection on the table. I do not imitate this, which costs about 1-2 px while the block stands on the table.
- The arm above the wrist is a rough shape with a fixed attitude, hidden areas of the background are invented, and light and reflections are approximations.
- The score on dev is a score on the data used for fitting; expect less on new videos.
