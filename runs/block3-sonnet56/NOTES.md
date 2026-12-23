# Block grasp simulator

## How it works
- `sim.py` fits the block's start (x, y, yaw) to `mask_block.png`, simulates, and writes the masks.
- Physics is MuJoCo (2 ms steps, gravity, elliptic friction cones). The block is a free hexagonal prism on a plane.
- The robot is a gripper base that follows `robot.npz` (position, and rotation relative to frame 0), with a housing box, a finger carriage box and two finger pads. Each finger is a simulated body on a force-limited servo aimed slightly inside half the recorded opening.
- Nothing acts on the block except contact, friction and gravity. There is no attachment, correction or success test.
- The mask is the block ray-projected with a z-buffer, with the gripper hiding what is in front of it.
- `--render`: own software renderer. The table and curtain come from `first.png` with the robot painted out. `novel.mp4` views the same states from about 50 degrees to the side.

## What was fitted (all on the three dev videos)
- Camera (pose, focal length): 10 screws tracked on the gripper face, median error 0.4 px. The leftover depth/offset freedom was fixed with the held block.
- About 17 physics and geometry numbers (`PAR` in `core.py`: block size and height, finger shape and offsets, grip force, frictions, time lag), by CMA-ES on the score, with jittered start positions so that grasps do not depend on a lucky start.

## Results
Dev skill 0.938 (mean error 2.1, 1.5, 1.5 px). This is a fit to those videos, so expect less on new ones. In 8 trials with the start jittered by a few mm, all grasps held (skill 0.93-0.95).
Changed motions behave sensibly: never closing, missing sideways or passing too high leaves the block; opening in the air drops it.

## What is wrong
- All three dev grasps succeed, so failed and marginal grasps are **not validated**. These are where a test video is most likely to go badly.
- Finger pads are about 4.6 cm deep, probably wider than the real ones. The fit likely uses this to make up for errors in the push in dev 1.
- Depth is weakly observed from one camera: table height and gripper offset in depth are estimates.
- The pushing phase is the least accurate part of the motion (dev 1).
- Rendering: the arm is a rough guess (not real kinematics, and it does not collide); flat shading, no real reflections; painted-out areas are blurred (e.g. the tape behind the gripper); the novel view only knows what one image showed.
