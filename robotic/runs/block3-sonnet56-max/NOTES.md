# Block-grasp simulator

`python sim.py IN OUT [--render]`: about 1 s without `--render`, 30 s with it (50 frames), one CPU thread.

## How it works
1. **Start state** (`masks.py`). Upright hexagonal block on the table: x, y from the mask's top edge and centre, yaw from the face edges in `first.png`. The same frame sets how this mask segments the block (reflection, left-out pale top). Nothing else from the images enters the motion.
2. **Physics** (`physics.py`, MuJoCo, 1 ms). Table, free 30 g block, gripper base driven along the recorded pose, two fingers on 8 N servos that follow the jaw reading through one linear map. Fingers give way upwards under large force. Only contact, friction and gravity move the block: no attach rule, success test or path correction.
3. **Masks** (`raycast.py`, `robot_vis.py`). Ray-cast block behind gripper and arm, plus its table reflection and a model of the segmentation (blurred rim, pale or shadowed top). It changes which pixels count, never where the block is.
4. **Videos** (`render.py`). Background from `first.png` with robot and block filled in; in `novel.mp4` it lies on a table plane and a backdrop plane.

## Fitted, all on the three dev videos
- Camera (pinhole) and 42 ms time offset, from six screw holes on the gripper (0.36 px median).
- Gripper offset to the tool point, block size (34 x 44 mm), jaw map.
- Friction (table 0.3, pads 1.5), pad depth (44 mm), mask appearance constants, renderer shapes and colours.

## Accuracy
Dev score 0.986 (0.5, 0.4, 0.3 px). **This is not a test estimate**: nothing was held out.

Tolerance to gripper error, in simulation: dev 2 and 3 still lift at 2 cm sideways in any direction and mostly fail from 3 cm; 4 cm too high misses. Dev 1, where a finger pushes the block before grasping, is touchier: 40/40 lifts with 3 mm and 9° of start error, 12/14 with 4 mm and any yaw; some 1 cm shifts fail.

## What is wrong or unknown
- **No failed grasp was available**, so whether the simulator fails where the real robot fails is untested. Slipping out of the jaws is probably under-predicted.
- **Pad depth is uncertain.** Contact uses 44 mm, the masks fit best with 18 mm, and the camera cannot show it. At 30 mm the dev 1 grasp fails, so 44 mm may be hiding a camera or start error of about 1 cm. If so, marginal sideways grasps may succeed here and fail in reality.
- The push in dev 1 is up to 5 mm off until the jaws close.
- A block that starts lying down, or partly behind the robot, would be placed wrongly.
- The arm is a look-alike (two-link inverse kinematics) and only gripper and wrist collide. The background behind the robot's first pose is invented; `novel.mp4` is flat or plain where the camera saw nothing.
