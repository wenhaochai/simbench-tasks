# Two arms tip a foam box: how the simulator works

`python sim.py IN OUT [--render]`. One run of a rigid-body simulation, from the first frame to the last, gives the masks and both videos.

1. **Start** (`startfit.py`). The box model is laid over `mask_foam.png` with 24 headings; the best four are refined by Gauss-Newton on the outline (dark robot pixels are ignored). Result: x, y, heading. The box starts flat and at rest.
2. **Physics** (`simcore.py`, MuJoCo, 2 ms steps). The box is one free rigid body of 18 convex foam parts (high left wall, lower right and near walls, notches, platform). Only gravity, contact and friction act on it. Each arm is a chain of 6 joints; a spring and damper with limited torque pulls every joint to the angle in `robot.npz`, so the arms give way when they press on the box, as the real ones do (2-4 cm). Fingertips, finger sides, gripper body, camera and side knobs can touch the box. There is no attachment and no rule for a grasp; `gripper_*` is not read, and nothing is corrected after the run.
3. **Masks and pictures** (`scene.py`, `raster.py`, `render.py`). Own z-buffer renderer. The mask is the part of the box that the arms do not hide. `camera.mp4` is the recorded camera, `novel.mp4` a low view from the front right, both of the same run.

**What was fitted, on the three dev videos (one set of values for every input)**
- Arm kinematics from joints and hand poses; camera, box shape and right arm position from outlines and arm pixels (about 1 px); time offset 24 ms.
- Physics, with CMA-ES on outlines and box corners over the whole video: friction of table, fingertips and finger sides on foam; foam density and centre of mass; stiffness, damping and torque limit of the joints; contact stiffness; a few mm of gripper shape and arm position. I kept the set that stayed best when parameters and start were changed a little at random, not the one with the best dev score (0.68).
- `table.png` is one still picture of the empty table, put together from dev frames. It is only the background; the surroundings come from `first.png`. No video is stored.

**What is wrong with it**
- Dev videos (`score.py`): 5.2, 10.5 and 5.6 px error, against 19.9, 19.1 and 17.7 px for a box that stays still: score 0.625. In 44 runs with small random changes: 0.65 on average, 0.52 at worst. The fit used these videos, so expect less on new ones.
- Video 2 is the worst: when the left finger slips, the real box falls flat, the simulated one stays propped up by the right gripper and is lifted again too early.
- Whether a finger catches a wall or slides over it can depend on 1-2 mm, so a small early error can change the rest of a run.
- The box is rigid. Real foam dents under the pointed tips, which then hold like a hook; a very high friction (tips 3.9, sides 2.5) stands in for that.
- The table contact is too soft for such a light box: its edge sinks up to 22 mm into the table where the arms press hardest. A stiff table did worse on the dev videos. The fitted torque limit is about twice the nominal one of the motors.
- The real box turns more about the vertical while it is lifted. The two fingers of a gripper are one closed shape.
- Arms are drawn from simple blocks, without cables and labels. Lamps and colours were set by eye.
