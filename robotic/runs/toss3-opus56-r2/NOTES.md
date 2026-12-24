# Simulator of the SO-100 cube throw

**How it works.** `sim.py` runs one MuJoCo simulation (1 ms steps, elliptic friction cones) from the first frame to the last.
- *Robot*: the public SO-100 kinematic chain, typed in from memory and checked against `hand` (agreement < 1 µm). The recorded joints, interpolated, move the arm bodies. The moving jaw is a real hinge: a servo with limited torque that follows the recorded opening (minus a small constant squeeze). Finger pads are boxes.
- *Cubes*: free rigid bodies (red 30 mm, black 20 mm). Only contact, friction and gravity act on them. Nothing is attached, steered, switched or corrected; whether a grasp holds is decided by the contacts alone.
- *Start state*: x, y and yaw of the red cube from `mask_cube.png`, of the black cube from the dark blob in `first.png` (if there is one), both resting on the table.
- *Masks*: exact z-buffer of the red cube, hidden by the hand and the black cube, from the same single run.
- *Pictures* (`render.py`): the empty scene is `first.png` of the same case with robot and cubes painted out; robot, cubes, soft shadows, reflection and motion blur are drawn from the simulated poses. `novel.mp4` shows the same run from a high view in front of the robot; the table and wall there are the first frame projected on two planes. No frame of a dev video is stored.

**What was fitted on the three dev videos.**
- `calib.json`: camera (focal length, pose), constant joint offsets, gripper scale, the delay of the video against the joint record (1.45 frames), from about 1700 feature tracks on the arm plus the outlines of resting cubes, with the table at z = 0; and the positions of the printed dots (pictures only).
- `params.json`: finger pad position/size/friction, squeeze and torque limit of the jaw, small extra time shifts, table friction, contact stiffness/damping, cube–cube friction. They were fitted with CMA-ES on the cube silhouettes. Each candidate ran with small random changes of the start pose and parameters, to prefer values that work on average and not by luck. The same values are used for every case.

**Result on dev** (the data it was fitted on): skill 0.85 (mean error 10.9, 4.2 and 1.8 px); 0.84 on average over runs with slightly changed start and parameters. In dev 1 the red cube should slide past behind the black one; here it hits it, pushes it a little and stops beside it.

**What is wrong with it.**
- With larger errors (start off by 2 mm, joints by 0.5°) the simulated grasp fails in about 5 % of trials, mostly with the dev 3 motion.
- A tumbling cube is chaotic: rounding errors alone grow to about 1 cm at rest. The throw and rough landing place are predictable, the last tumble and final yaw often are not. All three dev videos were used for fitting, so scores on new videos will probably be lower than on dev.
- The arm model misses the image by 2–3 px in some poses (backlash and sag are only constant offsets), and by more in fast swings.
- Finger pads are plain rigid boxes; the real ones are ribbed and slightly soft. The fitted pad position partly makes up for errors of the arm model, so single values should not be read as measurements. Table friction came out low (about 0.1).
- The arm's shape is drawn by hand from measured outlines; upper arm and base are rough because the camera hardly sees them. In `novel.mp4`, whatever the camera never saw is plain colour.
