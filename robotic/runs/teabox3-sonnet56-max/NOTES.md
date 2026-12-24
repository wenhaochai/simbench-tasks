# Tea-box door simulator

`python sim.py IN OUT [--render]`, one CPU thread. About 2 s without `--render`, 40 to 55 s with it.

## How it works
1. **Start state** (`scene.fit_box_pose`, `refine_box_pose`). Only the box pose (x, y, yaw) is fitted to the input: the closed door is rendered at candidate poses until it matches `mask_door.png`. The door starts closed, the arm at the first recorded joints.
2. **Physics** (`scene.build_xml`, `simulate`; MuJoCo, 1 ms). A free box resting on the table with friction. The upper door on a hinge (0 to 60 deg) with gravity, friction, damping and a magnetic catch (a torque between door and box that fades over the first degrees). The cord loop is a ring of capsules on the door that swings and shifts sideways on springs. The arm is a 6-joint chain with torque-limited position servos; forearm, wrist and gripper collide, the gripper shaped from outlines traced on one dev frame.
   The robot acts on the object only through contacts. Nothing is welded, scripted or corrected, and the gripper reading only sets the jaw servo target. One run per input (repeated with a finer time step only if the integration diverges).
3. **Output.** Silhouettes from a small software rasteriser (`render.py`). `video.py` draws `camera.mp4` (box textured from `first.png`, over that frame with robot and box painted out) and `novel.mp4`.

## What was fitted (offline, on dev; constants in `scene.py`, physics in `params.json`)
- Camera and arm (base, heading, link offsets, gravity sag of the shoulder, jaw angle per gripper unit, 49 ms video lag): 3.6 px RMS on hand-labelled points.
- Box dimensions and hinge position, from dev frames.
- 28 physics parameters (friction, masses, centre of mass, loop shape and stiffness, catch, servo gains), by CMA-ES on the score, with random errors added to start pose and joints so that the grasp does not hang on a millimetre.

## Results on dev (the videos everything was fitted to)
- Score 0.903. Mean error 3.3 / 2.0 / 3.6 px (42.8 / 26.5 / 19.6 if nothing moved).
- With random errors of 3 mm in start pose and 0.5 deg in each joint (16 new trials per video): 0.88, and no missed grasp in 48.

## What is wrong
- Expect less than 0.9 on new videos: the parameters, the camera and the arm were all fitted on these three.
- The grasp decides everything. If the jaw misses the loop, the door never opens and that video scores about 0.
- Several fitted values are not believable as measurements: box mass 0.25 kg (the lowest allowed), a very weak catch, soft arm servos, centre of mass 4 cm off centre, and a loop (4.5 cm wide) that looks larger than the real cord. They probably make up for effects the model lacks, such as slack in the cord and play in the arm.
- The real box rocks visibly while the catch holds (videos 2 and 3); the simulated door just lets go. In video 3 its first jerk is too big.
- Video 1: the real gripper loses the loop and the door falls shut; the simulated one does so about 0.5 s later.
- The box ends 1 to 3 cm and 2 to 8 deg from where the real one does, and that error lasts to the end of the video.
- The arm has no published model, so its shape in the videos is rough. No cast shadows; faces unseen in the first frame get flat or stretched colour.
