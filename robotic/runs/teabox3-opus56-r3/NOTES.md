# Tea box simulator

**How it works.** `sim.py` finds the start pose of the box (x, y, yaw on the table) by matching the projected door to `mask_door.png`, runs one MuJoCo simulation (`physics.py`, 2 ms steps) from the first to the last sample of `robot.npz`, and draws each state with a small z-buffer renderer (`scene.py`, `render.py`). Textures (box, door, robot parts) and the cleaned background come only from the `first.png` of the same run. No dev picture is stored; the shelf and plant in `novel.mp4` are simple boxes.

**Bodies.**
- Robot: forward kinematics of the recorded joints gives the wanted hand pose and jaw angle. The hand follows through a stiff spring-damper, the moving jaw through a force-limited position servo. So the hand gives way under load.
- Box: free rigid body on the table, with gravity and Coulomb friction. It can slide, turn and tilt.
- Door: tilting bin on a hinge. Its centre of mass is behind the pin, so it falls shut below about 45 deg and falls open above. It has a stop at 60 deg, small friction and damping, and a catch: a closing torque between door and box that fades out over the first degrees.
- Handle: chain of 4 small bodies with bending stiffness, fixed to the door only.

**Physics rule.** The only link between robot and object is contact with friction between the jaws and the loop, the door front and the box top. There is no weld, no attach rule and no path correction. The gripper reading only sets the jaw target. The grasp can miss or slip, and in dev/1 the first pull slips out and the door falls shut, as in the video.

**Fitted on the dev videos.**
- Camera, link lengths, joint offsets, joint sag, delay and jaw geometry: from hand-picked points in 30 frames, with the condition that the closed jaws are at the loop.
- Box and door size, pin and stop angle: from first and last door masks.
- Masses, centres of mass, frictions, catch, grip force, servo stiffness, loop size and a few mm of hand offset: CMA-ES, first on the distance of the door corners, then on the error of `score.py`, averaged over shifted hand positions so that the result does not hang on one lucky grasp.

**What is wrong with it.**
- In dev/2 and dev/3 the real box tips forward about 0.12-0.16 rad on its front edge before the door opens. The simulated box does not tip; its door opens early instead. This is the largest error.
- The masses are effective values, not measured ones. The fitted centre of mass of the box is 0.39 m high, above the 0.31 m box, which is not physical.
- Whether the first pull of dev/1 slips depends on the grasp. It slipped as in the video in all 20 runs with random hand shifts of about 2.5 mm, but larger errors can change the course.
- Hand position error is about 3 px. The fit used all three dev videos, so the dev score is not a held-out score.
- The loop is a flat chain, not a real cord. The robot is drawn from simple blocks without cables, and the picture of the hand is a few mm off.
