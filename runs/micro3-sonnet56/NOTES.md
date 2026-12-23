# Microwave simulator

## How it works
- **Files.** `sim.py` (entry), `physics.py` (dynamics), `robot.py` (arm geometry), `scene.py` (start state, ray caster), `render.py`, `params.json` (fitted geometry). Own engine, numpy only.
- **Start state** (first frame and door mask only): initial door angle, and if the door starts closed, a shift of the oven of a few mm in the image plane. The button moves with it.
- **Robot.** Each arm is a set of capsules. The hand is placed by the recorded pose; elbow and shoulder by a 7-joint chain fitted to (joints, hand pose). The gripper opening only moves the finger capsules.
- **Physics** (2 ms steps). Door: rigid body on a vertical hinge with viscous and dry friction. Button: sprung mass on a slide. Robot capsules are kinematic and push both only through penalty contact with Coulomb friction.
- **Oven mechanism** (internal forces): the latch is a stiff spring holding the door shut. It lets go when contact has pushed the button 2.3 mm, and snaps in again when the door swings in past 2.6 degrees with the button released. An ejector spring acts on the first 8 degrees.
- **Masks.** Door rays that are not blocked by a robot capsule, from one run.

## What was fitted (all on the three dev videos)
- Camera (f = 602 px, pitch 37 deg) and both arm base frames, from 29 hand-clicked gripper points (about 3 px).
  Note: `hand_rot` is used as a rotation vector, and x of each arm frame points up. This is what fits the images, not the README's "Euler angles, z up".
- Arm chains (under 1 mm mean error). Door and hinge geometry from the door masks.
- Spring, friction, inertia, button position and release travel: first to door angles read from the dev masks, then adjusted by hand against `score.py`.

## Accuracy
Dev score 0.87 (mean error 6, 4 and 5 px for videos 1, 2, 3). These videos were used for fitting, so expect less on the test.

## What is wrong
- **Release is sensitive.** The shallowest dev press (video 2) clears the release point by only about 2 mm. A press a few mm shallower leaves the door shut for the whole video.
- A push that ends a few mm short of the closed position may not latch, and the ejector spring then holds the door ajar.
- The torques, inertia and friction are effective values, not measured. The ejector is much stronger and shorter than a real one would likely be.
- The door rests at 68 to 70 degrees in the sim; the real one rests between about 67 and 73. Errors are largest then (door nearly edge-on) and during the fast opening.
- The door is a flat box; capsules only approximate the arms, so occlusion edges are rough. The oven body does not collide with the robot and cannot move.
- Rendering: the robot is plain capsules; the oven's inside and the parts hidden in the first frame are flat colours; table behind the grippers is painted in; the oven light does not switch.
