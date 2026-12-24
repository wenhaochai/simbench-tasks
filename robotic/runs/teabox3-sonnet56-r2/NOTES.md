# Tea-box simulator

`sim.py` (entry), `scene.py` (calibration, geometry, software renderer), `physics.py` (MuJoCo), `video.py` (videos), `params.json` (fitted physics).

## How it works
1. **Start state.** The box pose on the table (x, y, yaw) is fitted to `mask_door.png` by rendering the door and maximising overlap. Door closed, at rest.
2. **Physics** (MuJoCo, 1.5 ms steps). A free box standing on the table; a door (the tip-out bin) on a hinge at its lower edge, with a stop at 1.05 rad, damping, friction and a catch torque that holds it closed; a cord-loop handle on the door with two sprung joints.
3. **Robot.** The gripper housing and two jaws are very heavy bodies whose pose and velocity are set each step from `robot.npz` through my own kinematic model. They act on the box only through contact and friction. Nothing attaches or steers the box or door, and the gripper reading only sets the jaw opening. The other arm links are drawn but do not collide.
4. **Masks** come from my own z-buffer renderer, so box, handle and arm occlude the door.

## What was fitted (all on the three dev videos)
- Camera, arm (link lengths, joint zeros and signs, jaw shape), box size and a half-frame video delay: least squares on hand-marked image points, box and door corners, and the fact that the gripper meets the handle when it grasps. Mostly a few pixels of error.
- Door stop angle: from the final frames.
- Physics (masses, frictions, catch, handle stiffness and size, contact softness, and a constant offset of at most 16 mm on the gripper position to absorb calibration error): CMA-ES on the silhouette score, with small random changes of the start pose so the grasp does not depend on millimetres.

## What is wrong with it
- **The dev scores are optimistic.** Everything was fitted on those three videos; there is no held-out one.
- **The grasp is sensitive.** A few millimetres of start-pose change can turn a success into a miss or a late opening, and then the error is several times larger.
- The fitted physics values are effective ones, not measurements. The handle is three rigid rods, not a cord, and does not hang like the real one.
- Box depth is assumed (0.17 m), and the absolute scale rests on an assumed upper-arm length.
- `camera.mp4` and `novel.mp4` use simple shapes for the arm. Box faces are textured from the first frame; the background behind moved objects is filled in from its surroundings and looks smeared in places. There are no shadows or reflections.

## Dev results
Skill 0.87 with the delivered parameters (mean door error 5.3, 2.2 and 3.9 px). With the start pose shifted by a few mm and about 0.01 rad, the error averaged 0.23 of the do-nothing error (skill about 0.77), so expect less than 0.87 on new videos. A run takes about 10 s, or under 1 min with `--render`.
