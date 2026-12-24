# Tea box simulator

`python sim.py IN OUT [--render]`

## How it works
1. **Start state.** The box dimensions are fixed; its position and yaw on the table are fitted to `mask_door.png`
   (projected door front, with a weak prior from the three dev scenes).
2. **Robot.** A hand-built forward-kinematic model of Moss drives the links from `robot.npz` alone (pose and
   velocity). The links only act on the scene through MuJoCo contacts.
3. **Scene (MuJoCo, 1 ms).** The box is a free body on the table. The door has a hinge at its front bottom edge,
   gravity, a stop, and a magnetic catch (a torque between door and box that fades with the opening angle).
   The handle is a ring of capsules on two sprung joints. Fingers hold it only by contact and friction.
4. **Output.** Masks and videos come from a small numpy z-buffer rasteriser (no GL). `camera.mp4` textures box and
   door with the first frame over a background with box and robot painted out. `novel.mp4` uses a simple set.

## What was fitted, on dev/ only
- Camera (focal length 624 px, pose), link lengths, joint offsets and gains, gripper shape, and a video/record lag
  of -0.7 frames: least squares on hand-picked servo horns and finger tips.
- Box and door dimensions, table height, handle position: least squares on picked corners of the three first frames.
- Handle shape and stiffness, catch strength, door stop, box mass, frictions: random search on the silhouette
  score of the three dev videos, averaged over small errors of the box pose.

## Result on dev/
Skill 0.69 (mean error 16.2, 7.1 and 3.9 px in videos 1-3); about 7 s per video, 24 s with `--render`.
The average over small start-pose errors in the search was also about 0.69.

## What is wrong with it
- **The grasp is fragile.** Whether a finger hooks the ring depends on millimetres. A small change of the start pose
  or of a parameter can turn an opening into a miss, so expect some test videos to fail outright.
- The search used the same three videos that are scored here, so dev scores are optimistic.
- In dev video 1 the robot shuts the door again before reopening it. The simulated fingers lose the handle, so
  the door stays open for that stretch.
- The box slides and tips less, or differently, than the real one.
- The physical parameters are effective values, not measurements (the rope handle and the catch especially).
- The robot is drawn as simple blocks; the painted-out background shows smears where the box has moved.
