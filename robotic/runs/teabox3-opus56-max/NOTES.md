# Tea box simulator

**How it works** (`sim.py`)
1. *Start state* (`scene.fit_pose`): position and yaw of the box are fitted to `mask_door.png` and to the edges of the blue lower door in `first.png`. The door starts closed.
2. *Physics* (`physics.py`, MuJoCo, 2 ms steps): the box is a free rigid body on the table, the door turns on a hinge, the white strap is a chain of three pieces that bends easily when flat but hardly in its own plane. The two rigid parts of the gripper follow the recorded joints and gripper opening. They act on strap, door and box only by contact and friction: no weld, no test for "grasped", no correction of the path. If the fingers miss the strap, the door stays shut; if they let go too early, it normally falls shut. Near closed the door rubs in its frame (dry friction plus a part that grows with speed). One run, first to last frame.
3. *Masks* (`scene.door_mask`): the door panel is projected with the calibrated camera; what the box front, the strap and the robot hide is cut out.
4. *Pictures* (`draw.py`): a small z-buffer renderer shows the same run from the recorded camera and from a new viewpoint. Background and wood textures come from the given `first.png`; robot, strap and the inside of the box are simple models.

**What was fitted on the three dev videos** (`calib.json`, the same values for every input)
- Geometry, from tracked points and outlines: camera, robot base, joint offsets and sag, 58 ms delay between joint log and video, gripper shape, box, door, hinge.
- Physics, by a random search on the mask error: mass, centre of mass, table friction, door weight, hinge friction, rubbing near closed, stop angle, strap size, stiffness and friction. I kept values that do well on average under random disturbances of start pose, joints and strap, not the best fit to the undisturbed videos.

**Result.** Skill on the dev videos, which were used for the fit: 0.936. With 14 new disturbances (about 1.8 mm, 0.4 deg, joints 0.3 deg): mean 0.93, worst 0.89. With 14 larger ones (2.6 mm, 0.6 deg): mean 0.84; in three of them one door does not end open.

**What is wrong with it**
- In videos 2 and 3 the real door sticks for about a second and the whole box tips by up to 10 deg before the door comes loose; in video 1 it comes loose at once. The first frame does not show which will happen. The simulated door always comes loose early: no tipping, and up to 20 deg too far open for about ten frames.
- In video 3 the real box turns about 10 deg more than the simulated one while the open door is pulled against its stop. In video 1 the released door falls shut some frames too late.
- The gripper follows its path with whatever force that needs; real servos give way. The other arm links have no contact.
- Mass, friction and centre of mass are known only in combination, from three similar pulls. Very different motions are extrapolation.
- The strap is really a soft loop; the three stiff pieces only copy its length and pull. After an early release they can hang on a finger and drag the door open (one of three tests).
- Pictures: light and shadows are simple, cables are missing, unseen sides are guessed.
