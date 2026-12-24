# Tea box simulator

**How it works.** `sim.py` runs one forward simulation in MuJoCo (2 ms steps), then paints it with a small CPU z-buffer renderer.
1. *Start state* (first frame only): x, y and yaw of the box on the table, fitted to the outlines of `mask_door.png` and the blue lower panel. The door starts shut.
2. *Robot*: a kinematic model of the arm (5 joints + jaw) turns the recorded joints into poses and velocities of the two finger bodies. They follow the recording and never react to the object. The recording drives nothing else.
3. *Object* (`physics.py`): a free rigid box on a table with friction; the upper door on a bottom hinge with a stop, dry friction, damping and an off-centre mass (so it falls shut below about 52 deg and stays open above); a white pull strap as a chain of 4 light capsules with bending and stretch stiffness, fixed to the top of the door.
4. *Grasp*: the only link between robot and object is contact and friction, finger pads on strap and fingers on door. If the pads miss the strap or open, it is free. No weld, attachment, path correction or grasp rule. The gripper value only sets the jaw angle.
5. One applied torque exists in the code: a short "catch" near the shut position. It is an internal force of the hinge (door side panels rubbing on the frame) and depends only on the door angle.
6. *Output*: door slab projected into the camera, hidden by box walls, strap and arm. Camera video textures and background come from `first.png` at run time (arm and box are painted out); nothing from the dev videos is stored.

**What was fitted (3 dev videos).** Camera (focal length, pose, one distortion term), link lengths, joint offsets and the delay between log and video (~0.5 frame) from about 120 hand-read image points; box and door size from outlines in 19 frames. The absolute size of the box came from requiring that the fingers meet the strap. Masses, centre of mass, frictions, hinge damping, catch, strap and pad size and stiffness (`params.json`, `P`) by an evolution strategy (CMA-ES) on the pixel distance of the door corners, averaged over small changes of start pose, joints and delay, so that the result does not depend on one lucky contact.

**Dev score.** Skill 0.911 on the three dev videos, which were also the fitting data (mean error 4.3, 1.8 and 1.7 px; 42.8, 26.5 and 19.6 px if nothing moved). With small random errors in pose, joints and delay, 1 of 36 runs lost the grasp and ended in a wrong outcome; expect a lower score on new videos.

**What is wrong with it.**
- In two dev videos the shut door sticks and the whole box first tips forward by about 9 deg before the door gives way. The simulated door mostly gives way earlier, with less tipping, and then leads the real one by a few frames. Sticking varies between videos; one constant friction cannot copy it.
- After an early release the door falls shut a little later than the real one.
- The strap is a narrow chain, not a wide flat loop, so a hook of the loop over one finger is not modelled. A grasp at the very finger tip may slip where the real one holds, or the reverse.
- The arm model has errors of about 2-3 px (~2 mm); gear play and bending are not modelled. The masses are only known relative to each other: no force was measured. The pinch force on the strap is far too high (hundreds of N) because the finger positions are prescribed.
- The drawn arm is made of simple blocks; cables are missing. The unseen back of the box and the scene beyond the frame in `novel.mp4` are guesses.
