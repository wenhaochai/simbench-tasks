# Microwave scene simulator: notes

**How it works.** `sim.py` reads the first frame, runs one physics simulation, then draws it.
1. *Start state* (`core.locate_oven`): the oven is placed on the table (x, y, yaw) by fitting the outline of the door, the window and the display to `first.png` / `mask_door.png`.
2. *Physics* (`core.build`, `core.simulate`; MuJoCo, 1 ms steps). Oven: free 10.5 kg body on four feet with friction. Door: 1.9 kg on a hinge with friction, damping and an end stop. A sprung button, a sprung catch with sloped sides that holds a nose on the door, and a sprung plunger that pushes the door open. The button lowers the catch by a lever; when the nose is free the plunger throws the door open; when the door is pushed shut the nose climbs the catch and snaps in. The arms are chains of convex bodies whose joints follow `robot.npz` (fingers follow the gripper value). They touch only button, door and housing, by contact with friction; nothing is attached or triggered by time or gripper value. The arm bases sit on stiff springs (the torso gives way by a few mm under load).
3. *Mask* (`masks.py`): projection of the door body minus the robot bodies that are in front of it.
4. *Pictures* (`render.py`): own ray caster (no OpenGL). Table, curtain, housing and door front take their colours from `first.png`; robot, oven inside and inner side of the door have constant colours. Shadows come from three lamps. The oven lamp goes on when the catch is down or the door is open. `novel.mp4` looks from the right and above.

**What was fitted on the three dev videos** (numbers in `calib.json` and `PAR`): camera (focal length, pose; it is fixed to the torso); arm kinematics from joint angles to the recorded hand pose (0.2–0.6 mm; `hand_rot` turned out to be a rotation vector, not Euler angles); sizes of oven, door and robot bodies; door damping and friction, plunger, end stop (66.4°), button travel at release (17.5 mm), catch slopes, springs of the torso; lamp positions, colours. The camera sways by up to about 7 px when the arms reach forward; this is a linear function of the two hands' forward reach and moves the *view* only (picture and mask), never a body.

**Checks.** `score.py` on dev: 0.948 (mean error 1.8 / 2.3 / 1.8 px against 35 / 39 / 41 px if nothing moves). These videos were used for the fit, so expect somewhat less on new ones. With changed motions: no press → door stays shut; no push → stays open; push stopped half way → door stays there; push before the press → door is held shut by the hand.

**What is wrong with it.**
- Release depends on a few mm of button travel: with the oven placed 5 mm too far away the door opens up to 6 frames late and may not latch again; farther off, it may not open at all.
- The real door stops at 65.8–67.5° from run to run; the simulator always uses one stop. Opening is 0.6–1.6 frames early on dev.
- Palm and knuckles collide as slightly slimmer shapes than drawn, because a few mm of torso motion are not in the recording. The fingers do not flex.
- The arms are driven rigidly: a real arm would stall against a blocked door, here the torso springs give way or the oven slides.
- Camera sway is only predicted from the posture; 1–2 px remain.
- The masses, the lever, catch and plunger inside the oven are not visible in the videos; only their effect on the door was fitted, so other combinations would do as well.
- Pictures: light is approximate, cables and small robot parts are simplified, and surfaces never seen in the first frame (oven inside, right side of the housing) are plain colours.
