# Tea box simulator

**How it works.** `sim.py` finds the start pose of the box (x, y, yaw on the table) by matching the drawn outline of the closed door to `mask_door.png` (`initpose.py`). MuJoCo (`physics.py`, `model.py`) then runs once from the first to the last frame, 2 ms steps. `scene.py` draws the visible part of the door from the simulated states, `render.py` draws the two videos with a small numpy rasteriser.

**What moves what.** The recorded joint angles only drive the arm, through stiff damped springs (the real arm bends 2–3 mm under load). Box: a free body on four feet with friction. Door: hinge with stop, a little friction, extra friction near 5° where the real door sticks. Strap: a cloth loop of 15 x 5 small masses with bending stiffness, both ends clamped in the door. The two fingers are convex hulls. The only link between robot and box is contact and friction between fingers, strap and door. Nothing is attached, switched or corrected, the gripper value only turns the jaw. Tested with changed motions: with the gripper held open the door stays shut; if it opens half way the door falls back.

**Fitted on the three dev videos**
- Camera (focal length, distortion, pose), arm geometry, encoder errors and time lag: from tracked points on the arm; finger and gripper shape: from silhouettes.
- Box and door sizes, hinge, stop angle (61°): from door outlines. One camera cannot tell size from distance; the scale (`lam`) comes from the grasp: fingers must pass on both sides of the strap.
- Masses, centre of mass, frictions, strap and arm stiffness (`phys.json`): search on the mask error of the dev videos, with random errors added to start pose, joints and timing so that no setting is used that works only by luck.

**Pictures.** Wood, door front, wall and table come from `first.png` of the same run, with box and arm painted out by smooth fills and the table treated as a mirror. No dev frames are stored. Arm, cardboard, straps, cables and lettering are modelled by hand. `novel.mp4` looks from the front right and above; wall and table there are plain.

**Result on dev** (`score.py`): 0.92 (3.0 / 1.1 / 3.2 px; nothing moving: 42.8 / 26.5 / 19.6 px). These videos were also used for the fit. With random errors added (2 mm, 0.7° in the start pose, 0.4° per joint, 0.7° gripper, 12 ms) the mean is 0.88 and the door ended open in 42 of 42 runs; in earlier tests about 1 in 20 of the most sensitive video failed. About 16 s without and 130–170 s with `--render`.

**What is wrong with it**
- In two dev videos the real box tips forward by up to 10° before the door comes loose. Settings that show this are close to never opening the door, so I chose safer ones: the door opens a little earlier and the box tips much less.
- A door that is let go early can come to rest at about 4° instead of fully shut.
- Box mass (2 kg, probably too high) and stickiness of the hinge are effective values, not measured ones; the sticking really differs from run to run.
- The strap often stays on the fingers a few frames too long when the gripper opens, so the released door drops or settles slightly late. The box ends some millimetres and, in dev 3, about 8° of turn from the real place.
- The strap is coarse: it folds differently between the fingers than the real one, and does not touch itself.
- Box depth and everything the camera never sees (top, back, far side, inside) are guesses. Light is simple: no cast shadows.
