# Towel folding by two YAM arms: notes

**How it works.** `sim.py` (Python) calls `engine.c` (own C code, compiled as `engine.so`, one thread).
- *Robot.* The recorded joints and gripper values, interpolated between frames, move the bodies through the arm kinematics (`robot.py`; joint axes recovered from the joints/hand pairs). Nothing else is taken from `robot.npz`.
- *Towel.* A 60 x 44 grid of mass points with stretch, shear and bending springs (XPBD), gravity and air drag, 240 steps per frame. It starts as a flat sheet with the outline of `mask_towel.png`, plus random waves of about 1 mm (fixed seed), because no towel is perfectly flat.
- *Contact.* Towel against table, fingers, gripper and forearm, and towel layer against layer, all with Coulomb friction. Fingers are compliant: a finger pressed on the table bends and its tip sticks there until it lifts off; closing fingers stop at 20 N. There is no grasp logic: the towel is lifted only if it buckles between the closing pads and friction holds it. If the gripper never closes, or the arm stays a little higher, the towel remains on the table.
- *Pictures.* `masks.npz` is the simulated towel seen by the calibrated camera, minus what the drawn robot hides. `render.py` draws the same run: table and towel textures come from `first.png` only (the hidden table is filled in smoothly), the robot is built from simple solids. `novel.mp4` looks from the far side of the table towards the arms.
- *Safety.* If the cloth collapses numerically, the run is repeated once from the start with stiffer cloth and less layer friction (not needed on the dev videos). On a slow computer `--render` repeats pictures to stay in time.

**What was fitted (three dev videos).** Camera and right arm position: bundle adjustment on tracked robot points. Finger shape: labelled corners. Robot solids, cable, lights: roughly, by hand. Shear and bending stiffness, table and layer friction: chosen by the dev score, one set for all videos. Finger friction, weight (0.30 kg/m2), 20 N and finger bending are plausible guesses.

**Result on the dev videos (`score.py`).** 0.805; mean error 3.0, 1.5 and 2.5 px (14.4, 11.5 and 9.9 px if nothing moved). The parameters were chosen on these videos, so expect less on new ones.

**What is wrong with it.**
- The exact fold is chaotic. Other start waves of the same size change the score of one video by about 0.05 to 0.2, and small changes of the parameters do the same. The seed was not chosen for the score.
- The free corner of the lifted edge often swings out too far and ends below the lower edge of the towel; the real corner lands earlier and stays inside. The fold line can end a few cm too far over. The stiff stitched hem is not modelled.
- Finger bending is a simple rule, not a deformable finger.
- Layers have a contact thickness of 3 mm; tight crumples can pass through each other a little.
- The robot in the pictures is simplified, the cable only follows the wrist, there is no motion blur, and the reflections on the table do not react to the arms.
