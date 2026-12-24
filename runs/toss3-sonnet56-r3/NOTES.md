# SO-100 cube-throw simulator

`python sim.py IN OUT [--render]`. Files: `scene.py` (fitted geometry, first-frame fit), `physics.py` (MuJoCo), `render.py` (ray caster), `video.py`.

## How it works
1. From `first.png` and the mask: the red cube's pose on the table (x, y, yaw) is fitted so that its projected outline matches. A black cube, if seen (dark blob), is fitted the same way.
2. MuJoCo, 2 ms steps: table, free cubes, and a gripper. The fixed jaw and wrist follow the recorded joints (position and velocity set each step, cubic interpolation). The moving jaw is a hinge driven by a force-limited servo whose target is a little further closed than the recorded opening (the recording shows where the jaw was stopped, not the command). The cube moves only by contact, friction and gravity; nothing is attached or corrected.
3. One run. The mask is the red cube as seen by the fitted camera, minus what the jaws or the black cube hide.

## What was fitted (on the three dev videos)
- Arm kinematics: the public SO-100 chain reproduces `hand` exactly.
- Camera (pose, focal length 642 px), jaw pivot/tips, red cube edge 30.3 mm, black 19 mm, table height: from hand-picked points and the cube outlines (about 1-3 px).
- Jaw outlines: traced from two video frames, made of convex prisms.
- About 20 contact and alignment numbers (`PARAMS` in `physics.py`: friction, softness, mass, jaw force and squeeze, 17 ms time offset, millimetre shifts of the gripper path), by random search on the `score.py` measure with slightly perturbed start poses.

## What is wrong with it
- Dev score is 0.87 from the fitted start poses, about 0.83 averaged over starts moved by under 1 mm. It is a **fit to those three videos** (20 numbers, 3 throws): expect less on new ones.
- The throw, bounce and tumble are chaotic; a millimetre at the grasp, or a rounding change in a parameter, can change where the cube stops.
- Fitted friction and mass are effective values, not measurements (table friction and cube mass look low).
- The arm in the videos is made of simple boxes (no cables, screws or true link shapes); only the jaws collide, so the rest of the arm passes through things.
- The background is the first frame with robot and cubes painted out; smears and faint reflections remain. No motion blur.
- A black cube that is hidden or far from where it stood in the dev videos may be missed.
