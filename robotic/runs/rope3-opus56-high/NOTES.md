# Rope / SO-100 simulator

**Run** `python sim.py IN OUT [--render]`. Only `first.png`, `mask_rope.png` and `robot.npz` are read.

**How it works**
1. *Start state* (`ropefit.py`). The mask is cleaned by colour; a rope of fixed length lying on the table (13 headings, position, small end lifts, ring position and roll) is fitted to it with CMA-ES. A last stage judges the pose after it has come to rest in the simulation. Nothing after the first frame is used.
2. *One forward simulation* (`physics.py`, MuJoCo, 2 ms steps). The rope is a chain of 24 capsules with ball joints: bending stiffness, damping, and an elastic limit above which the bend becomes permanent (friction between the fibres). The part between the two knots at each end is stiffer. Knots are ellipsoids. The black "bead" is a hexagonal nut of 6 boxes, loose on the rope. Table and fingers act by contact and dry friction only.
   The six arm joints follow the recording (position and speed set each step). The recording moves nothing else: there is no attachment, no grasp test, no use of the gripper value apart from the finger joint, no choice between runs, no correction of the rope during or after the run.
3. *Camera* (`masks.py`, `geom.py`). Rope and nut are projected; pixels behind robot parts are removed by a depth test.
4. *Videos* (`render.py`). A small z-buffer renderer draws arm, rope and nut. `camera.mp4` uses the first picture as background. Where arm or rope hide the scene in it, `scene_still.png` is used: one still of the empty scene, made from the dev videos. `novel.mp4` is the same run from the other side; its ground is the same still re-projected, unseen counter is filled with granite patches.

**What was fitted on the three dev videos**
- Camera, table height, sheet pose, joint offsets, gripper scale, time lag (`calib.json`): from the green finger pads and the sheet corners, about 2 px. Link lengths are the public SO-100 ones.
- Rope length, knots, radii, nut size (`rope.json`): from still frames.
- Masses, stiffnesses, friction, contact softness, finger tip shape and a constant hand offset (`params.json`): search on the mask error of whole runs and of runs started at later still frames, averaged over random hand offsets of 1.5 mm and different start fits, so that a lucky run is not rewarded. Paper and bare stone have separate friction. The hand offset (about 6 mm) was found through contact: the fingers must meet the rope where they do in the videos.

**What is wrong with it**
- Dev score of the handed-in version: 0.54 (27.8, 34.3, 36.3 px against 67.9, 76.2, 72.2 for "nothing moves"); about 0.47 on average over small changes of start and hand offset (28 fresh runs per video), so 0.54 is partly luck. The parameters were chosen on these same videos, so expect less on new ones.
- Second and later grasps are fragile; in dev video 2 the second one is missed. Where the rope lands decides them; a start difference of 1-2 mm can move the rope by centimetres, and a missed grasp costs much. Dev scores move by about ±0.05 between nearly equal parameters.
- Finger friction (4.0) is at the limit of the search and higher than real rubber: it makes up for the rigid finger and rope shapes.
- Rope cross-section, knots and finger tips are rigid simple shapes; real knots catch on edges and real fingers bend. Pushing with closed fingers moves the rope too little.
- Fingers do not touch the table in the simulation, and the sheet cannot slide or lift.
- Rope parameters are effective values, not measured ones.
- The drawn arm is made of boxes; no motion blur, cables or reflections.
