# Dried peas, scoop, box and tray: discrete element simulator

**How it works.** `sim.py` reads the first frame and the robot motion, runs one simulation and writes the outputs.
- *Physics* (`dem.cpp`, own engine, shipped as `dem.so`; rebuilt with g++ only if the library does not load). Every pea is a sphere with position, velocity and spin. Forces: gravity, elastic-damped normal contact, Coulomb friction with elastic history, rolling friction, and a weak constant attraction at pea-pea contacts that stands in for the interlocking of the real, lens-shaped peas. The step is 0.4 ms.
- *Robot.* The joints give the scoop pose through forward kinematics recovered from `joints` -> `hand` (error 3 um). The scoop is five thin triangles moved kinematically. Peas feel it only by contact and friction; nothing is attached, steered or corrected, and the gripper opening is never read.
- *Containers.* Box and tray are open rounded boxes with sloping walls. Peas can fall outside and land on the board.
- *Speed.* Regions of peas at rest for 0.15 s are put to sleep and wake when the scoop or a moving pea comes near. Speeds are capped at 4 m/s for safety (free fall here stays below 2 m/s).
- *Outputs.* `masks.npz`: a z-buffer (`raster.cpp`) of peas, scoop and container walls in the fitted camera, small gaps closed and isolated peas removed as in the truth. `scale.npz`: number of peas in the tray and not in the scoop, times the mass per pea. `camera.mp4`: the simulated state drawn over the first frame, from which the scoop is removed, with shadows of the fitted lamp. `novel.mp4`: the same state, all 3D.

**What was fitted**
- On the three example videos: camera (position, rotation, focal length, one radial term) and scoop corners, from scoop silhouettes in about 90 frames (about 2 px mean error); lamp and board height from scoop shadows; box and tray sizes; the shape of the pea surface at the start (from its contact lines with the walls, shadows, and where the scoop edges enter it); pea size from the images; friction, rolling friction, attraction and mass per pea from the tray masks and the scale.
- On each new first frame: only position and angle of the red tray (silhouette fit), and pea colours for the render.

**What is wrong with it**
- The start surface of the box is the same for all videos (the average of the examples), and it matters for how much is scooped.
- Peas are spheres, too regular and too loose in packing. The mass per pea is therefore an effective number, higher than that of a real pea of this size.
- The first pour matches the scale (148 / 192 / 217 g against 146 / 193 / 193 g), but too little falls in the second pour (final mass 164 / 192 / 246 g against 201 / 210 / 299 g).
- The hole left by the first scoop refills less than in the videos, so the second scoop carries too few peas; this is the main cause of the missing mass.
- Pouring starts a little late, and a few peas are squeezed out of the box by the rigid scoop.
- During the long pause over the tray, real peas trickle out when the gripper twitches; here the scoop follows the arm joints only, so they do not.
- The scoop is rigid with sharp folds; its handle does not touch peas. The box position is fixed; if it were moved, the result would be wrong. The arm in the videos is made of simple shapes.
