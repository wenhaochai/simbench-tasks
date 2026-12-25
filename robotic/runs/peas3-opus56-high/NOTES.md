# Dried peas: scoop, carry, pour

**How it works.** `sim.py` runs one particle simulation from the first frame to the last.
- `src/dem.c` (my own engine, called from `physics.py`): about 19 000 rigid spheres (radius 2.7 mm) with spring-damper contacts, Coulomb friction, rolling friction and gravity, step 0.2 ms. The only moving bodies are the walls of the scoop. They follow `joints` and `gripper` of `robot.npz` through the arm kinematics (`scene.py`; the scoop sits on one gripper finger and slides with it). Peas move only through contact and gravity. Nothing is attached, steered or corrected, and the code has no notion of "scooped" or "poured". Peas that rest are put to sleep and wake when a neighbour, a wall or a gap says so.
- Start state, from `first.png` only: `register.py` finds the tray pose. `surface.py` measures the pea surface in the box: the edge of the scoop's shadow on the peas gives heights (lamp, scoop and camera are known), and so does the line where peas meet the walls. A smooth height map goes through these points and cuts a settled pack (`pack.npz`, made with the same engine). It then settles for 0.3 s with the arm at rest.
- `grams` = number of peas inside the tray × mass of one pea. `masks.npz` = depth-tested silhouettes of the simulated peas (`raster.py`), with the light clean-up (blur, close, open) a colour segmentation has.
- `--render` (`video.py`, `src/render.c`): z-buffer renderer with lamp shadows. Static surfaces are modelled shapes coloured from `first.png`. Peas, scoop and arm are drawn from the simulated and recorded state. `novel.mp4` is the same run seen from the front right of the table.

**What was fitted on the three dev videos** (the same constants for every clip).
- Geometry: camera, lamp position, sizes of scoop, box and tray, time offset between robot and video (-23 ms).
- Physics: friction pea-pea 0.5, pea-scoop 0.15 (sets when the pour starts), pea-tray 0.3; rolling friction 0.075; pea density 1195 kg/m³ (from the scale); mean fill level 39 mm where the first frame gives no height.
- Look: brightness of peas, scoop and shadows.

**Results on dev.** Skill 0.985 (mean silhouette error 0.7, 0.8 and 0.9 px, against 51-53 px if nothing moves). Mean error of the mass 7-8 g with 200-300 g in the tray. These clips were also used for the fit. Two runs that differ by 0.03 mm in the start positions differ by about 0.1 px and up to about 3 g. Time: 70-85 s without and about 4 min with `--render` on one thread.

**What is wrong with it.**
- Peas are spheres in the contact model; real split peas are half discs. Rolling friction stands in for the shape, so heaps are right on average but single peas roll and bounce differently. They are drawn as flattened ellipsoids, which can overlap a little.
- The fitted density is an effective value: it also absorbs errors of the box fill and of the packing.
- The pea surface at the start is only measured near the shadow and the visible walls. Elsewhere it is a smooth guess. This is the largest source of error in the mass of the first scoop.
- Contacts are softer than real ones (overlaps up to roughly 0.1 mm at the bottom of the box), scoop and box walls are flat plates, the tray does not move when it is touched, peas pass through the cardboard box beside the board, and the peas that already lie on the table are only part of the picture.
- Where the first frame does not show a surface (behind the scoop, the arm's surroundings), its colour is guessed. The arm is a simplified model.
