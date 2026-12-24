# Peas from box to tray: how the simulator works
**Physics** (`dem.c`, called by `engine.py`): our own discrete element solver. About 14,000 soft spheres (radius 3.1 mm) stand for the split peas. Forces: gravity, normal spring and damper, Coulomb friction with spring history, and rolling resistance (split peas do not roll like balls). Step 0.4 ms. The box, tray, table and scoop are thin polygons. The scoop follows the hand pose computed from the recorded joints and touches the peas only by contact and friction. Nothing is attached, steered or corrected. The gripper signal is not used. Peas at rest sleep and wake when something near them moves.

**Pictures**: `masks.npz` is a z-buffer view of the same single run through the fitted camera (scoop, box and tray hide peas), cut with `region.png`. `render.py` colours that run; the still background is `first.png` of the input. No video is stored.

**Measured on the dev videos** (`geom.py`)
- Arm kinematics: recovered exactly from joints and hand positions.
- Camera and scoop shape (4 rim corners and deepest point): fitted to hand-marked scoop corners, about 2.5 px mean error.
- Box and tray: from their edges. Lamp position: from shadows of the scoop on the table.

**Read from each first frame** (`sim.py`)
- Shift and turn of the tray, from its red outline.
- Height of the peas: the line where they meet the far and left wall, and the shadows of the scoop's tip and right corner.
- `packing.npy` is a settled over-full box (made by `make_packing.py`). Peas above the surface are removed, then the rest settles for 0.8 s before frame 0.

**Tuned by hand on the three dev videos** (`params.py`): friction 0.5 pea-pea and 0.2 pea-wall, rolling resistance, and 12 mm added to the pea surface. The 12 mm is larger than the error we expect in the heights read from the picture, so it also makes up for other model errors (mainly scoops that came out too small).

**Results on dev** (tuned on these same videos, so expect somewhat worse on new ones): skill 0.981 from `score.py` on all frames (mean error 0.5, 0.9 and 1.6 px); mean mass error 13, 15 and 28 g

**What is wrong with it**
- The second pour gives too little: the recorded scoop trickles for many seconds while held still, the simulated peas lock. The final mass is low in all three videos (by about 27, 26 and 52 g).
- Spheres pile and spread differently from flat split peas: the heap at the far end of the tray is too low, and a few too many peas reach the near left corner.
- The surface of the peas away from the walls and shadows is a guess from the dev videos.
- The scoop is rigid, with a sharp tip; the real tip is rounded. The arm and gripper are drawn as simple shapes and do not collide.
- Runs take about 60-80 s of CPU time (up to 140 s with `--render`). If the computer is so slow that 150 s pass (330 s with `--render`), the simulation stops and the last state is shown until the end; this did not happen on dev.
- `dem_v3.so`/`dem_v1.so` are built from `dem.c` by `build.sh`; if neither loads, `engine.py` tries to compile it.
