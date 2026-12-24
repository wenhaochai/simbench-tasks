# Peas scooping simulator

**Run:** `python sim.py IN OUT [--render]`. About 20-35 s CPU without render, 65-80 s with it (on the dev machine).
`engine.so` is built from `engine.cpp` with
`g++ -O3 -ffast-math -march=x86-64-v2 -shared -fPIC -static-libstdc++ -static-libgcc -o engine.so engine.cpp`.

**How it works**
- About 6000 spherical peas (radius 3.8 mm), position-based dynamics, 3 ms steps: gravity, pairwise non-overlap contacts, Coulomb
  friction (static/sliding) between peas and against the box, tray, table and scoop. Resting peas sleep and wake when pushed.
- Forward kinematics of the arm move the scoop (four thin walls, open top). The robot moves peas only through these contacts;
  nothing is attached, steered or corrected. Solver stabilisers: overlap removal is rate-limited, pea speed is capped at
  1.6 m/s, velocity is damped by 0.1 % per step. The gripper opening only draws the fingers in the video.
- Start: the box is filled to a fitted level and settled under gravity; tray peas, if `mask_peas.png` shows any, start as two layers.
- Masks and videos: own z-buffer rasteriser with occlusion by scoop, arm and walls. The camera view draws the simulation over
  `first.png` (robot painted out); the novel view is a 3D scene with the tabletop texture taken from `first.png`.

**What was fitted (all on the three dev videos)**
- Arm kinematics: joint axes fitted to `joints` -> `hand` (exact). Camera pose, focal length and five scoop corners: hand-clicked
  pixels, about 1.5 px median error.
- Box and tray: outlines in the image plus fitted heights.
- Random search over friction, pea level, box and tray heights, small scoop offsets, the mass per simulated pea and the
  drawn pea radius. Then a limit on how fast overlaps are resolved (0.2 m/s) to reduce spilling, with the level retuned.

**Dev result (score.py):** skill 0.956 (mean 2.0-2.5 px), mean scale error 14 / 9 / 45 g. These are training videos; expect worse on
unseen ones. Before the last change other random seeds scored about 0.01 below the fitted one.

**What is wrong**
- Amounts: the scoop holds fewer, bigger "peas" than real; the fitted mass per pea (0.5 g) is above that of a real split pea.
  Later, smaller scoops are often under-filled (dev 3 ends near 214 g, real 300 g).
- Too many peas spill over the box rim and onto the table.
- The first-frame pea surface is not reconstructed: the box always starts at the same nearly flat level. A test video that starts
  with a dug or heaped box, or a different fill, will be wrong. Tray peas at the start are a rough guess (never tested in a video).
- Box floor, rim and table heights and the scoop offsets are effective values, not measurements; they absorb other errors.
- Peas are round and do not rotate; the box and tray are simple rounded prisms; arm links and gripper are only drawn (they
  occlude but do not collide). Lighting and shadows are approximate.
