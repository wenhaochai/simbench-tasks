# Towel simulator

`python sim.py IN OUT [--render]`. Files: `sim.py` (kinematics, camera, start state, colliders, rendering), `core.cpp`/`core.so` (cloth solver and rasteriser; rebuilt with g++ if the .so does not load), `calib.json` (camera, arm bases, outline shapes), `params.json` (physics).

## How it works
- **Cloth:** grid of particles (~1.6 cm) solved by position-based dynamics with stretch, shear and bend springs, gravity, air and internal damping, 45 substeps per frame.
- **Contacts:** table (Coulomb friction), cloth on cloth (particle pairs), and three boxes per arm (two fingers, gripper body) against particles and edge midpoints. A particle is pushed back to the side of a box it came from.
- **Robot:** boxes are placed from `joints` and `gripper` only. The gripper value only sets the finger positions. A grasp holds only through the boxes' contact and friction; nothing is attached, switched or corrected, and there is one run per input.
- **Start:** four corners fitted to `mask_towel.png`, projected onto the table.
- **Masks:** z-buffer of the cloth and a simple robot model in the fitted camera.
- **Videos:** table from `first.png` with robot and towel painted out, towel textured from `first.png`, robot drawn as simple solids. `novel.mp4` looks from the far side of the table.

## What was fitted, all on the three dev videos
- Forward kinematics, from joints to the recorded hand positions (exact).
- Camera and both arm bases, from hand-marked gripper pixels (about 2 px).
- Gripper and cable outlines, from the pixels they hide on frames where the towel is still.
- Frictions, stiffness, damping, thickness, finger size and offsets, table height, small base shifts and a time shift: random evolutionary search on the mask error.

## What is wrong
- **Scores are on the training videos** (dev skill 0.80; 2-3 px mean error). About 20 parameters were searched against the same three videos, so expect worse on new ones.
- **Sensitive in places.** Most small parameter changes keep the score, but some (e.g. 60 substeps instead of 45, or coarser spacing) make the cloth snag on a retreating finger in one video and get dragged, which ruins that run.
- **Some fitted values are not physical:** very high air damping, a table 3 cm below the arm-base plane (absorbing calibration error), very thin fingers and cloth. Several stand in for effects the model lacks.
- Cloth-cloth contact is between particles only, so layers can pass through each other or look crumpled. Folds are less flat and crisp than the real ones.
- The robot drawing is crude (blocky links and fingers, approximate cable); shadows are only approximate. For looks only, the upper arms are drawn 4.5 cm further out than the kinematics, and the fingers wider in the videos than in the masks.
