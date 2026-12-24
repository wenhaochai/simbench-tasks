# Rubber band, SO-101 and three pegs

`python sim.py IN OUT [--render]`: about 5 s without rendering, 40 s with it, one thread.

## How it works
- **Scene** (`scene.json`, `scene.py`): the "pillars" are three horizontal pegs with end caps on a vertical board; the table is 6 cm below the arm base. The arm is the public SO-101 kinematics (reproduces `hand` to 1 µm) plus fitted joint offsets (the real wrist-roll zero is about 84° from the model's) and boxes per link.
- **Band** (`physics.py`, `simcore.c`, prebuilt as `simcore.so`): a closed XPBD ribbon, 90 × 3 nodes, with stretch, width, shear, bending and torsion constraints (without torsion the loop spins freely where it is held). Step 0.25 ms.
- **Contact**: nodes against boxes on the robot (moved from `robot.npz` only), the jaws, pegs, board, table and, coarsely, the band itself, with Coulomb friction. A node touching both jaws also gets friction from the servo's squeeze (0.5 N), since overlap alone gives a force that depends on the step size. The gripper reading only poses the moving jaw. Nothing is attached or steered.
- **Start** (`bandinit.py`): skeleton of the mask, arcs hidden by the arm bridged, back-projected to the table; tilt from apparent width.
- **Output** (`render.py`, `video.py`): z-buffer masks. `camera.mp4` draws arm and band over the first frame with both inpainted away; `novel.mp4` is a side view of the 3D scene.

## Fitted on the three dev videos
Camera, joint offsets, gripper scale, video lag and link boxes to the purple silhouettes; board and pegs to first-frame keypoints (under 1 px); about 40 physics and drawing parameters (`params.json`) by random and evolutionary search on `score.py`. The best eight sets were then re-scored from new perturbed starts.

## Results on dev (`score.py`: 1 = real, 0 = nothing moves)
- From the fitted first frame: **0.68** (videos 1, 2, 3: 0.68, 0.58, 0.75).
- Start perturbed by about 1 mm, 18 runs: mean **0.64**, from 0.47 to 0.78.
- Both are optimistic: the parameters were fitted to these videos.
- Arm frozen: the band stays put. Jaws held open: it is pushed, never lifted. Base joint turned 8°: it moves differently.

## What is wrong with it
- **The ending is usually wrong.** From the fitted starts, no video ends with the band round all three pegs: video 1 misses the left peg, video 2 the left and right ones, and video 3 looks right from the camera but has both strands over the middle peg. With perturbed starts, 4 of 18 runs get all three.
- **Chaotic**: 1 mm at the start can decide whether a peg is hooked. A parameter set that got all three from the fitted starts (0.75) fell to 0.57, and 2 of 18, on new starts, so it is not used.
- **Carrying** is weak: the hanging loop swings or sags differently from the real one.
- **Depth on the pegs**: the real band ends just under the caps, the simulated one 0.5 to 2 cm nearer the board, perhaps because the jaws pinch it by one edge.
- Parameters are effective values, not measurements (the band is surely lighter). Self-contact is crude; no loose threads or air.
- The band is drawn 16 × 3.2 mm, its contact size: 1.2 to 1.4 times the real area, which the score favours (+0.015 over 2.2 mm).
- Robot shapes are boxes fitted from one view; contacts may be off by millimetres. The drawn jaws have the real V-shaped gap, the contact jaws are flat blocks.
- In the side view, unseen surfaces are made up and textures are smeared.
