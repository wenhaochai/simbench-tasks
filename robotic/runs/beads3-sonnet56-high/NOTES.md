# Bead sweeping simulator

`python sim.py IN OUT [--render]`. About 1 s without rendering and 50 s with it, one thread.

## How it works
- **Robot** (`scene.py`): hand poses from `robot.npz` move the grippers and brushes. A fitted 6-joint model (under 0.5 mm RMS) gives the arm links from the joints. The log leads the video by about 1.3 frames.
- **Camera:** pinhole with one radial distortion term, fitted to hand-clicked brush corners and the black frame.
- **Start state:** about 800 spheres (radius 4.2 mm) in roughly one layer, placed inside the red pixels of the first mask. Red pixels on the robot itself are ignored.
- **Physics** (`beads.cpp`, own position-based solver, 20 substeps per frame): gravity; bead-bead contact, friction and slight cohesion; bead-table friction; bead-bristle contact and friction. Each brush is 20 strands of two segments that bend on the table, stick and slip on it, and give way to beads. Beads move only through these forces. Resting beads are put to sleep until hit; raised ones are re-checked every frame so none hangs unsupported.
- **Masks:** beads projected into the camera, blurred and thresholded, minus the robot and simulated bristles.
- **Videos** (`render.py`): the simulated state over a still table image and brush textures, both cut from the dev videos (no video is stored). The novel view is from the far side, lower.

## What was fitted, all on the three dev videos
- Kinematics, camera, brush shape and mounting, arm and gripper shapes.
- 50 contact, material, start-state, mask and contact-geometry parameters (`params.json`), optimised with CMA-ES directly against `score.py`. These include the table height, which one camera cannot measure.

## Results
- Dev skill **0.95** (mean error 0.9, 0.9, 0.7 px; 14 to 18 px if nothing moves). Other random bead layouts give 0.949 to 0.953.
- Expect less on new videos, **about 0.94**. In a leave-one-video-out test of an earlier version with fewer parameters, held-out skill was 0.935, 0.935 and 0.951. That test refitted only the optimised parameters; the calibrations had seen all three videos.
- With the brushes held clear of the table, or the robot frozen, the beads do not move.

## What is wrong
- **Contact is not where the brush is drawn.** The fit shifts the bristles that touch beads, on average by about 8 mm (left) and 15 mm (right), up to 2 cm. Bristles are drawn, and hide beads, at the calibrated position. Beads can therefore start moving a little before or after the drawn bristles reach them. This offset absorbs errors I did not identify (calibration, bristle bending); it is not a measured property of the robot.
- **Swept beads cover 25 to 30% too much area** (5% at the start). The real heap piles up and stays compact; mine spreads into bands one or two beads too wide. More layers made it much worse.
- **Small clumps and stragglers** left behind in the real videos are often missing or in the wrong place, so the inner edges of the letter are too clean.
- **Parameters are not physical measurements.** Bead size, friction and stiffness compensate for each other; several quite different sets scored almost equally. Bead speed is capped and resting beads are frozen for stability.
- **Looks:** the arms are simple solids with flat black shading; the wrist cameras, cables and gripper ribs are approximate. Beads are more uniform than the real grains, and bristles are smoother. In the novel view, the table beyond the recorded frame is filled in and the room is plain grey.
- The solver is compiled for x86-64 with AVX2 (`g++` line at the top of `beads.cpp`).
