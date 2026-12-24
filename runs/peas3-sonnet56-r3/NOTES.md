# Pea-scooping simulator

## Run
`python sim.py IN OUT [--render]`. `engine.so` is built from `engine.c` (`gcc -O3 -march=x86-64-v3 -ffast-math -shared -fPIC`); if it does not load, `sim.py` recompiles it.

## How it works
- **Robot.** The joint chain was recovered by fitting axes and offsets to the recorded `hand` positions (reproduced to machine precision), which also gives the hand orientation. Joints are interpolated to every time step. The gripper value is not used.
- **Scoop.** Three thin triangular plates (two sides and a back, open on top) fixed in the hand, plus two capsules for the handle and wrist.
- **Scene.** Box and tray are open rounded-rectangle containers on a table plane.
- **Peas.** About 6500 spheres of 8.4 mm (+-8 %), position-based dynamics (2 ms step, 2 iterations), Coulomb friction, gravity, inelastic contacts, no rotation. All pea motion comes from this solver. Deterministic unless the time limit guard acts.
- **Start state.** A settled bed in the box at a fixed fill level. It is not shaped to `mask_peas.png`.
- **Outputs.** One run. Masks are the visible spheres after occlusion by scoop and containers (with a 3x3 closing), cut to `region.png`. Grams = spheres in the tray x a fitted mass. Videos come from a small rasteriser; the camera video draws over `first.png`, the novel view textures the table with it.

## Fitted on dev/1-3
Camera (focal length, pose) and scoop vertices from hand-clicked corners (about 2 px). Box and tray outlines from the first frame. Heights, fill level, an 18 mm downward scoop offset, friction coefficients, pea size, drawn splat size and mass per sphere by comparing with the truth masks and scale.

## What is wrong
- The same three videos were used to fit and to score, so dev scores are optimistic.
- The 18 mm scoop offset and the physical box wall (18 mm taller than the drawn one, so the heaped bed does not overflow) are corrections for geometry or material errors I did not resolve. Without the offset the scoop lifts too little.
- The amount per scoop is the weakest part: it depends strongly on fill level and pea size. Tray mass is off by up to tens of grams, most for the largest pour.
- Peas land slightly nearer and spread less in the tray than in reality (no rolling or bouncing).
- Peas are spheres, larger than real ones; no shadows; the arm is drawn as plain tubes.
- If a run would exceed the time limit (slow or loaded machine), the solver drops to coarser settings, which changes the result.
