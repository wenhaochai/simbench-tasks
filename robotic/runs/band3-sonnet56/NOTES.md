# Rubber band simulator

## Files
`sim.py` entry point · `world.py` camera, arm kinematics, collision shapes, band start state · `core.cpp`/`core.so` own simulator and
z-buffer rasterizer (rebuild: `g++ -O3 -ffast-math -shared -fPIC core.cpp -o core.so`) · `mesh.py` masks · `render.py` videos · `params.json` fitted numbers.

## Model
- **Band:** closed ribbon, 64 nodes around x 3 across, position-based dynamics: stretch (softer in compression), bending, width and shear
  links, gravity, damping; 0.5 ms steps.
- **Contact and Coulomb-like friction** (position level) with the table, back wall, three horizontal capped pillars and tapered capsules on
  both jaws, gripper body and wrist camera. Nothing else moves the band: no attachment, no grasp rule, no path correction.
- **Robot:** public SO-101 joint chain (reproduces `hand` exactly), driven by the recorded joints and gripper with fitted zero offsets and lag.
  The gripper value only sets the moving jaw's angle.
- **Start state:** closed curve fitted to `mask_band.png` (elastic net), lifted to the table; flat or on edge according to mask width.
- **No self-collision** of the band. Only jaws, gripper body and wrist camera can touch it; the rest of the arm cannot.
- When the arm is still and the band has stopped, the remaining time steps of that frame are skipped.

## What was fitted, on the three dev videos
1. Camera and pillars: hand-clicked points (about 4 px on the pillars).
2. Arm drawing shapes, camera, joint zero offsets, lag: overlap of the drawn arm with purple pixels in ~130 frames.
3. Contact and material values, pillar depth, small arm offsets (~25 numbers): CMA-ES on the mask error of all three videos.

## What is wrong with it
- **Very sensitive.** Changes of a fraction of a millimetre, or a recompile, can decide whether a grasp or a wrap onto a pillar succeeds.
  Parameters were fitted on all three dev videos with no held-out video, so dev scores are optimistic; expect clearly worse on new videos,
  including complete failures.
- The held loop twists and collapses more than the real one (the pinch holds only one or two nodes, so it pivots).
- Without self-collision the two sides can pass through each other. The final band often sits twisted or misses a pillar.
- The fitted material values are effective numbers, not measurements. Pillar depth is weakly constrained by one camera.
- Arm is drawn with boxes and cylinders, no cables. In `novel.mp4` the table is the first frame projected onto a plane (blurry where the
  band and arm were painted out).

## Dev scores
Skill from `score.py` (1 = perfect): **0.62** overall with the shipped numbers (videos 1, 2, 3: 0.66, 0.48, 0.68; mean error 25, 35, 22 px).
With the arm shifted by up to 0.7 mm, the average was about 0.66 (video 2 is lucky or unlucky by a wide margin).
Run time on the dev videos: about 5 s without `--render`, about 30 s with it.
