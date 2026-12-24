# Bead-sweeping simulator

`python sim.py IN OUT [--render]`

## How it works
- **Robot** (`scene.py`): the brush pose is the recorded hand pose times a fixed offset. Log and video are offset in time: the camera calibration gives 1.3 frames, the fit on beads adds +0.8, so the simulation uses about 0.5. A 6-joint chain fitted to (joints, hand pose) reproduces the hand to 3 mm and poses the other links, used for occlusion and drawing.
- **Camera**: pinhole with radial term; vertical focal length = 1.33 × horizontal (the picture is squashed to square). Fitted to the yellow tape on the grippers (about 700 detections) and hand-marked bristle-tip corners, with constraints: level arm bases, one table plane, the black frame is a rectangle. Median error 2-3 px.
- **Start state**: spheres on a jittered hexagonal grid over the first-frame bead mask, back-projected to the table, with a sparse second layer. Seeded, so runs repeat.
- **Dynamics** (`beads.c`, position-based, 80 steps/s): gravity, table contact and friction, bead-bead contact and friction, and contact and friction with each brush as a moving tapered plate. Bristle softness is partial penetration correction with a capped push and a reduced vertical normal. Beads change only through these. Slow beads are set to rest (static friction), and steps are skipped while all beads rest and no brush is near.
- **Masks**: beads drawn as discs, minus the silhouette of the robot model.

## What was fitted (on the three dev videos)
- Camera, right-arm base, time lag, brush offsets (above).
- Robot shape sizes (`geo.json`), against robot silhouettes.
- About 30 contact and geometry parameters (`params.json`), by CMA-ES on the score.

`score.py` on dev gives 0.931 (mean error 1.1-1.2 px; 14-18 px if nothing moved), about 2 s per video, under 20 s with `--render`. These are the videos everything was fitted on; expect less on new ones.

## What is wrong with it
- **Fitted brush offsets**: the contact brush is shifted by up to 2 cm sideways from the drawn, camera-calibrated brush (`dx*`, `dy*`, plus yaw/pitch/roll corrections of up to about 10°). This probably stands in for bristles bending and flicking beads, which are not modelled. Beads can move slightly before the drawn brush reaches them, or pass under its edge. On a very different motion this correction may be wrong.
- Simulated beads are far fewer and larger than the real ones, and drawn about twice their contact radius. Single stray beads and thin trails are poorly reproduced.
- With the robot held still the start pile still settles a little (its silhouette grows by about 13%, a 0.2 px shift).
- Bristles are a rigid plate: no bending, no beads caught between hairs.
- The arm is made of simple solids; no cables or shadows. The table picture is the first frame with beads and brushes inpainted, so it smears where they were. In `novel.mp4` it is a flat texture and unseen areas are plain colour.
- The black arm bases in the picture are flat texture.
- `beads.so` is built from `beads.c` (command at the top of the file); if it does not load, `gcc` is called at run time.
