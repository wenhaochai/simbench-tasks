# Brush and bead simulator: notes

## How it works
- `sim.py IN OUT [--render]` builds the scene in the robot frame of the right arm.
- **Camera.** A pinhole 3x4 projection `P` (in `params.json`). It was fitted to the yellow tool clamp in the dev videos (HSV blobs, about 800 points, median about 3 px). One tool offset is shared by both arms (about 0.107 m along the hand z axis). A rigid transform maps the left-arm frame into the right-arm frame, with a translation of about 0.5 m.
- **Beads.** The first-frame mask is converted to table coordinates by ray-plane intersection at height `z0`. Spheres of radius 2.5 mm are placed on a hexagonal lattice, with spacing 1.05 x diameter to avoid drift, and kept where the mask is red. This gives about 1500 beads, one layer.
- **Physics.** MuJoCo: gravity, table plane at `z0`, sphere-sphere and sphere-table contacts with friction, and a single bead layer. Each brush is a kinematic box (mocap body) placed from the recorded hand pose and its rotation, with the box spanning hand-z 0.10 to 0.23 m. The brushes act only by contact. Nothing moves beads by rule, and the gripper opening is not used.
- **Output.** Bead centres are projected to pixels as discs. Pixels under a brush's projected footprint are hidden, as the brush is in front of them. With `--render`, `camera.mp4` shows the recorded view (inpainted first frame, red discs, the white blade and yellow clamp). `novel.mp4` shows the same bead trajectories from a second viewpoint.
- **Run time.** About 60 s for a 418-frame case on the loaded dev machine, and about 80 s with `--render`.

## What was fitted (dev only)
- Camera `P`, tool offset, and left-to-right frame transform, from the yellow clamp.
- Blade geometry: length (0.23 m tip) and width/thickness, checked by overlaying the projected box on the white blade.
- Contact parameters, by random search over the three dev cases: table height `z0` = 0.0463 m, solref time constant 0.05, bead friction 0.4, blade friction 0.2.

## What is wrong
- **Skill is low.** The official score on dev is 0.129 (per case 0.13 to 0.14 by my wrapper). The score is only modestly better than no motion.
- **Dust.** Beads in the simulation spray off the pile into a cloud of stray dots, from about frame 120 onward. The real beads form a dense ridge and an E-shaped remainder. Error grows in late frames.
- **Single layer.** The real pile is probably several layers thick where the brush enters. Stacking two layers made the pile spread and blow up, so I kept a monolayer. This is a known gap.
- **Calibration depth.** Camera depth is weakly constrained by the data, so the table height and the blade's height above it are uncertain. The left arm's height appears to be off, and its offset had almost no effect on dev skill.
- **Arms** are drawn as a simple stroke in the rendered videos, not as the real links.
- Only 3 dev cases were used to fit the parameters, so the test skill may be lower.
