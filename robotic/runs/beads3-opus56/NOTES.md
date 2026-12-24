# Bead sweeping simulator
**How it works.** `sim.py` runs a 3D discrete-element simulation (own C engine, `dem.c`) and draws the result (`raster.c`, `render.py`).
- *Beads*: equal spheres with gravity, spring-damper contacts and Coulomb friction with stored tangential springs, bead-bead and bead-table. They do not spin or roll. Beads at rest are put to sleep until something touches or moves them. Nothing else ever acts on a bead.
- *Brush*: each brush has 24 x 3 bristle tufts. The root of a tuft is fixed to the ferrule; the tip is a free mass held by a bending spring, an axial spring and springs to neighbouring tufts. Tips rub on the table. Tufts are capsules that push beads by contact and friction and are pushed back by them. The wood, the ferrule and the arm do not touch beads.
- *Robot*: `robot.npz` moves only the tuft roots and the drawn arm. The motion is interpolated between the 10 Hz samples.
- *Start*: the red area of `mask_beads.png` is projected to the table and filled with a slightly jittered close packing plus extra beads on top; it settles under gravity. Red pixels lying on the brush are ignored.
- *Masks*: beads are drawn through the calibrated camera behind the brush and arm, in one run, without any correction.

**What was fitted.**
- Camera (focal length, 4:3 squeeze, lens distortion, pose), right-arm base pose, brush shape in each hand and the time offset between video and robot log, from hand-marked brush corners in the dev videos (about 1-2 px error). The hand poses match the kinematics of the AgileX Piper arm, used to draw the links.
- Bead radius, depth of the layer, frictions, bristle stiffnesses, brush thickness, small tip offsets, table height, a time-offset correction (total about 1.5 frames) and the drawn bead size: one set for all videos, by an evolution search (CMA-ES) on the three dev videos with `score.py`.

**What is wrong with it.**
- The three dev videos were used for the fit, so their score (0.913; 0.907-0.909 with other random start layers) is somewhat optimistic for new videos.
- The swept hole in the letter is a few px too small at its left end; some beads escape in thin lines at the ends of the brush, and a few are thrown too far. The real edges are more ragged.
- Real beads can roll and are not perfectly equal; the depth of the layer is a constant, not seen from the picture.
- Fitted stiffness and friction are effective values and absorb these errors; they are not measurements (the bristle-bead friction, about 2, is at the bound of the search and also stands for beads catching between bristles).
- Arms, gripper and wrist camera are drawn from simple shapes, without cables or cast shadows. In `novel.mp4` table parts outside the recorded view are filled with extrapolated colour.
