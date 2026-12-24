# Towel folding simulator

`python sim.py IN OUT [--render]`. One forward run from frame 0; masks come from that run.

## How it works
* **Robot.** YAM forward kinematics fitted to the joints/hand pairs (exact to 1e-15 m). `robot.npz` only moves the robot.
* **Camera and placement.** Pinhole with one radial term, both arm base poses, fingertip offsets and a -26 ms video/robot lag, fitted to landmarks in the dev videos (fingertips, wrist LED, towel corners; about 2 px).
* **Towel.** The outline in `mask_towel.png` is put on the table and filled with a 15 mm grid. Own C++ XPBD solver (`cloth.cpp`): stretch, shear, bending, gravity, air damping, Coulomb friction with table, fingers and itself (point-triangle). 30 substeps per frame.
* **Gripper.** Fingers are kinematic triangular prisms moved by the joints and jaw opening; jaw rail and wrist camera are boxes. A grasp happens only if the jaws squeeze cloth and friction holds it. Nothing is attached, steered or corrected.
* **Masks.** Towel z-buffered against arm surfaces carved from the dev videos (space carving per link), plus the camera cable loops while that arm is nearly still.
* **Pictures.** Own rasteriser: towel textured from `first.png`, table from `first.png` with arms and towel filled in, simplified arm model, shadow map; `novel.mp4` looks back from across the table.

## What was fitted, on the three dev videos
Camera, base poses, finger offsets, time lag, link shapes, cable curves; and by random search on the score: stiffnesses, damping, friction, thickness, fingertip size and height offsets (`params.json`).

## Results
`score.py` on dev: **skill 0.87** (mean error 1.8 / 1.5 / 1.3 px; nothing-moved 14.4 / 11.5 / 9.9 px). One thread: about 7 s per case, 50 s with `--render`.
The parameters have the best mean over four jittered start states (0.86-0.88). Changed motion: an arm turned so that it misses leaves the towel where it was; with the gripper held open nothing is held, but the low outer finger sweeps the edge and turns a corner over.

## What is wrong
* **Chaotic**: a millimetre of start state, or another compiler, changes how the flap settles. The dev score is optimistic (parameters chosen on those videos); expect worse, sometimes a different or failed fold, on new ones.
* **Shallow bite**: the gripper holds a strip of 1-3 cm at the edge, the videos show roughly 4-5 cm. The crease lands 1-4 cm toward the gripping side.
* **Folds do not always stay**: a raised part of the flap can slowly unroll after the robot has left. In dev case 2 a corner ends about 20 cm from where it lay at release; cases 1 and 3 drift a few cm. A crease-memory term helped only a little and not the score.
* Fingers are rigid: their tips go 1-3 cm below the table where the real soft ones bend, and the simulated grasp depends on it. Stopping them at the table let the thin sheet slip out.
* The towel is a thin sheet of point masses: no weave or anisotropy, flat-looking layers, sharp creases.
* Cables are rigid curves known only for a resting arm; arm shapes were carved from one viewpoint, so their depth is approximate. Table hidden in frame 0 is filled in smoothly.
