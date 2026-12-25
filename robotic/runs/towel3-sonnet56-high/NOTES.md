# Towel-folding simulator: notes

`python sim.py IN OUT [--render]`. About 6 s without `--render`, about 40 s with it, one thread.

## How it works
- **Physics** (`engine.cpp`, own engine, shipped as `engine.so`; rebuilt from source if it does not load): the towel is a
  grid of particles about 13 mm apart (XPBD, 40 substeps per video frame) with stretch, shear and bend constraints,
  gravity, air drag, self-contact, and Coulomb friction against itself, the table and the robot.
- **Robot**: the kinematics were recovered from `robot.npz` itself (6 revolute joints; reproduces `hand` to 1e-15 m).
  Each gripper is three rigid boxes (two fingers, carriage) posed from the joints and the gripper opening. They are
  kinematic: they push the cloth and are never pushed back. Grasping and pressing happen only through this contact and
  friction. Nothing is attached, and nothing reads the gripper value except to place the fingers.
- A cloth at rest with no robot part nearby is not integrated (no unbalanced force acts on it). This only saves time.
- **Start state**: a flat grid whose outline is `mask_towel.png` projected onto the table.
- **Masks**: towel triangles z-buffered against a model of both arms, from one simulation run.
- **Videos**: own rasteriser. Towel texture from `first.png`; table from `first.png`, with `table_plate.jpg` (an
  empty-table image made once from the dev videos, heavily smoothed) where towel or grippers hide it. `novel.mp4` looks
  from the far side of the table (lamp glare softened there, since a reflection moves with the viewpoint).

## What was fitted (once, on the dev data; nothing per test video)
- Camera (pose, focal length, lens), position of the right base and a 55 ms video/log offset: hand-clicked fingertips and
  the condition that the towel is a rectangle (about 3 px).
- Physics and contact (table height, frictions, damping, stiffnesses, finger size, small hand offsets, about 25
  numbers): CMA-ES on the score of all three dev videos, with random placement errors added so that grasps are not lucky.
- Shape of the gripper details that hide towel pixels: dev masks.

## What is wrong with it
- **The dev score is optimistic.** All three videos were used for fitting, and no video was held out.
- **Sensitive numerics.** Friction and stiffness depend on the time step and mesh; the fitted values only work at the
  shipped ones (30 or 60 substeps make grasps fail). The parameters are effective values, not measured properties.
- **Grasp margin.** A hand placed about 1.5 cm further from the towel edge than recorded can miss it. In jitter tests
  one dev grasp was clearly more fragile than the other two.
- **Snagging.** Friction on the robot fitted high (3.9): in a test with the gripper forced open, a finger still caught
  the towel edge, dragged it up and let it slide off. A real smooth finger would probably carry it less.
- **Folded shape.** The overall fold is right, but the creases and the rolled tip of the flap differ from the real towel,
  and the final outline is off by a few millimetres.
- **Cables.** The loose camera cables are drawn in the videos but left out of the masks: a model of their sag was not
  accurate enough to help, so pixels they hide count as towel.
- **Appearance.** The arms are simple shapes, shadows use one light, and the side view has no real room behind the table.
