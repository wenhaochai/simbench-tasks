# Beads swept by two brushes: how the simulator works

**Run:** `python sim.py IN OUT [--render]`: about 6 s, or 20 s with `--render`, on one CPU thread. `sim.c` is the physics core and the rasteriser (`libsim_avx2.so` and `libsim.so` are its compiled forms; if neither loads, `sim.py` compiles it). `scene.py` draws. `params.json`, `calib.json` and `robot_dims.json` hold the fitted values.

**Physics (3-D discrete elements, own code).** About 1000 spheres lie on the table. Forces on a bead: gravity, and contact with dissipation (Hunt-Crossley) and Coulomb friction against other beads, the table, the bristles and the metal ferrule. Nothing else moves a bead: no attachment, no path rule, no correction. `robot.npz` only places the ferrules, the bristle roots and the drawn arms.
Each brush is 28 x 3 rods. The root of a rod is fixed in the hand. Its tip is a compliant point with a bending spring, damping, coupling to its neighbours, a (nearly) constant bristle length, friction on the table, and the reaction of the beads it touches.

**Start state.** One dense layer of beads without overlaps fills the first mask. More beads (21 % of that layer) rest in its hollows. The pile settles under gravity before frame 0. Red spots of the mask that lie on a brush (reflections) are dropped.

**Masks.** One run with a fixed random seed. Beads are drawn as spheres into a z-buffer together with brushes and arms; a pixel counts if at least half of it shows beads. The drawn bead radius is 5.1 mm, larger than the physical 4.1 mm: a single bead then covers 8 px, as in the real masks (video blur).

**What was fitted, all on the three dev videos**
- Camera, place of the left base, joint offsets, camera delay (1.1 frames) and brush shape in each hand: from hand-labelled brush corners, edges and bristle tips. Remaining error 1 to 1.6 px.
- The arm is an AgileX Piper; its kinematics reproduce the recorded hand pose within 0.5 mm. Gripper sizes: from the robot silhouette.
- Friction, damping, bristle stiffness and thickness, bead radius, amount of beads in the second layer, small brush offsets: CMA-ES on the score, over several random seeds.

**Result on the dev videos** (`score.py`): skill 0.925; error 1.2 / 1.2 / 1.3 px, against 14.5 / 17.0 / 18.2 px if nothing moves. Other random seeds give 0.924 to 0.932. The model was fitted on these same videos and has no held-out check, so expect less on new ones.

**What is wrong with it**
- The swept piles cover about 25 to 32 % more area than the real ones. The score hardly punishes this.
- A thin strand of beads stays behind at the upper end of the brush in some strokes; the real videos show less of it. Single stray beads are not predictable.
- The depth of the real pile cannot be seen. The second layer is inferred from the score and is the same for all videos.
- Beads slide but do not rotate; all are smooth spheres. Friction values are effective ones (bead-bead 0.86, bead-table 0.13), not measured, and absorb some calibration error.
- Bristles are a few coupled rods, not thousands of hairs, so beads slip through or around the brush in slightly other places.
- Arms and grippers are simple shapes without cables, so occlusion near the gripper is off by a few pixels. Red reflections on the metal are not drawn.
