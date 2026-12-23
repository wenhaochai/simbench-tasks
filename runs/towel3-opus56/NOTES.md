# Towel-folding simulator

**Run:** `python sim.py IN OUT [--render]`. One simulation from the first frame to the last; masks and both videos show that same run.

**How it works**
- `model.py`: YAM arm kinematics (recovered from `joints` -> `hand`, exact), one calibrated camera and two arm bases, start state of the towel, call of the physics.
- `engine.c` (`engine.so`; rebuilt with gcc if it cannot be loaded): towel = grid of mass points (10 mm), solved by small-step XPBD at 1500 Hz. Forces: gravity, air drag, stretch, shear, bending, inner friction, self contact, table contact, finger contact, Coulomb friction at every contact.
- `robot.npz` only moves the robot: two wedge-shaped fingers and a palm per arm, convex rigid bodies. The fingertips yield upwards when they would go through the table (compliant arm). The grip motor has a limited force: the fingers stop on the cloth they squeeze.
- There is no attachment, no grasp flag and no path correction. A grasp exists only while pad normal force and friction hold it, and it can slip or miss. The recorded gripper value sets the finger opening and nothing else.
- Start state: the outline of the towel mask, projected on the table, gives a flat, stress-free sheet.
- `render.py`, `robot.py`: z-buffer renderer. Colours come from the first frame only (towel texture, table with towel and arms filled in). Arms are simple solids. `novel.mp4` looks from across the table.

**What was fitted (on the three dev videos)**
- Camera, lens, bases: finger positions seen in the frames, finger-table contact, and the towel being a rectangle.
- Sizes of the robot solids and cable loops: dark pixels of the frames.
- Friction, stiffness, density, layer softness, grip force, finger tip size (`params.json`): random and local search on the dev silhouette error, one common set for all runs. The final set was chosen because it also worked with the arm bases shifted by a few mm, not because it scored highest once.

**What is wrong with it**
- Folding is sensitive: a few millimetres at the grasp change the final shape. The silhouette error is mostly in how the flap lands, not in whether it folds.
- The camera model was fitted from few points; 2-5 px errors remain at the finger tips.
- The mesh is coarse (10 mm), so small wrinkles and tight crumples are missing, and mesh parts can still get caught across a finger.
- The towel is flat and even at the start; its old creases, hems and thickness are not modelled.
- Fitted values are effective numbers for this mesh and step, not measured material data.
- Cables follow the hand rigidly; arm links are boxes; shadows come from one lamp.
