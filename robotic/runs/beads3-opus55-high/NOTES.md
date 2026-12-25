# Bead-sweeping simulator — notes

**Pipeline** (`sim.py`): read the first-frame mask, put beads on the table, run a physics simulation driven only by the recorded joint angles, then render what the camera would see in each frame.

**Robot and camera** (`scene.py`). The arms are AgileX Piper arms. Their modified-DH forward kinematics reproduces the recorded `hand` pose to within 3 mm. The world frame is the right arm's base, and the table is the plane z=0. The following were fitted to robot silhouettes (dark pixels) and brush silhouettes (white/yellow pixels) segmented from the dev videos:
- a pinhole camera with one radial distortion term;
- the pose of the left base;
- a model of each arm built from convex parts: cylinders for the forearm, wrist and brush handle, and boxes for the gripper and brush head. Each arm has its own grasp offset and roll.

Joint angles are cubic-spline interpolated to the 0.5 ms sub-steps. The robot data is shifted by a fitted latency (`lag` ≈ −0.10 s) to match the video clock.

**Start state.** Pixels of `mask_beads.png` are back-projected onto the table. Blobs lying on the model's rest-pose brushes are dropped (the ferrule has a red stripe). The region is filled with a jittered hexagonal layer of 7 mm spheres (areal fraction 0.89, ≈1400 beads), which then settles under gravity.

**Physics** (`beads.c`, my own small 3-D discrete-element engine, called through ctypes; it is recompiled with gcc if the bundled `.so` does not load):
- gravity;
- table contact: penalty force with damping, plus Coulomb friction applied as a velocity-level stick/slip step, so beads at rest stay at rest;
- bead–bead contact: spring-dashpot normal force plus tangential friction, viscous and capped by Coulomb;
- the brush: each arm's bristle block is a kinematic 3-D box, rigidly fixed to the flange and moved only by the joint angles. Beads touching it get a penalty force with damping and Coulomb friction against the box's local velocity. Beads can therefore be pushed, dragged under the bristles, pressed down, or pile up and climb.
- semi-implicit Euler with dt = 0.5 ms. A frame is skipped only when every bead is at rest and both brushes are above the bead layer.

Nothing moves a bead except these forces, and `masks.npz` is one run. A 2-D variant of the engine (`engine: 2d`) is kept in the code, but it is not used.

**Fitted on the dev set** (`params.json`; coordinate search and CMA-ES against `score.py`, averaged over 2 random start seeds, checked on 2 other seeds):
- the contact box of each brush relative to the visible head box: tip extension, width and thickness factors, offsets, and a rotation. The bristles splay, so the contact strip is wider and thinner than the visible head, and it is offset from it.
- friction coefficients: table 0.40, brush 0.40, bead–bead 0.76; bead stiffness and damping;
- the latency, packing fraction and bead size;
- the mask observation model. Beads are projected as discs of their physical size (scale fitted to ≈1.0), the disc image is blurred and thresholded at a high level. A dense layer gives a solid silhouette, while isolated stragglers vanish, as they do in the real segmentation (the smallest real blobs are ≈7 px, and lone beads are not marked). Then the robot model's silhouette is subtracted as occlusion.

An earlier version drew beads as dots at 0.4× their radius. That scored higher on dev (0.908), because the EMD forgives fragmented masks, but the masks no longer looked like the visible beads. I replaced it with the physical-size model above and refitted all the physics to it.

Dev skill: **0.903** (per video 0.90 / 0.91 / 0.90), and 0.903 averaged over two other start seeds. Run time is ≈5 s per video, or ≈14 s with `--render` (≈50 s for a 4× longer motion).

**Rendering** (`render.py`, `--render`):
- The background is `first.png` with the beads and the robot replaced by a smooth polynomial fit of the table's illumination.
- Beads are shaded spheres and robot parts are face-shaded convex polyhedra, drawn back to front.
- `novel.mp4` looks from the far side of the table: the table texture is re-projected from the recorded view, and the whole arms are drawn, including bases and upper arms.

**What is wrong / limitations**
- The brush is rigid. The bending of the bristles is folded into a fitted contact box, so the push does not depend on stroke direction or on how hard the brush is pressed. The simulated strokes leave more stray beads along their edges than the real ones do.
- Beads have no spin, so rolling is not modelled; the fitted table friction is an effective value.
- Contact is a soft penalty, so beads under a deeply pressed brush overlap the table by up to a few mm.
- The arm model is crude, so occlusion near the gripper and the white wrist camera is approximate, and the robot looks schematic in the videos.
- Everything was calibrated on three similar dev videos. The left base pose is less certain than the right one, and the very different strokes in the test may expose the fitted contact box.
- The observation model ignores lone beads. A few real stragglers that the segmentation does see are missed.
