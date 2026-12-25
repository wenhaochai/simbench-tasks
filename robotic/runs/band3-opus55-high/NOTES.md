# Band simulator: notes

## How it works
`sim.py IN OUT` simulates the band with a small XPBD-style solver (`engine.py`) and rasterises the visible
band into `masks.npz` (`render.py`, z-buffered against pegs and robot). `--render` adds `camera.mp4` (first
frame with band and robot inpainted out, simulated robot and band drawn on top) and `novel.mp4`
(synthetic oblique view), both from `video.py`.

* **Band**: closed ladder, 2 rails × 80 nodes, 600 substeps/s, 3 iterations per substep. Constraints are
  rail stretch, rungs and shear (30x softer in compression, so the ribbon can fold), and linear Laplacian
  bending at strides 1, 4 and 10 with EI split to keep the energy consistent. Without the coarse strides,
  a hanging loop collapses into a flat double strand. The rest curvature is the first-frame shape (mask
  centre line back-projected to the table), stored in the material frame. Physics width is 2.5 mm, so the
  band cannot straddle the 5 mm fixed jaw (that gave fake grasps that never let go). The mask is drawn
  7 mm wide.
* **Contacts**: nodes and rail-segment midpoints are tested as spheres against SDF colliders: table, board,
  capped-cylinder pegs, capsule links and box jaws. Coulomb friction is applied relative to the moving
  surface. Several contacts on one node are averaged, not summed (summing made closed jaws fling the band).
* **Gripper**: the fixed jaw plus a hinged moving jaw. The recorded gripper reading sets only the jaw angle.
  A point that entered through a gripping face is pushed back out through that face, so a squeezed strand
  cannot tunnel through a thin jaw. A node touched by both jaws gets 10x friction budget. Nothing is
  attached: grasp and release come only from contact and friction.
* **Robot**: kinematic only (PCHIP-interpolated joints every substep, SO-101 forward kinematics).

## What was fitted (from the three dev videos)
* Camera (pinhole + k1), jointly with joint offsets (wrist roll ~60°, a few degrees elsewhere) and a
  0.03 s time shift. Targets: purple robot silhouettes, fingertip detections, grasp points.
* Table plane, board plane and three horizontal capped pegs (from the green silhouettes). The board depth
  was chosen so the recorded robot paths do not pass through the pegs.
* Fingertip point, jaw sizes, jaw top height, closed-angle offset, jaw friction and compliance: found by
  random search, scored by whether the band is still held after lifting in all three videos.
* Band mass, EA, damping and friction are hand-set plausible values. EI was chosen by mean dev skill over
  six perturbed runs: 2e-5 → 0.45, 1e-5 → 0.49 (used), 5e-6 → 0.37. A circular rest shape was rejected
  because the band then springs open on the table before it is touched.

## What is wrong / limitations
* The outcome is chaotic. Tiny changes (damping 4.8 vs 5.0, mu_peg ±0.05) decide whether the band hooks a
  peg or slips out. Dev skill with the defaults is 0.507, but over perturbations it is about 0.3–0.57
  (mean ~0.42).
* The grasp is the weak point. The fingertip is uncertain by ~0.5–1 cm, so the strand can slide out when it
  snags on a peg (then every later frame is wrong). At release the band can also stay wrapped around the
  fixed jaw under tension and get dragged along.
* Robot geometry is crude (capsules and boxes). Contacts are node and segment spheres only: no
  self-collision, and twist is only weakly modelled.
