# Rubber-band simulator: notes

**Run:** `python sim.py IN OUT [--render]`. Writes `OUT/masks.npz`; with `--render` also `camera.mp4` and `novel.mp4`.
Own engine (position-based dynamics, numpy only). About 8-12 s per dev case, including render.

## How it works
1. **Camera.** One fixed pinhole matrix `P` (base frame to pixels, focal about 733 px, camera centre about (0.27, 0.00, 0.50) m). Fitted to dev data in two steps. (a) Gripper points: the lowest purple pixel per frame, matched to `hand`, gave an inlier set by RANSAC. (b) Held frames: while the band is held, the projected `hand` should lie on the true band mask (distance-transform term). The fit is stored in `sim.py` as constants.
2. **Band start.** The first-frame ring mask gives a centreline by ray midpoints from its centroid. It is back-projected onto the board plane `z = ZB` and resampled to about 4 mm spacing. Local half-widths come from the mask's distance transform and are used for rendering. At frame 0 the simulated silhouette has IoU about 0.8 with the mask.
3. **Physics.** Closed chain of particles, 25 substeps per frame, 10 constraint iterations.
   - Stretch: distance constraints, one-sided. The loop length is the limit, so the band is effectively inextensible.
   - Board: plane `z = ZB`, friction 0.5.
   - Pillars: vertical cylinders at the green-blob positions, friction 0.4.
   - Gripper: two kinematic jaw plates at the recorded `hand` point, closing along base x, 6 cm long along base y, 3 cm tall. Their separation follows the recorded gripper value (0.4 cm closed to 6 cm open). The recorded value moves only the robot's own jaws.
   - Friction: tangential motion relative to the moving collider, limited by the accumulated contact force (sum of pushes, so opposing jaws still grip).
   - No grasp rule, no attachment, no path correction. The band is held only if friction against the jaws holds it.
4. **Silhouette.** Union of thick segments and discs through the projected particles, with local half-widths.
5. **Render.** `camera.mp4`: first frame with the band inpainted out, simulated band drawn on top, jaw marks at the projected hand. The arm is not drawn. `novel.mp4`: synthetic board and pillars seen from (0.02, -0.55, 0.42) m, looking at (0.30, 0, -0.02) m.

## Constants (fitted or tuned on the dev videos)
- `P`; pillar base positions and radii; `ZB = -0.058` (hand height at grasp); `HP = -0.035` (hand height at release).
- Jaw geometry and friction; iterations; stretch limit.

## Dev result (skill = 1 - error / static error)
- **0.619.** Per-case mean error 22.8 / 22.8 / 33.6 px, against 74.3 / 66.1 / 70.7 px if nothing moved.
- Optimistic: the constants were chosen on these three videos, by small one-at-a-time sweeps.
- Sweeps that did not help or were worse: stretch limit 1.2-1.6 (worse), pillar top height and pillar friction (no effect), pillar x-offset of 1-4.5 cm (no gain), board height -0.05 / -0.07 (-0.07 much worse), jaw closing along base y (0.48 vs 0.62), particle spacing 3 mm (about the same).

## What is wrong
- **Pillars.** In the current runs the band never touches the pillar cylinders. It is released on the board, a few cm short of the pillars, where the real band lies over their tops. Real back-projection of the final band puts it at x about 0.33 m, while the pillar bases come out at x about 0.37-0.40 m. I did not resolve this, so the late-frame overlap is partly a perspective coincidence.
- **Stretch.** The real band stretches around the pillars. The simulated one cannot. Realistic stiffness is not resolvable at this time step and particle mass, so the band is kept inextensible.
- **Grasp and transport.** The jaws are plates, not fingers. Their orientation is a guess, since only hand position is given. Transport paths differ from the real ones in some frames (for example case 1, frames 60-100).
- **Calibration.** Fitted to a few hundred detections and to held-phase overlaps. Accuracy away from the grasp region is unknown, and it affects pillar and board height.
- **Not modelled.** Occlusion by the arm (truth masks exclude occluded band pixels), the arm body in `camera.mp4`, band thickness change with height, twist of the band.
- **Overfitting risk.** The dev score is optimistic for the same reason as above. The test has three other videos of this scene.
