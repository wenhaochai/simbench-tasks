# Peas simulator: notes

## What it is
`sim.py` is a MuJoCo rigid-body model of the scene, in metres, with the table as the plane z=0.
- **Peas**: about 190 free spheres (radius 5 mm, 0.2 g) sampled from `mask_peas.png` in the box, dropped and settled for 1.5 s to form the start pile.
- **Box and tray**: static walls (0.2 m high) built from the two components of `region.png` (minAreaRect of each component, mapped to the table plane).
- **Scoop**: a kinematic open cup (floor and four walls) placed at the recorded `hand` position plus a fixed offset, with roll `-joint6` (wrist roll; the pour happens when joint 6 swings to about -1 rad). Nothing else is driven: the gripper signal is not used, and nothing is attached to the scoop.
- Peas move only by gravity, contact and friction with the scoop, the walls and each other. The physics step is 2 ms, 50 substeps per recorded frame (10 fps).
- `masks.npz`: pea discs of radius 5 px drawn at the projected pea centres, restricted to `region.png`. One run, no averaging.
- `scale.npz`: grams = 200 g x (share of predicted pea pixels in the tray). The 200 g total and the share rule are guesses from the dev scale curves, not fitted.

## What was fitted (by hand, from the dev videos)
- Table-plane to pixel map: an affine map from hand y to image u (1010 px/m, anchored on the box and tray centres) and from hand x to image v (1050 px/m, assumed sign). No camera calibration was done.
- Scoop height offset: the cup floor was set near the table at hand z around 0.10 m.
- Pea size and count: from the image area of the start pile.
- Scoop roll gain/offset: set from the joint trajectory, not optimised.

## Results on dev (`score.py`, run as shipped)
- Skill -0.036 (mean error 53 px vs 51 px for "nothing moves" on dev 1, similar on 2 and 3).
- The simulator is **worse than the static baseline**. It does not reproduce the transfer: the scoop never captures the pile, so the tray stays empty and the box keeps about the same peas. The static baseline (peas stay where they are) would score 0.
- The grams output is therefore about 0 for the whole run, far below the real scale (up to about 200 g on dev).
- Some peas are launched out of the box during scoop contact (a few reach more than 1 m away). They fall outside the region and do not affect masks, but it is a sign of a contact instability.

## What is wrong / not done
- No optimisation of the calibration or of the scoop parameters; the dev score was not used to fit anything.
- The scoop geometry is a guess (7 cm cup, 2 mm walls). A real scoop tilts and scoops from the pile, which this cup does not reproduce in the contact model.
- Pea-to-pea and pea-to-wall contact at 5 mm radius is a coarse approximation (about 190 peas instead of several hundred).
- `camera.mp4` is the first frame with simulated peas overlaid; the arm is not drawn. `novel.mp4` is a perspective warp of the same overlay, not a 3D render.
- Run time: about 90–125 s of CPU per dev video (461 and 452 frames), under the 180 s limit on one thread, but the margin is not large for longer videos.
