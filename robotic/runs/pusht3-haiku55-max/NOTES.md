# Pushing simulator for the red T-block

Run: `python sim.py IN OUT [--render]`. Constants are at the top of `sim.py`.

## How it works
1. **Camera.** The table-plane homography H (table metres -> image px) comes from 10 stick-tip
   positions. I read the tip pixel by eye on frames of the three dev videos and paired each with
   `robot.npz` `tip` (fit residuals 1-3 px). With the principal point at the image centre, H gives
   a pinhole camera: f = 291 px, centre about 1.08 m in +x and 0.69 m above the table. The same
   projection places the 3D block and the stick.
2. **Block.** A rigid T: bar 0.151 x 0.037 m, stem 0.113 x 0.037 m, height 0.030 m. Fitted to the
   three first-frame masks (IoU 0.96-0.99). The silhouette is the union of the projected convex
   hulls of the two boxes, so the side faces are included, as in `truth.npz`.
3. **Start.** The table pose (x, y, yaw) is fitted to `mask_T.png`: a grid over yaw, then
   Nelder-Mead on IoU. Nothing else moves the block before frame 0.
4. **Physics (MuJoCo).** The table is a plane. The block is a free body with two box geoms, and
   gravity is on. The stick is a vertical capsule on two slide joints. In each substep it is set to
   the interpolated recorded tip with the tip's velocity, so the contact solver sees the stick
   sliding along the block. Friction is the elliptic cone with sliding coefficients only (condim 3):
   block-table 0.137, block-stick 0.789. Stick radius 12.5 mm (the visible stick is about 1.3 cm
   wide in the image), dt 1 ms. The contact is offset by (dx, dy) = (0, -4) mm from the measured tip.
   The block moves only through contact, friction and gravity. Nothing is attached or corrected,
   and the gripper opening is not read.
5. **Output.** Each frame's block pose is projected to a silhouette, and `masks.npz` holds them all.
   `--render` adds `camera.mp4`: the first frame with the block and stick inpainted out, then the
   block and stick drawn on top (the arm stays at its first-frame pose). It also adds `novel.mp4`:
   a synthetic table grid seen from the +y side, elevated, with the same block and stick.

## Fitting (in-sample)
- The friction coefficients were fitted by Nelder-Mead on the official error over the three dev
  videos. The stick radius was then set to the visible width, which gives the same skill.
- The stick offset was chosen on a small grid. Zero offset gives 0.49; dy -4 to -8 mm gives 0.62-0.66.
  The neighbourhood is not flat: dx -2 mm, dy -5 mm gives 0.55. So treat the offset as a calibration
  bias. A 1-2 px error in my hand-labelled tip pixels is 3-6 mm on the table.
- Dev skill (`score.py`): **0.661**, identical with and without `--render`. Per case: 9.2 px (case 1),
  13.3 px (case 2), 37.7 px (case 3), against 64.8, 42.9 and 63.7 px if nothing moved.
- Runtime: about 1-5 s per dev case, with or without `--render`.

## What is wrong
- **Case 3 is poor.** The real block is dragged about 23 cm along the stick: it rotates and slides
  while the stick stays on the stem's side. In the simulation the block rotates, the stick slides off its
  end, and the block stops. Case 3 stays near 40 px across the friction, radius and offset settings I tried.
  The cause is structural, not a parameter, and not the first-frame fit: moving the start pose by
  2 mm or 2 degrees changes case 3's error by under 3 px.
- **Sensitive to small changes.** The contact sequence is chaotic. Skill changes by several hundredths
  for a 2-mm change in the offset. Expect a lower skill on new videos than the in-sample 0.66.
- **Inactive settings.** Contact softness and torsion/rolling friction have no effect here, since the
  pair contacts use their own defaults and condim 3 ignores torsion and rolling. The fit confirmed this.
- **Model gaps.** The stick is a straight vertical capsule at the measured tip. The image shows it
  nearly vertical, but tilt, the real stick end and the gripper's contact height are not modelled. The
  block is rigid and planar, with a single sliding friction per contact pair. The arm is not simulated,
  so `camera.mp4` shows the arm at its first-frame pose. The novel view matches only in motion.
- **Calibration.** The homography rests on 10 hand-labelled tip pixels (about 2-3 px noise) and an
  assumed principal point. The stick offset may partly absorb calibration error.
