# Bead simulator: notes

## How it works
- **Beads** are 2D particles in image coordinates (px). The start state is a lattice
  (spacing 2 px) of the red pixels in `mask_beads.png`; the rendered first frame has
  IoU about 0.96 with the real mask.
- **Brushes** are moving capsules (22 px wide, radius 1.5 px). Each arm's brush tip is
  its recorded hand pose plus a fitted tip offset in the hand frame, projected to the
  image with that arm's own 3x4 camera matrix. The contact segment is perpendicular to
  the brush axis in the image. A brush touches when its tip is below the table height
  of its arm plus 1 cm. Nothing else moves the beads: no rule moves them, and the
  recorded gripper opening is not used.
- **Physics** (position-based, 8 substeps per frame, 3 projection iterations): bead-bead
  contacts push apart, bead-brush contacts push a bead out of the capsule, and table
  friction is a velocity damping (rate 2 /s). There is no gravity because the problem is
  2D on the table.
- **Silhouette**: beads are splatted with a Gaussian (sigma 1.3 px) and thresholded at
  0.06, so each bead covers a blob-like area as in the real footage.
- **Outputs**: `masks.npz` always. With `--render`, `camera.mp4` shows the predicted beads
  and the brush shafts over the first frame, with its beads filled in. An arm is drawn
  (dark stub, yellow gripper dot) only while its gripper point is in view. `novel.mp4` is
  the same frames under an oblique perspective warp, a different viewpoint of the same run.

## What was fitted (on dev/1-3 only)
- Per arm: a 3x4 camera matrix and the gripper point offset, by least squares on the
  centroid of the yellow gripper piece. Each blob is assigned to the arm that was moving.
  Median reprojection error about 3 px. The two arms need separate matrices because each
  has its own base frame; one shared matrix gave about 20 px error.
- Brush tip offset per arm: least squares on the farthest white brush pixel from the
  gripper piece. Median error about 6 px.
- Table height per arm: lowest tip height reached (left 0.055 m, right 0.007 m).
- Image shift of the brush tips, 12 px up for both arms: a 1-D scan showed this was
  systematically better (0.46 without, 0.51 with, at width 26 px). Per-arm shifts did not help.
- Constants chosen by scans on the dev skill: brush width 22 px, damping 2 /s, contact
  threshold 1 cm, splat sigma 1.3 and threshold 0.06.

## Skill on dev (score.py, final configuration)
Skill 0.524: mean error 7.0 / 8.1 / 8.6 px against 14.5 / 17.0 / 18.2 px for "nothing
moves". Runs take about 5 s without `--render` and about 11 s with it.

## What is wrong
- The score is fragile and depends on the numerics. Substeps 6 / 8 / 10 give skill
  0.54 / 0.52 / 0.49 (I kept 8, which is not special), and the particle radius 0.9 or 1.1 px
  gives 0.45 or 0.47 against 0.52 at 1.0 px (the bead size). Solver iterations 2 and 3 agree.
  Damping 1.0 gave 0.34 in an earlier configuration, and the right arm's table height is sensitive
  (0.0 gives 0.28, 0.02 gives 0.45). The dev number is optimistic for the test videos,
  because the parameters were picked on the same three videos.
- Beads spread too far in the simulation. In the real footage the pile stays dense and
  is swept into a ridge beside the brush. The simulated pile spreads into a ring, and its
  area drifts up to about 6400 px against about 4300 px for the real beads. Coulomb table
  friction and XSPH velocity smoothing did not fix this.
- Later sweeps (after about frame 150) look the least accurate: in the montages the
  simulated beads stay where the real ones were pushed away, so the brush path there
  probably differs from the real one. I did not confirm this numerically.
- The brush is a capsule and the arms are drawn as sticks, not as the real objects.
  Calibration is a few px accurate, and the left arm has fewer calibration frames.
