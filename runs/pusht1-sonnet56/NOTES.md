# Push-T simulator

## How it works
- **Physics (`physics.py`, own engine):** quasi-static planar pushing. The block is two rectangles, table friction is an
  ellipsoidal limit surface (radius `c`), and the round stick touches it with Coulomb friction (`mu`, sticking or
  sliding). The stick follows the recorded `tip` positions in 1 mm substeps. Only the initial pose comes from the video.
- **Initial pose:** (x, y, angle) fitted to `mask_T.png` with the calibrated camera; pixels the robot may hide are
  down-weighted.
- **Prediction:** per-frame median of 32 runs with very small changes of parameters and initial pose. On dev this is
  slightly worse than the single nominal run; it is kept as a hedge against near-miss contacts (not proven to help).
- **Rendering:** own software rasteriser (no GPU/OpenGL). The arm is a primitive-shape UR5e placed by numeric IK with
  a vertical stick. The recorded view is drawn over `plate.png`, a still of the empty scene (per-pixel median of the dev
  video with robot and block removed), colour-matched to the test's first frame. It contains no motion.

## Fitted, all on the one dev video
- Camera pose and focal length: from 17 hand-marked stick-tip pixels (errors about 1 px).
- Block: bar 16.2 x 4.3 cm, stem 11.8 x 4.3 cm, height 3.2 cm; table 1 cm below the tip plane (from `truth.npz`).
- Physics: `c` 8.8 cm, `mu` 0.26, stick radius 1.23 cm, tip offset, centre-of-mass shift and time lag all near zero.
  Fitted on overlapping windows and the whole run, with priors pulling towards physically expected values.

## Result on dev (in-sample)
Skill 0.95 (mean error 3.4 px). Rendering the block at poses fitted to the truth gives 0.997, so the rest is dynamics.

## What is wrong
- **The 0.95 is optimistic:** parameters were fitted to this video. In a split test on parts of it, fits from a few
  contacts generalised poorly. Expect clearly worse on the test video.
- **Sensitive:** perturbing parameters by plausible amounts changes some contacts and the error grows several-fold.
  The simulation is open loop, so one missed or wrong contact persists to the end.
- No inertia, no tilting, a single friction value; the stick is assumed vertical and the table flat.
- The drawn arm is approximate (flat shading, simplified joints, guessed cable, small size and position errors);
  shadows are rough and the novel view's room is schematic.
