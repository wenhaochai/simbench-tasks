# Push-T simulator

`python sim.py IN OUT [--render]`. Files: `sim.py` (entry), `geo.py` (camera, block shape, start-pose fit), `physics.py` (dynamics, plain Python, under 1 s per video), `video.py` + `render.py` (videos only), `geom.json`, `params.json`.
Dev score: skill 0.968 (mean error 1.3, 0.7, 3.6 px). This is in-sample; see below.

## How it works
- **Camera**: pinhole, fitted to stick-tip pixels in the dev videos and to the block silhouettes.
- **Start**: x, y, angle of an extruded T fitted to `mask_T.png`. Masks are that T projected, so they include hidden parts.
- **Physics**: planar rigid body, 2 ms steps. The only driven body is the stick (a disc following `tip`). It acts on the T's bar and stem separately (so both at once in an inner corner) through a damped spring along the normal and Coulomb friction. The table gives Coulomb stick-slip friction at support points; most of the weight rests on three "feet" at the ends of the T (a print that is not quite flat), the rest is spread over the face. A push above table height shifts weight between them. Nothing else moves the block; no correction before or after. Halving the time step or doubling the support points changes dev errors by under 0.5 px.
- **Videos**: own rasteriser; UR5e kinematics posed by inverse kinematics; 3D table, wall and pedestal for the novel view. The camera view draws over `assets/plate.png`, a static picture of the empty scene (per-pixel median of dev frames with the block masked out), relit to match `first.png`.

## What was fitted
- Block: bar 16.0 x 4.1 cm, stem 11.8 x 4.2 cm, 3.4 cm high. Stick bottom 1.9 cm above the table (from contact distance).
- Stick position = logged `tip` + (-9, +1) mm: a calibration of where the robot's stick is.
- `params.json`: contact radius 13 mm; friction 0.12 (table), 0.17 (stick); contact stiffness and damping; 97% of the weight on the feet; centre of mass 5 mm off centre; load shift; inertia 0.76 x uniform; time lag -3 ms. Found by CMA-ES on full and 6 s rollouts of the 3 dev videos, with new random start perturbations each generation.
- Video looks only: block brightness against table position.

## What is wrong
- **Fragile**: the stick often passes close to the block on its way to the next push. A small accumulated error turns a miss into a hit (or the reverse) and the rollout does not recover. With about 1 mm / 0.6 deg of start noise the dev mean is 6.3 px, not 1.8; on video 1 the median is 3.5 px but one run in ten exceeds 35 px.
- Only 3 videos, ~17 parameters: overfitted. A slightly earlier fit of this model to videos 2 and 3 alone gave 9 px on the unseen video 1 (skill about 0.86; 15-29 px with start noise). Expect numbers like these, not the dev score, on new videos.
- Friction, inertia and the three feet are effective values inferred from motion, not measurements.
- Planar: no tipping or lifting; contact height only enters through the load shift.
- Rendering: the arm's shapes are approximate, shadows are faked, the background is a fixed picture.
