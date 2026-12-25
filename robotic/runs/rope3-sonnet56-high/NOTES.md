# Rope simulator: notes

## How it works
* **Start** (`rope_init.py`, `simcore.py`): rope pixels found by a colour table, centre line lifted to the table through
  the calibrated camera, a knotted rope with its bead (~21 cm) laid on it.
* **Rope** (`engine.cpp`): own C++ solver (XPBD), 43 particles, 120 substeps per frame. An elastic rod with a frame per
  segment: no stretch; bending and twist against a rest shape that starts close to the lay in frame 0 and slowly
  follows the shape the rope is held in. The bead slides on it with friction.
* **Contact**: table, rope with itself, and the two fingers (convex solids posed from the recorded joints), with Coulomb
  friction and friction against rolling in a grip. The robot acts on the rope only through these. The gripper value
  only sets the jaw angle; no grasp rule, no correction of the run.
* **Images** (`render.py`, `video.py`): rope and arm drawn through the same camera; `--render` adds an empty-table
  picture, and a second viewpoint with a drawn table, paper and wall.

## What was fitted
* Camera, video/joint delay (-0.5 frame), joint offsets, jaw range, table tilt: from the finger stripes and paper
  edges in the dev videos (about 2 px).
* About 30 physical and contact values (`params.json`): cross-entropy search on the dev silhouettes, finger pose
  jittered by 0.4 mm in every trial, implausible corrections penalised; final set checked under fresh jitter.
* The drawn rope width matches the real one. A thinner rope would score about 0.03 higher only because a misplaced
  rope is then penalised less, so it is not used.
* Stored stills: `colour.npz` (colour table) and `background.png` (empty table assembled from dev frames, the part
  always hidden by the arm painted as wall). No video is stored or replayed.

## Results on dev (`score.py`)
**0.61** (videos 1/2/3: 0.48/0.64/0.68; mean error 35/27/23 px, still image 68/76/72). A run takes about 6 s,
under 30 s with `--render`. With the robot held still the rope moves at most 5 mm.

## What is wrong
* **Outcomes are fragile.** Several grasps are marginal; a tiny change can turn a catch into a miss. Expect test scores
  to scatter and probably fall below the dev figure: about 30 values were searched on only three videos.
* **Some fitted values are not physical** and hide modelling errors: finger pose shifted by up to 8 mm (more than the
  image calibration supports; without it dev falls to 0.38), fingers 1.6x as thick as modelled, finger friction 6,
  table friction 0.16, very high internal damping.
* After a successful grasp the hanging tail often swings or lands on the wrong side, so the rope is put down in a
  different shape. Video 1 suffers most.
* Contact uses spheres 5 mm apart, knots are only thicker spheres, the bead has no orientation of its own.
* The videos look synthetic: an arm built from boxes, no rope fibres or frayed ends, crude shadows.
