# Dried-pea scoop simulator

`python sim.py IN OUT [--render]`. Own particle (DEM) engine and renderer in C++
(`dem.cpp`, `raster.cpp`, shipped compiled; rebuilt with g++ if they do not load).

## How it works
- **Arm**: product-of-exponentials chain fitted to (joints, hand) in the dev files (exact).
  Only the scoop, a rigid four-faced pyramid shell, can touch peas. It moves as
  `robot.npz` says; nothing else drives the peas.
- **Peas**: ~2,400 spheres of 5.6 mm radius (real split peas are smaller): spring-dashpot
  contacts, Coulomb friction with tangential memory, rolling resistance, gravity. Box,
  tray and table are fixed polygons. Resting peas are put to sleep and woken by moving
  neighbours, by the scoop, or (checked once a frame) when nothing is left under them.
  4.3 and 5.0 mm scored the same on dev and ran longer.
- **Start**: the box is filled with a lattice up to a tilted plane and left to settle
  before the arm moves. Tray peas are added only if `mask_peas.png` shows some there.
- **Masks**: z-buffer of peas, box, tray, scoop and a simplified arm from the fitted
  camera. **Videos**: the same scene, textured from `first.png`, with a shadow map;
  each particle is drawn as a few grains of real size (looks only). In the novel view
  the table hidden under objects is painted in from around them, and the tray and faces
  the camera did not see are flat-coloured.
- **Time**: about 45 CPU-seconds without rendering. If a run falls behind the clock the
  step grows by up to 50 %, so results on a very busy machine differ slightly.

## What was fitted (from the dev videos)
Camera (pinhole) and scoop corners from hand-marked keypoints; lamp and table height
from scoop shadows; box and tray from their rims; the start bed (height, tilt) from
the scale after each first scoop; friction from pouring; the drawn scoop is 6 %
larger than the colliding one (wall thickness).

## What is wrong
- The start bed is one fixed surface. It is not read from the test image, so hollows
  left by earlier scooping are missing, and it sits higher than the level measured at
  the far wall (the near side is hidden and was tuned to the scale).
- Peas are spheres, much larger than the real split peas, so thin edges and stray peas
  are poor, the flow is lumpier than real, and piles cover too little (tray masks
  10-20 % small).
- Partial (dosing) pours are the weakest point: how much leaves the scoop depends on
  friction, and the second pour often puts too little in the tray (grams off).
- Only the scoop collides: a motion that dipped the gripper or wrist into the peas would
  pass through them.
- The arm is drawn as boxes and cylinders, and the pea colour is sampled, not modelled.
- Parameters were tuned on the three dev videos, so the dev result is optimistic:
  `score.py` skill about 0.98 (changes by 0.003 with the random seed), mass in the tray
  off by 13-46 g on average (worst where a second pour comes out short).
