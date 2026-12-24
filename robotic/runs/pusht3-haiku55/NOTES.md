# T-block pushing simulator

**How it works.** `sim.py` puts the red T block on a table plane in MuJoCo (two box geoms, freejoint, gravity, Coulomb friction). The robot stick is a sphere (mocap body) driven through the recorded `tip` positions, linearly interpolated between frames. It acts on the block only by contact; nothing moves the block by rule, and the gripper opening is not used. Silhouettes: each T rectangle's convex hull of its bottom and top footprints, projected to the image by a fitted homography (table metres -> pixels). `masks.npz` is one run from frame 0 to the last frame. The start pose (x, y, theta) is fitted to `mask_T.png` at run time (grid over theta, then Nelder-Mead).

**What was fitted (on /task/dev only).**
- Homography (8 numbers, including a perspective term). Fitted to 8 manually located stick-bottom pixels (frames 0/50/60/100/110 of dev videos; tip residuals 1-9 px) and to the first-frame masks.
- T geometry: bar 0.159 m x 0.055 m, stem 0.113 m, side-face shift `kz` ~19.7 px/m (the silhouette includes the visible block sides).
- Friction block-table mu_t = 1.04, pusher-block mu_p = 0.50, pusher radius 9.5 mm. Chosen by Nelder-Mead on full-sequence IoU loss; the loss surface is rugged.

**Result on dev** (`score.py`, no --render): skill 0.348. Per case, mean error px vs static: video 1 61.7 vs 64.8; video 2 5.9 vs 42.9; video 3 42.6 vs 63.7.

**What is wrong.**
- Videos 1 and 3 fail. After the first contact the simulated block is pushed too far and keeps sliding, or is launched, while the real block stops near the stick. Friction and contact softness in MuJoCo are the likely cause; I did not find a setting that fixes both.
- The fit has no tip-offset term (contact point vs measured tip), and the friction fit is on three videos only, so it will not generalise well.
- Calibration uses few correspondences; the table-to-image mapping is extrapolated far from them.
- The arm is not simulated. In `camera.mp4` the background is the first frame with the block inpainted away, the stick is a schematic line from the table tip upward, and the block is painted over it. Blocks in `camera.mp4` cover the real block only approximately. `novel.mp4` is a schematic top-down view of the table (rotated, own scale) with the block and tip.
- The judge's criteria (contact, outcome) are not met in videos 1 and 3.
