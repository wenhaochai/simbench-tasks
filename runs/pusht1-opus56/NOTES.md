# Push-T simulator

**Run:** `python sim.py IN OUT [--render]`. Own code (numpy/opencv), no physics engine or GPU. About 1 s without, about 30 s with `--render`.

**How it works**
1. `geom.py`: the block's start pose (x, y, angle) is fitted to `mask_T.png` through a calibrated pinhole camera.
2. `push.py`: planar rigid-body dynamics, 5 ms steps. A round stick follows the measured `tip` path. Non-penetration and Coulomb friction act at the stick contacts (up to several, e.g. in the inner corner); table friction is an ellipsoidal limit surface (force and torque coupled). Only the stick moves the block.
3. The silhouette is the projection of the 3D T prism at the simulated pose.
4. `render.py`: CPU ray caster. The UR5-like arm comes from inverse kinematics of the tip (base at the world origin, tool straight down). `camera.mp4` uses the fitted camera, `novel.mp4` one at the table's left corner.

**Fitted on the dev video** (`params.json`)
- Camera, block size (160 x 159 x 32 mm, bars 42 mm) and per-frame block poses, jointly from the silhouettes, the stick's end in the image, and the condition that stick and block touch during pushes. Contour error: 0.2 px median.
- Stick friction 0.23, stick radius 11.4 mm, table deceleration 0.70 m/s2 with slight growth with speed, torsion factor 1.49, small pressure-centre and tip offsets, 28 ms stick lead. Fitted on many short and long windows of the video, not only on the whole rollout.
- By eye: arm proportions, colours, shadows.
- `plate.png` is one still picture of the empty scene, a temporal average of the dev video with robot and block removed (the wall behind the shoulder is filled in). It is only the backdrop/table texture. It is gain-matched to `first.png`, which overrides it where they differ away from the robot. No motion or video frames are stored.

**Result on dev:** skill 0.961, mean error 2.5 px (64.8 if nothing moved). This is the fitting video, so expect less on the test. Parameters fitted on the first half only gave 3.7 px on long windows that reach into the second half (4.0 for the final fit, which weights them differently); the slow second half alone does not determine them.

**What is wrong with it**
- Pushing is sensitive: a few mm at a corner or a grazing contact can change the later path, and errors add up.
- Table friction (0.07 g) is implausibly low and torsion high: they are effective values that probably absorb timing jitter and the unknown pressure distribution. Friction is the same everywhere on the table.
- The stick is rigid, exactly vertical and always at table height; a lifted stick would still push.
- One 10 Hz path is interpolated linearly. The block cannot tip.
- The arm is made of cylinders; cable, bracket, elbow and shadows are approximate. In the novel view the room, table legs and unseen table parts are invented.
