# Push-T simulator — notes

## How it works
1. **Camera** (`camera.py`): pinhole + one radial term, fixed for all runs. Fitted offline to the dev videos in two ways at once:
   (a) the stick end found in the frames (the lowest dark pixel on the table) against the recorded `tip`, which gives a homography with about 1 px error, lag 0; and
   (b) the boundary pixels of the true silhouettes (least squares on signed distance to the projected boxes, cameras and block poses solved jointly).
   The same fit gives the **block geometry**: bar 157×41 mm, stem 116×41 mm, height 31 mm. The silhouette of a pose is the union of the convex hulls of the two projected boxes, so the top and the visible sides are both included (boundary RMS 0.4 px).
2. **Start state** (`sim.py`): the pose (x, y, yaw) on the table is fitted to `mask_T.png`. A coarse search over yaw comes first, then Nelder–Mead on IoU, then least squares on the boundary distances.
3. **Physics** (`physics.py`, MuJoCo): a table plane, the T as a free rigid body (two boxes plus 48 small support spheres on its underside), and the stick as a vertical cylinder.
   The stick is a 1000 kg body on two horizontal slide joints. In every 2 ms sub-step its joint position and velocity are set from the recorded tip path (linear interpolation), so the contact solver sees the stick's true velocity. A mocap body has zero velocity, which gives the wrong friction.
   The block moves only through contact: stick↔block normal force and elliptic Coulomb friction, and table↔block Coulomb friction at the support points under gravity. There is no other force, attachment or path correction. The output is one run from the first frame to the last.
4. **Masks** come from the simulated pose in every frame, using the camera model.
5. **Render** (`render.py`, OpenCV painter's algorithm, no GPU):
   - `camera.mp4`: the first frame with the block and most of the robot removed (the table is refilled from a smooth colour model), the simulated block as a shaded prism, and a stylised UR-like arm (planar IK) holding the simulated stick.
   - `novel.mp4`: the same states seen from the front-left, with a synthetic table, grid and shadow.

## What was fitted (on the 3 dev videos)
- Camera, block size, and the robot→camera frame offset (−5.9, +1.5 mm). The offset came from contact consistency: the distance from the tip to the block surface while pushing.
- Physics: stick radius 11.7 mm, stick–block μ 0.38, table μ 0.21 (mean), mass 0.15 kg, centre of mass 2.7 mm along the T axis, and support friction weighted mildly towards the rim (w ∝ exp(1.15·ρ/ρmax)). The model is symmetric about the T axis.
  The parameters were chosen with an evolution strategy. The objective was the full-run pose error of the dev videos, averaged over random perturbations of the parameters and the start pose (so the fit prefers parameters that are robust and not lucky), plus a short-horizon (0.5 s, restarted from the true pose) prediction error.
- I checked the choices with leave-one-video-out tests:
  - fitting only short horizons generalised worst (held-out pose-error proxy about 0.56);
  - richer friction maps or asymmetric terms overfit (about 0.54–0.73);
  - this 6-parameter fit was best (0.81 / 0.92 / 0.58 on the three folds).
- Dev skill is 0.905 in-sample (0.88 ± 0.04 under parameter perturbation). Expect a clearly lower test score (about 0.6–0.8).

## What is wrong / limits
- Pushing is chaotic. A few mm or a few degrees of error at the moment of a corner contact can change the outcome, so test scores will vary a lot from video to video.
- The block is an ideal rigid prism with a fitted, body-fixed friction pattern. Real table friction is not uniform, and the stick may flex or tilt; these are not modelled. The robot→camera calibration is a constant offset (the real error is about ±3 mm across the workspace).
- Tip positions between frames are linearly interpolated (10 Hz record), so very fast impacts are smoothed.
- Rendering: the robot's upper arm cannot be removed cleanly from the first frame above the table, so a static ghost of it can remain behind the drawn arm. The drawn arm is stylised: it is not the real UR5 kinematics, only the stick position is real.
