# Door simulator (AlphaBot 2 microwave): status and notes

**Honest result: on dev the simulator is no better than a static door.** `score.py` gives skill -0.011
(mean error 35.5 / 39.8 / 40.6 px vs 35.1 / 38.9 / 40.6 px if nothing moves). The door does not open in
the simulation for the fitted parameters, so it mostly predicts the closed door.

## What the simulator does
- The door is one rigid panel with a vertical hinge: hinge position (hx, hy, hz), closed-door direction phi,
  width W and height H, all in the scene frame. The scene frame is the robot frame plus a fitted offset
  (`offset` in params.json). The silhouette is the projected panel quad, with a pinhole camera (rvec, tvec, f).
- Dynamics (1 DOF, computed, not replayed): the latch releases when a hand comes within `brad` of a button point
  (`bx, by, bz`). Then a spring-damper (K, c, rest angle `thop`) opens the panel. Hands are penalty contacts: a force
  on the panel when a hand sphere (radius `rh`) penetrates it, giving a torque about the hinge. The latch closes at zero.
- Nothing is attached to the gripper and the recorded gripper signal is not used.
- `params.json` holds the fitted constants. `python sim.py IN OUT [--render]` writes `masks.npz`; `--render` also writes
  `camera.mp4` (first frame with the predicted door overlaid; the robot is not drawn) and `novel.mp4` (same silhouettes
  from a shifted camera on a grey background).

## What was fitted (dev only)
1. Static fit of the closed door in mask_door (differential evolution): camera and door geometry, IoU 0.945.
2. Per-frame door angle from truth masks (dev analysis only, not used at run time).
3. Hand offset (3 params): chosen so the hands touch the panel during closing (median 1.4 cm). This is a fit, not a measurement.
4. Dynamics (10 params) by DE on silhouette IoU through the full simulation: best IoU 0.59 / 0.54 / 0.54 vs 0.61 / 0.57 / 0.56 for a static door.

## What is wrong
- The door barely opens in the simulation: the fit preferred a heavily damped spring. Stiffer springs gave IoU 0.27-0.31.
  The opening and closing timing is therefore not reproduced.
- Calibration is weak. A PnP camera from six hand-annotated points (about 15 px error) gave a much worse silhouette (IoU 0.43),
  so the final geometry is from the static silhouette fit, with the hand offset fitted separately.
- Occlusion by the robot arms is not modelled; the truth masks show only the visible part.
- Hand contact is a point-sphere penalty, with no friction, no door mass distribution, and no latch detail.
- `camera.mp4` and `novel.mp4` are silhouette overlays, not renders of the robot.
