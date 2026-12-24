# Foam-box simulator: notes

## How it works
- **Camera.** The table rectangle (0.8 x 0.6 m, assumed size) is matched to its four corners in the first frame by least squares over a pinhole camera (focal length scanned, principal point at the image centre). World frame: x right, y away from the camera, z up, table top at z = 0.
- **Foam start.** `fit_foam` fits a box (centre, yaw, half-sizes a, b and height h) to `mask_foam.png` by maximising IoU of the projected convex hull of the box with the mask. This takes about a second per video and runs on each input.
- **Physics.** MuJoCo, timestep 2 ms, Euler integration. The box is a free body with gravity, a floor plane, and contact friction. Each gripper is a kinematic (mocap) box: its position and orientation follow the recorded `hand` and `hand_rot` of the matching arm, interpolated between frames. Its x axis is the approach direction (`hand_rot[:,:,0]`). The grippers are the only contact with the box; the box is never attached to or moved by them directly. The recorded gripper opening is not used (it is zero in all dev videos).
- **Output.** At each frame the box's 8 corner points are taken from the simulated pose and projected; the convex hull gives the silhouette. `--render` writes `camera.mp4` (first frame as background, with the foam area inpainted, then the simulated box and grippers drawn on top) and `novel.mp4` (table and box from a viewpoint rotated about 55 degrees, same motion).

## What was fitted (on /task/dev only)
- Left and right arm base positions in the table frame, right-arm yaw (pi plus a small correction), foam friction, gripper friction, foam density, gripper half-length.
- Method: a visual start from gripper positions in frames 0 and 40, then random local search and Powell on the mean silhouette error over the three dev videos.
- Dev result (`score.py`, earlier run before the short final refinement): errors 13.4 / 12.2 / 12.4 px against 19.9 / 19.1 / 17.7 px for "nothing moves". Skill 0.33.

## What is wrong
- **The tipping is not reproduced.** The real foam is pushed over onto its narrow side around frames 60-90 and then stands. In the simulation the box slides a few centimetres and stays flat. This is the main source of error after frame 60; the silhouettes are right in the first ~60 frames (error 2-8 px).
- **Geometry is approximate.** The table size is assumed, the arm bases are fitted rather than measured, and the camera is a pinhole fitted to four corners. Gripper shapes are boxes, not the real fingers.
- **The foam is a box.** The real foam has a notch on top and its silhouette is non-convex; the convex hull of the box is used.
- **Renders.** The robot arms are not simulated; `camera.mp4` keeps the arms of the first frame in the background, so they stay in their start pose, and the grippers are drawn only as dots. `novel.mp4` is a plain table with the box. Neither is a faithful copy of the real view.
- **Overfitting risk.** The parameters are fitted to three videos of one scene. They are scene constants (base positions, friction); the box start is refitted per input, so a different start should still work, but the outcome after contact is unverified on new motions.

## Run time
About 4 s per video without `--render`, about 10 s with it (one CPU thread).
