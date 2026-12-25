# Red-cube throw simulator: notes

## How it works
- `sim.py` is a MuJoCo 4.2 simulation. Each output frame is the silhouette of the cube: its 8 corners projected through a fixed pinhole camera, convex hull filled.
- **Camera:** pinhole camera (f, cx, cy, rotation vector, translation). It was fitted to the table's dot lattice (median reprojection residual ~1.5 px) and to the start cube position.
- **Robot:** the recorded hand point drives a mocap target. A dynamic "hand" body (free joint) is welded to the target. Two slide-joint jaws along the world y axis are driven by position actuators toward a gap computed from the recorded `gripper` value. The gripper value only sets the jaw positions. It is not used to decide whether a grasp succeeds, and it does not choose between runs.
- **Cube:** a free box with mass 0.03 kg, half side a. It moves only through contact, friction and gravity. Table and jaw friction are set per contact pair, since MuJoCo otherwise combines friction by maximum.
- **Start state:** the centroid of `mask_cube.png` is back-projected onto the plane z = a. Yaw = 0.
- **Render (`--render`):** `camera.mp4` is the first frame with the start cube and the saturated red/blue robot pixels inpainted out. It shows the predicted cube as a box and two jaw boxes at the recorded hand point and gap. `novel.mp4` is the same motion from a look-at camera on the other side of the table (azimuth -60°, elevation 32°), over a plain table-coloured background. Neither video shows the arm, the base or shading. The masks are identical with and without `--render`.

## What was fitted
1. **Camera and start cube size (16 parameters):** a random local search on the dev videos. The cost used carry and rest centroid error, a log-area penalty and lattice residual.
2. **Launch and contact physics (13 parameters):** a local search on the official silhouette error over the three dev videos, with the camera fixed. Result: mu_t 0.33, mu_c 0.90, solref_t 0.001 (at its bound), weld 0.0008 (at its bound), jaw pad height zc 0.020, jaw half-thickness th 0.022, gripper hold value 16.5, a 0.0184, joint damping 0.24, jaw force limit 31, hand mass 0.09.
- Other constants were not fitted: pad length 0.012 m and gripper closed value 0.7.

## Results (dev, in-sample)
- Official score: mean silhouette error 34.0 / 28.8 / 30.5 px on dev 1/2/3, against 40.4 / 32.3 / 36.5 px for a static cube. Skill **0.14**.
- The start frame and the grasp/carry are reproduced. The cube follows the hand through the carry.
- Runtime: about 2 s per video without `--render`, a few seconds more with it.

## What is wrong
- **The throw is wrong.** After release the simulated cube stops 0.1–0.2 m short of the real rest position, mainly in y. The cube leaves the hand at about 0.4–0.5 m/s, faster than the recorded hand speed (0.17–0.31 m/s at release), and the x direction of its flight is off in dev 1. Hand tracking is not the cause: the simulated hand is within 1 mm of its target.
- Lowering table friction helps dev 1 and hurts dev 2 and 3, so friction alone does not explain the landing. The real landing position also depends on the camera's depth scale, which is uncertain: the flight-phase back-projection is not consistent with the table rest positions.
- **The black cube is not modelled.** A static obstacle from the first frame made no measurable difference.
- **Scores are in-sample.** The camera and physics were both fitted on the three dev videos, so expect a worse score on the unseen test videos.
- Renders are approximate. There is no arm, no base and no shading, and the jaws are plain boxes.
