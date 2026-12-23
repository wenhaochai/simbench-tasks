# Simulator of the racket-and-ball scene

## How it works
- `scene.py`: fixed pinhole camera, table height, ball radius, hand and racket geometry. The initial racket pose (x, y, yaw)
  is fitted to the blue pixels of `first.png`; the ball start is its mask centre put on the table.
- `physics.py`: MuJoCo, 2 ms steps. Each hand is 10 finger capsules and a palm box whose poses follow `robot.npz`
  (recorded wrist pose, `hand_rot` = extrinsic xyz; recorded finger angles), interpolated in time, with their velocities set
  so that friction acts correctly. Ball and racket (rim of 32 boxes, net disc, neck, flat-sided grip) are free bodies.
  Nothing acts on them except gravity and contact. No attachment, no rules, one run.
- `sim.py`: the ball mask is ray-cast: a pixel is ball if the first geom on its ray (net excluded) is the ball.
- `render.py`: `camera.mp4` draws robot, racket and ball over the cloth recovered from the first frame (racket, ball and
  hands removed by fitting the plaid). `novel.mp4` is a 3D view; arms come from a kinematic chain fitted to `joints`
  (1-2 mm), torso/head and toys are rough stand-ins. A software painter is used if OpenGL is missing.

## What was fitted (all on the three dev videos)
- Camera (pose, focal length): grid lines of the cloth plus the ball while held, with the wrist pose.
- Finger geometry: a few fingertip and knuckle pixels clicked in the videos. Thumb: linear in its two main angles.
- About 30 numbers by random search on the ball track and racket pose: contact friction and softness, masses,
  rolling friction, small offsets and tilt of the hand geometry, grip cross-section. Several are corrections of my
  geometry errors rather than physical measurements.

## What is wrong
- **Fitted on the three dev videos, so expect a lower score on new ones.** Dev skill is 0.574 (mean ball error 25, 18,
  19 px; 50, 48, 46 if nothing moved). With 3 mm / 0.6 degree jitter of the start state it was 0.48-0.52.
  Small parameter changes can make a grasp or placement fail.
- The outcome is mostly **not** reproduced. The ball pick-up works; then, by video: 1, the ball reaches the racket but the
  racket is flipped instead of put down; 2, the racket is dragged out of position in the left
  hand and the ball ends on the table; 3, the racket slips from the left hand and the ball is left on the table.
- The hand model is a guess at shape (capsules), the ball is rigid, the net is a flat rigid disc.
- Rendering is schematic: hands, racket, lighting, shadows and toys differ from the video.
