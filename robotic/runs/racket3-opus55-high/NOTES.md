# MMK2 racket + ball simulator: notes

## How it works
`sim.py IN OUT [--render]` builds a MuJoCo scene from the first frame, replays the recorded hand motion and
reads the ball silhouettes off one simulated run. Only physics moves the ball and the racket.

* **Camera** (`calib.py`): pinhole, f = 920 px, principal point at the image centre, pose in the robot frame.
  Fitted offline on the dev videos from (a) the ball held in the right hand, (b) the racket's grip junction while
  the left hand holds it, (c) the ball radius as a depth cue and (d) vanishing points of the table cloth.
  Table height 1.023 m, ball radius 2.68 cm.
* **Start state** (`perceive.py`, fitted to the first frame only): ball = circle of `mask_ball.png`, back-projected
  onto the table. Racket = blue-colour segmentation; the inner hole contour is matched (chamfer) against the
  projected racket model to get (x, y, yaw) on the table.
* **Robot**: only the two hands are simulated. Each hand is a free body (gravity compensated) pulled by a stiff
  weld towards the recorded hand pose (interpolated between frames), so contacts can push back a little.
  Fingers are hinge chains driven by position servos with force limits. Their targets come only from the
  recorded finger values of the current moment. Right hand: palm, four 2-link fingers and a thumb set sideways
  around where the ball sits while it is carried. It collides with the ball and the table but not with the racket:
  our boxy hand is bulkier than the real one, which reaches over the rim without moving the racket. Left hand:
  palm, four 3-link fingers and two thumbs around the handle. The fingers hold the racket; the thumb pushes only
  weakly (in one dev video the real thumb opens half-way during the hold and the racket stays put). The arms are
  drawn from the recorded joints with a fitted kinematic model (`fkparams.py`) and have no collision.
* **Racket**: rim = 28 capsules on the measured ellipse, two throat arms, a flat box handle, 85 g. The string bed
  is a soft slab with high rolling friction that only the ball collides with (the real net gives way and the
  ball hardly rolls on it). The slab is invisible in the masks, like the real net.
* **Ball**: foam sphere, 25 g, soft contact, rolling and spinning friction.
* **Masks**: for every frame, rays through the pixels around the projected ball are cast (`mj_multiRay`)
  against the ball, hands and racket. A pixel is ball if the first thing its ray hits is the ball. No OpenGL is needed.
* **Robustness**: if a frame becomes numerically unstable, it is redone with 4x smaller time steps (and as a
  last resort from the last good state with velocities zeroed). This never triggers on the dev cases.
* **Videos** (`render.py`): MuJoCo offscreen rendering (EGL) from the calibrated camera and from a second fixed
  viewpoint, 10 fps H.264. Without a GL context, a simple OpenCV renderer draws the same geometry.
  Runtime is about 4 s without render and about 35 s with it.

## What was fitted (dev videos only)
Camera; the maps from recorded finger values to joint angles (open/closed ranges per hand); where the held
object sits in each hand; the left gripper's link lengths, closing angles, servo forces and orientation (random
local search against racket poses measured in the dev frames, not against the ball score); ball/bed contact
softness and rolling friction; racket mass. Choices were checked by average skill over 6 to 12 runs with the start
state perturbed by a few mm / 1 degree, because single runs are chaotic (±0.05).

## Known problems
* The real left hand pulls the handle about 7 cm towards its palm while it closes. Our gripper only encloses
  the handle where it finds it, so the held racket sits 3 to 8 cm off and is yawed 10 to 20 degrees. The ball then
  lands somewhat away from where it really does on the strings.
* When the racket is put down, the simulated thumb props the handle up while the hand rises. The racket is
  lifted a few cm and dropped, so the ball often bounces away at the very end. The real racket is laid down flat.
* The real ball is put down right at the bed's edge, so 1 to 2 cm errors change what happens next.
* The hand shapes are simple stand-ins (boxes and capsules), not the real hand.
* Dev skill (`score.py`): 0.49 for the nominal run, about 0.44 averaged over perturbed start states.
