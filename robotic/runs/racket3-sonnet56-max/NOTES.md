# Simulator of the racket-and-ball scene

## How it works
1. `perceive.py`: start state from the first frame. Ball position and radius from the ball mask (a sphere resting on the
   table); racket position and heading from its blue rim and screw holes.
2. `scene.py`: MuJoCo, 2 ms steps. Ball and racket (ring, string bed, throat, grip) are free bodies. Each hand is a base
   that follows the recorded wrist pose (`xyz` Euler angles) and carries a palm, four 2-joint fingers and a 3-joint
   thumb. Finger joints are force-limited position servos on the recorded angles, set a constant amount more closed.
   The hands act on ball and racket only through contact and friction. Nothing is attached, steered or corrected; the
   recorded finger values are used only as servo targets.
3. `view.py`: calibrated camera and a numpy ray caster. The mask is the ball as seen past the racket and hands.
4. `render.py` (`--render`): `camera.mp4` draws the simulated bodies over the first frame (moving objects removed, cloth
   painted in); `novel.mp4` shows the same run from the far side of the table, static toys as simple shapes.

## What was fitted (on the three dev videos; all in `params.json`)
- Camera pose, focal length, one distortion term: from the nine screw holes on the racket rim, tracked through the
  videos while the recorded wrist moved it (median reprojection error 3 px).
- Hand mounting on the wrist and finger/thumb geometry, separately per hand: a geometric fit (fingers touch ball and
  handle where they are seen, and clear the ball when open), then random search with the simulator in the loop (left:
  simulated against observed racket pose; right: simulated against observed ball pixels, with the start jittered).
- Servo stiffness, force limit and closing offset per hand; grip friction; softness of the string bed.
- Assumed, not measured: masses (ball 12 g, racket about 105 g) and the racket's cross-section.

## Result on the dev videos (`score.py`)
Skill 0.58: mean error 17.6, 30.8 and 13.4 px (a ball that never moves: 49.8, 48.0, 45.5). In all three the ball is
picked up, put on the strings and set down on the racket. About 3 s per video, about 20 s with `--render`.

## What is wrong with it
- The hands are capsules and boxes, not the real hand, and their shape is bent to fit: the right thumb's axes in
  particular are whatever made grasp and release work. Fitted and scored on the same three videos, so new videos will
  probably score clearly worse.
- The grasp is tuned to these motions. Shifting the ball's start by 5 mm either way still gave a pick-up and the ball on
  the racket in 12 of 12 runs (skill 0.51), but during fitting, small changes of hand geometry often left the ball
  pinned against the table or stuck in the hand. Success on a different motion is not assured.
- Where the ball rolls on the strings depends on racket tilt and on how it leaves the fingers; this is the worst part
  of video 2. The strings are a flat disc with soft contact; the real net gives way.
- The simulated racket is held a few cm off the real one. Contact forces are sometimes far too high (the wrist is
  kinematic and cannot yield). The hands do not collide with the table or each other.
- In the videos the arms are crude and the background behind moving objects is painted in, not observed.
