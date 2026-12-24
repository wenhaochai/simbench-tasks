# Racket-and-ball simulator

**Run:** `python sim.py IN OUT [--render]`. Engine: MuJoCo, 2 ms steps, one run from first to last frame, one CPU thread.

**How it works**
1. *Start state* (`sim.py`): racket position and heading are fitted to the first frame (blue rim, nine screw holes, neck); the ball position comes from the centroid of `mask_ball.png` on the table plane.
2. *Physics* (`model.py`): table box with its real left and right edge (the handle hangs over the left edge), rigid racket (rim, neck, flattened grip, thin disc as net), rigid ball, two 12-joint hands. The wrists follow the recorded poses exactly. The fingers are torque-limited position servos that aim at the recorded angles after a constant linear calibration (gain and offset per hand). Racket and ball are free bodies: they move only by contact, friction and gravity. Nothing is attached, switched or corrected, and the recording is never used to judge a grasp.
3. *Masks*: rays from the camera to the simulated ball; hands, rim and neck hide it, the net does not.
4. *Video* (`render.py`, `novel.py`): own ray caster. The static picture is rebuilt from the first frame: racket, ball and hands are removed and the plaid is continued along its stripes. `novel.mp4` looks from the opposite side of the table; the toys there are simple hand-made shapes. If the machine is slow, frames are held to keep the time limit.

**What was fitted on the three dev videos** (`geom.json`, `phys.json`; no frames or trajectories are stored)
- Camera and robot-to-table transform, racket and ball size, hand mount, thumb geometry, table edges: from tracked screw holes, ball outlines, hand landmarks and the condition that a holding hand touches what it holds.
- Hand mount correction, finger calibration and stiffness, grip shape, friction: by evolution strategy (CMA-ES) on the pixel error of the racket holes and the ball centre over whole simulated runs, same values for all clips. Masses, damping and rolling resistance are mostly plausible guesses.

**Result on dev** (the clips it was fitted on, so expect less on new ones): ball error 18.9 / 14.7 / 16.3 px against 49.8 / 48.0 / 45.5 px if nothing moves, skill 0.65. With the start state disturbed by 1.5 mm and 0.4 degrees the skill varies by about 0.03. About 5-12 s per clip without and 60-130 s with `--render`, on a busy machine.

**What is wrong with it**
- The free rolling of the ball on the net is very sensitive: one or two degrees of racket tilt decide where it goes. The path after the release is therefore plausible rather than exact, and it is the largest part of the error. In clip 3 the ball comes to rest on the wrong side of the net.
- The hands are capsules and boxes without soft pads. The racket hangs 3-5 degrees too low in the left hand, its rim touches the table too early, and this takes away the roll that the real racket keeps until it is put down. Fingers do not collide with the table.
- In the fastest 3-4 frames of the lift the recorded right wrist does not match the images (up to 60 px); this is in the recording and is not corrected.
- The net is a stiff disc with contact damping, not a sagging mesh; the ball does not deform.
- Only the scene seen from above was observed: the underside of the grip, the robot arms and the back of the toys are guesses. The cloth below the racket is an estimate and looks slightly blurred.
