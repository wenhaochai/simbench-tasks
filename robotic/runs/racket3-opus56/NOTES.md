# Racket and ball: how the simulator works
`sim.py` finds the start state in `first.png`, runs **one** MuJoCo simulation from the first frame to the last, and draws masks and videos from its poses.
- **Start state** (`scene.py`): ball = centre of `mask_ball.png` projected on the table; racket = position and heading that best cover the blue ring and neck pixels. Both then rest on the table as free bodies.
- **Robot**: `robot.npz` moves the two wrists (extrinsic xyz Euler angles, spline between frames, true velocities so that friction sees the motion). The fingers are torque-limited springs that follow the recorded angles plus a *constant* extra closing angle (the squeeze). It is the same in every frame and every run; nothing looks at the opening, the time or the success of a grasp.
- **Objects**: racket = 40 capsules (ring), string plate, neck, oval handle; ball = sphere. They are free bodies: only gravity, contact and friction act on them. There is no weld, no equality constraint, no applied force and no correction. If the friction or the squeeze is too small, the racket or the ball falls.
- **Contacts**: soft contacts with an elliptic friction cone; finger pads have twisting and rolling friction (foam ball, soft pads).
- **Pictures** (`render.py`, `video.py`): own ray caster (numpy, no OpenGL). The mask is the ball minus everything in front of it. The background of `camera.mp4` is `first.png` with the racket, ball and hands removed and the plaid cloth filled in; `novel.mp4` uses the same cloth as texture, with simple shapes for the toys.

# What was fitted (on the three dev videos, offline, stored in `params.json`)
- Camera (focal length, pose), table height, ball radius, ring size: one joint least-squares fit to the ring, the ball and finger landmarks.
- Mount of each hand on its wrist, finger tip lengths and pad radii (XHand-like hand, dimensions partly from memory).
- Grasp: squeeze angles, finger stiffness and torque limit, palm tilt, friction coefficients, rolling friction; by random search (CMA-ES) on ball and racket error with slightly disturbed start states. One set of values for all videos.

# What is wrong with it
- The hand is made of capsules and one box; the real pads and palm are wider and softer. The racket therefore sits a little differently in the hand (typically 1-3 cm / 5-15 degrees), and this tilt decides to which side of the ring the ball rolls.
- The strings are a rigid plate: no bounce or sag. Masses and friction are plausible values, not measured.
- The release of the ball is sensitive: a small error in the pinch changes where it lands on the strings. If it lands on the rim it can fall off, which the real one did not.
- The toys on the table have no collision shapes. The arms in the videos are simple tubes, and there is no motion blur.
- The calibration mixes arm and camera errors; about 5-10 px remain on the hands.
