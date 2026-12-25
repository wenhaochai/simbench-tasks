# Racket and ball simulator

**How it works.** `sim.py` finds the start state in the first frame (ball from its mask; racket x, y, yaw from its nine screw holes, rim and arms), runs MuJoCo once in 2 ms steps, and writes what that run shows.
- *Robot* (`model.py`): the recorded arm joints drive the two hand bases through a fitted forward kinematics. The 12 finger joints of each hand are force-limited motors that follow the recorded angles and stop at what they touch. The recording is a 0.53 s moving average of the motion; this is undone by regularised least squares.
- *Objects*: racket and ball are free rigid bodies, moved only by gravity and by contact with friction. Nothing is attached, guided or corrected, and nothing decides whether a grasp holds. If the left fingers stay open, the racket is nudged but not picked up.
- *Masks* (`masks.py`): rays through the ball's pixels, tested against all other bodies, net included.
- *`--render`* (`render.py`, `look.py`, `plate.py`): the same run from the recorded camera and from the far side of the table. The cloth behind moving things is continued from the first input frame. Without OpenGL a ray caster draws simpler pictures.

**Measured from the three example videos** (`calib.json`, `model.py`): camera, arm kinematics, hand mounting and joint positions, table height, racket shape, net height, length of the averaging window.

**Fitted to them** (`params.json`, about 50 numbers): friction, softness, damping and rolling resistance of the contacts, motor stiffness and force limits, small finger-angle offsets, skin thickness, masses, hand offsets of a few mm, time shift, smoothing. An evolution strategy compared racket pose and ball silhouette, running every trial with randomly disturbed inputs.

**Result.** Skill 0.79 on the three examples it was fitted to (7.7, 14.2, 8.7 px); 0.76 with small disturbances of the inputs, 0.68 with twice those. Refitted on two videos and scored on the third, it was 0.55 to 0.62, and that is flattering, because those fits started from values that had seen all three. Expect about 0.5 to 0.6 on new videos.

**What is wrong with it.**
- The left thumb bends about 0.9 rad further than recorded (a fitted offset). With the recorded angle the simulated grip was less reliable. The real thumb seems not to touch the handle.
- A few degrees of racket roll in the left hand decide where the ball rolls, and the simulated roll is off by some degrees. The ball often does the right thing (runs along the rim, stays on the net) but early, late or some cm away. The last second is the least accurate.
- The racket is set down up to one frame late.
- The net is a rigid disc, the hands are capsules and boxes, the cloth is a hard flat table. The hands do not collide with the table or with each other.
- Motion faster than about 0.2 s is lost in the averaged recording.
- In the pictures, arms and toys are simple shapes, the toys cannot be moved, and the room in the new view is invented.
