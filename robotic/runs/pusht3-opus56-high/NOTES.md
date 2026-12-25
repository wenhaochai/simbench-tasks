# Pushed-T simulator

`python sim.py IN OUT [--render]` takes about 2 s, or about 1.5 min with `--render`.

**How it works**
1. `scene.py` fits the block's start pose to the outline of `mask_T.png` with the calibrated camera. The physics uses nothing else from the images.
2. `physics.py` (own engine) makes one run from the first to the last frame in implicit 2 ms steps. The block is a rigid T sliding on the table plane. Only two things act on it:
   - *Table friction*: Coulomb friction at 34 support points, 6 of them feet in the corners of the T. The loads balance the weight about the centre of mass and shift with the overturning moment of the push.
   - *Stick contact*: the stick follows the recorded path (spline through the samples). The normal force is stiff, damped and can only push; Coulomb friction grows slightly with load.

   There is no attachment, no path correction and no choice between runs. If the stick misses, the block stays still.
3. Each pose is projected to a silhouette (`masks.npz`).
4. `render.py` and `robot.py` draw the finished run with a small ray caster. The UR5-like arm is posed by inverse kinematics and is only for the picture.

**What was fitted (on the three dev videos)**
- Camera, block size (0.159 x 0.159 m, bars 0.042 m wide, 0.033 m high) and stick radius (12 mm), from outlines of stick and block; residual about 0.2 px for the block.
- Physics values in `params.json`: table friction 2.1 m/s^2, stick friction about 0.15, 86 % of the weight on the corner feet (unevenly), centre of mass, inertia, contact stiffness and damping, push-height effect, and mm-size offsets of the stick path. They were fitted to 1.5 s and 4 s pieces started from the true pose, plus the full runs. The final values are the average of six fits.
- `frame_delay`: video frames are on average 4 ms older than the robot samples. A time shift per dev frame was estimated for fitting only.
- `background.png` is ONE still picture of the empty scene (no arm, no block) made from the dev videos, used as texture. No other image or motion from the videos is stored.

**Results on dev** (used for fitting, so optimistic): mean error 0.9 / 0.5 / 2.4 px, against 64.8 / 42.9 / 63.7 px if nothing moved; skill 0.98. Fitted on two videos and tested on the third, skill was only about 0.72 (measured in mm): video 2 stayed within 3 mm, video 1 was off by 10-98 mm depending on tiny changes of the start pose, and video 3 went wrong at one near-miss (115 mm).

**What is wrong with it**
- When the stick only just catches or misses a corner, 1-2 mm decides what follows, and the rest of the run can be far off. This is the main risk on new videos.
- The motion is planar: the block cannot tip or climb. Table friction is the same everywhere. The stick does not bend.
- Frame times jitter by about -30 to +15 ms against the robot clock, which cannot be predicted; it costs up to 1-2 px in fast motion.
- Corner feet are the simplest load pattern that explains the data; the underside was never seen.
- In the pictures the arm is made of simple shapes, shadows are approximate, and in `novel.mp4` the parts of the room the camera never saw are plain.
