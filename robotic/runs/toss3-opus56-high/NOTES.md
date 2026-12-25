# Simulator of the SO-100 cube throw

**Run:** `python sim.py IN OUT [--render]`. One rigid-body run (MuJoCo, 1 ms steps) from the first to the last frame. About 2 s, with `--render` about 100 s of CPU time.

**How it works**
- `scene.py`: SO-100 kinematics (matches `hand` to < 1 um), the camera, and a small depth-buffer rasteriser.
- `start.py`: the red and the black cube are placed on the table (x, y, yaw) by matching their silhouettes in the first frame. This is the only use of the picture for physics. If no black cube is seen, there is none.
- `physics.py`: the two fingers are heavy bodies that carry the recorded joint motion (position and velocity, interpolated between frames). They are boxes with the stepped pads of the real jaws. The cubes are free bodies. Gravity, contact and friction are the only things that move them: nothing is attached, no path is corrected, and the gripper opening is used only as a joint angle. If the fingers miss or slip, the cube stays or drops; if they never open, it stays held.
- `masks.py`: silhouette of the simulated cube, hidden where the fingers or the black cube are in front.
- `render.py`, `shapes.py`: robot from ~50 coloured prisms, soft shadows, table reflection, motion blur. Background: `first.png` with robot and cubes filled in and hidden ring marks redrawn. `novel.mp4` shows the same run from the front right, above the table.

**What was fitted (on the three dev videos, one set of constants for all)**
- Camera pose, focal length, distortion, joint zero offsets and the lag robot -> video (48 ms): bundle adjustment of ~1200 point tracks on the arm and the corners of resting cubes. About 1 px residual.
- Finger outlines and depth, gripper angle scale: silhouettes at different openings and rolls. About 1 px.
- Scale of table and cubes against the arm (cube about 30 mm, black about 20 mm).
- Pad and table friction, bounce, stiffness, pad position, gripper timing: first from the held cube and the free flights, then a final fit of the mask error of whole videos, averaged over small random disturbances of start pose and timing.

**Results on the dev videos** (these were used for the fit, so expect less on new ones)
- Skill of `score.py`: 0.81 (mean error 9.1, 3.1 and 9.7 px; 40.4, 32.3 and 36.5 px if nothing moves).
- With small random changes of start pose (0.3 mm, 0.6 deg) and timing (2 ms, gripper 8 ms) the mean is 0.73, single videos mostly from 0.4 to 0.95. This is the fairer number; the constants were chosen by it, not by the single score. No video was held out.

**What is wrong with it**
- The result is very sensitive. After release the cube tumbles; a change of 0.3 mm or a few ms can change on which face and where it stops by centimetres. A single score is partly luck. The held phase is good to about a pixel, the resting place much less.
- The real moving finger opens a little earlier or later against the arm record from video to video (about 10 ms, judged from the pictures); only one mean value is modelled.
- Fingers are rigid with a soft contact layer and infinitely strong; the real ones bend. If closed fingers come down on a cube, it is shot away too hard.
- Contact constants are effective values; three throws do not pin them down one by one.
- Cube corners are sharp, the real ones are slightly rounded. The table is one flat plane with one friction value. There is no air drag.
- Upper arm, shoulder and base are simplified, as the recorded camera hardly sees them. Light is hand-tuned.
