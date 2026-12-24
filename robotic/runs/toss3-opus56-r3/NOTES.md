# SO-100 cube throw simulator

**How it works.** `sim.py` runs one MuJoCo simulation from the first to the last frame (1 ms steps).
- *Robot* (`robot.py`, `physics.py`): the kinematic chain is recovered from `joints` -> `hand`. The five arm hinges follow the recorded joints. The jaw is a servo with limited torque: its target is the recorded opening minus a constant squeeze, so it stalls on whatever is between the fingers. The recorded opening is used only as this motor target.
- *Red cube* (3 cm) *and black cube* (2 cm): free rigid bodies. Only gravity, contact and friction act on them. Nothing is attached or corrected; the grasp holds by friction between two finger pads and slips if the motion is wrong.
- *Start state* (`perceive.py`): x, y and yaw of the red cube from `mask_cube.png`, of the black cube from its dark blob in `first.png`, by fitting the projected cube outline (about 0.3 px). No black blob, no black cube.
- *Masks*: red cube drawn with a z-buffer against robot and black cube (`render.py`), at each frame time.
- *Video*: empty room = first frame with robot and cubes filled in from their surroundings; robot drawn as flat-shaded prisms; motion blur from states 6 and 12 ms before the frame of the same run. `novel.mp4` puts the same run in a room made of table plane and wall plane.

**What was fitted, on the three dev videos.**
- Once, by hand-clicked points and cube outlines: camera (focal length, pose), small joint offsets, jaw pivot and angle scale, outlines of the arm parts. With cubes of 3 and 2 cm the table comes out at z = 0 and all resting cubes fit to about 0.4 px.
- `physics.json`: time lag between record and video (about 1 frame), jaw squeeze, torque and stiffness, finger pad position and width, friction, contact stiffness and damping. Found by CMA-ES on the silhouette error, averaged over small random changes of start pose, joints and lag, so that the fit does not rely on one lucky tumble. The same values are used for all videos.

**What is wrong with it.**
- The tumble after release is sensitive: millimetre changes at the start move the resting place by about 1-2 cm, and the final yaw is less certain than the place.
- Contact is soft and bouncy with low table friction; these are effective values, not measured ones. In dev 1 the real cube slides past the black one; ours clips the black cube and pushes it by about 5 cm, although the real one does not move it.
- Finger pads are two flat boxes; the serrated tips and bending of the fingers are missing. Masses are guesses.
- The base and upper arm are outside the recorded view, so in `novel.mp4` they are only plausible shapes. Shadows are soft blobs, and room parts that the camera never saw have a plain colour.
- Dev numbers are fitted, so expect lower scores on new videos: single runs score 0.92 on dev, small random changes of the start and joints give about 0.78 by our own approximate error.
