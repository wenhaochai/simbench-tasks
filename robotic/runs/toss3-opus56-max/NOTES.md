# Red-cube throw simulator

**How it works.** `sim.py` reads the first frame, the cube mask and the robot motion and does one forward run.
1. *Start* (`scene.py`): a 30 mm cube on the table is fitted (x, y, yaw) to `mask_cube.png`; the black cube (20 mm) to the dark blob on the table in `first.png`, if there is one.
2. *Physics* (`physics.py`): MuJoCo, 0.5 ms steps, rigid cubes, gravity, Coulomb friction. The arm joints follow `robot.npz`. The moving jaw is a hinge pulled by a spring-damper motor to the recorded angle minus a constant 1.4 deg, so the grip force comes out of the contact. The cube is a free body moved by gravity, contact and friction only: no weld, no switch, no path correction.
3. *Uneven sampling*: the robot was read a few ms early or late, seen as one long and one short step of all joints. `sample_times` finds these shifts (at most 12 ms) from the smoothness of the joints. Without it the hand seems to brake suddenly and hits the cube it has just released.
4. *Masks* (`masks.py`): the cube seen by the calibrated camera, depth-tested against arm and black cube.
5. *Videos* (`render.py`, `shapes.py`): the same run drawn by MuJoCo, or in software without OpenGL. `camera.mp4` lies over the first frame with arm and cubes painted out; covered table marks are redrawn.

**What was fitted, on the three dev videos.**
- Camera, table plane, joint offsets (up to 8 deg), video lag (27 ms). Check: the black cube, not used here, comes out at exactly 20 mm.
- Grasp and release: jaw friction (0.35), grip stiffness, finger faces to about 1 mm. Masks agree to 0.3-3 px until the first impact. Each video had its own lag here, because the camera skips or repeats frames.
- Table friction (0.155) and rebound, on many slightly disturbed copies of each throw (joints 0.2 deg, jaw timing 7 ms, friction 10 %), to suit throws in general and not one lucky tumble.

**What is wrong with it.**
- *The tumble is right only on average.* The disturbances above scatter the resting place by 20-40 px. In dev video 3 the real cube ends 3 cm further; in video 1 it passes behind the black cube, which the simulated one pushes aside.
- *The dev score (0.85) flatters it:* same videos as in the fit, and a lucky run. Disturbed copies give 0.70 on average (mostly 0.61-0.80). With grasp and release fitted on two videos only, disturbed throws of the third give about 0.65; expect that on new videos.
- *One lag for all videos:* in the swing the masks can be a frame off (up to 20 px).
- One camera sees depth poorly: the cube in the hand may be off by 15 mm in depth and 5 deg in tilt.
- Sharp-edged rigid cubes, friction independent of speed, assumed masses; the jaw motor is fitted, not measured.
- The arm feels neither cube nor table; a finger may sink into the table.
- Another dark object on the table would be taken for the black cube.
- The drawn arm is made of traced flat outlines; base and upper arm are guesses. The novel view shows plain colour where the camera did not see the table.
