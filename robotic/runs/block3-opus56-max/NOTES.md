# Block grasp simulator: notes

**How it works.** `sim.py` runs start state → physics → masks → videos. It is one run; nothing is averaged or corrected.
- `startpose.py`: x, y and yaw of the block on the table, from the first frame (fit of a drawn hexagonal prism with its reflection).
- `clock.py`: the robot rows come from a log of about 7 Hz and are up to 0.1 s off the 5 Hz images. The smoothness of the arm motion shows when each row was logged. Only the robot's time stamps change, never a position.
- `physics.py`: MuJoCo, 1 ms steps. The recording drives position, orientation and opening of the gripper. The fingers sit on stiff springs with a force limit. The block is a free rigid body; only gravity, contact and friction act on it. The recorded opening is just the motor target; nothing uses it to judge the grasp.
- `render.py`, `robot.py`, `raster.py`: own renderer. The background is the given first frame with robot, block, shadows and reflections removed.

**The masks imitate the recorded segmentation (`masks.py`).** The recorded masks are a red threshold: they include red reflection under the standing block and miss orange and dark parts of its top. `masks.npz` copies this. So 24-32 % of its pixels are reflection or blur, not block, while the block stands (10 % when it is lifted). The reflection is taken from the given first mask and moves with the simulated block. This scores 0.99 on the dev videos; the plain silhouette (`--raw`) scores 0.95. The simulated motion is the same in both.

**What I fitted (on the three dev videos)**
- Camera (from the pins on the gripper, 0.3 px), block size 37.8 x 40.1 mm, finger geometry, log rate and delay, lamp direction, colours, five numbers of the mask model, a 1.5 mm shift of the start position.
- From the push in video 1 alone: friction with the table (0.13) and with the finger edges (about 1), resistance to turning.
- Friction of the gripping faces: 0.22. The videos only say "below 0.3", because the block turns flat between the fingers.
- Assumed, not measured: mass 45 g, force limits 40 N (grip) and 30 N (pressing down), contact stiffness.

**What is wrong with it**
- All three dev videos are successful grasps. I had no failed one to compare with, so misses and slips are untested against reality.
- Pushing rests on one example. If a pushed block turns differently, the grasp after it can go wrong: with the robot of video 1 shifted by 6 mm, the simulated block is lost.
- The fit needs a gripping edge (friction 1.1) on a finger plate whose flat face is slippery (0.22). That may hide a wrong finger shape.
- The start is good to about 0.5 mm and 2°, the clock to a fraction of a log step. Single frames in fast motion are up to 1.2 px off.
- What happens when a finger comes down on the rim of the block (slide, drag or tip) is a guess.
- The block has sharp edges and does not deform; the fingers do not bend or twist.
- The elbow is not recorded: the arm above the wrist is drawn from inverse kinematics. In `novel.mp4`, table and curtain outside the recorded picture are made up. Tape hidden by gripper or block at the start is redrawn from a stored outline.
