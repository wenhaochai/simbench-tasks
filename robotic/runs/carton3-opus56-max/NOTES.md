# Notes

**How it works.** `sim.py` finds the start pose of the box (x, y, yaw, which side is up) by matching its outline to `mask_box.png`. Then it runs one MuJoCo simulation (`simcore.py`, 4 ms steps) from the first to the last frame. The box is a free rigid body: it feels only gravity, and contact and friction with the table and the hand. The hand (public LEAP right-hand kinematics, simple shapes) is carried along the recorded path of the flange. Its 16 joints are servos with limited torque, driven to the recorded finger angles, so the grip force comes out of the simulation and a grasp can slip or fail. A box at rest with the hand out of reach is not stepped, because nothing acts on it. `masks.npz` is the projected box minus what the hand hides (`camera.py`). `--render` draws the same run with a small numpy ray caster (`rt.py`, `render.py`, `robotgeom.py`). Background and box texture come from `first.png` at run time. On a slow machine it drops anti-aliasing, then repeats pictures, to end in time.

**What was fitted on the three dev videos.**
- Camera, table height and box size, from box corners, table edges and flange.
- Mounting pose of the hand, small finger angle offsets and tip length, from fingertip positions in the images.
- Friction, twist resistance of the soft tips, servo gain, damping and torque limits, contact stiffness, box mass, centre of mass and inertia, and small changes of the hand geometry. A random search (CMA-ES) compared the simulated with the tracked real box in all three videos, with small random changes of the start pose. The final values are averages over 14 generations.
- Delays: the video is 0.09 s behind the log, and the fingers follow their commands another 0.09 s late.
- Two dev logs start with a repeated old arm pose and then jump. These rows are replaced by the first live one, and the thumb starts stretched out as in the video. This changes only the robot, long before it touches the box.

**Result on the dev videos** (`score.py`; the same videos were used for fitting): 7.7 / 3.1 / 5.4 px against 26.9 / 21.7 / 27.3 px if nothing moves, skill 0.796. Throws are chaotic: with 1 mm and 0.7 degrees of change in the start pose, video 1 gives 0.67 on average and 0.48 at worst.

**What is wrong with it.**
- The finger angles in the log are commands, some far past the joint stops. Under load the real fingers are somewhere else, and the servos copy this only roughly.
- While carried, the box is on average 2 cm and 10-15 degrees off. The throw depends on this: the box lands about 10, 3 and 6 cm from the real place in videos 1, 2 and 3, and in videos 1 and 3 on another side.
- The fitted twist resistance (14 mm) is more than a real fingertip would give. It probably stands for finger parts that the model lacks.
- The box is rigid. Real cardboard bends, and its contents may shift.
- Only three videos were used, so other motions will be less accurate.
- The render has plain colours on the robot, no cables, and simple shadows. What the robot and box hide in the first frame is filled in.
