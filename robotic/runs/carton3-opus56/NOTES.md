# Simulator of the box / LEAP hand / xArm7 scene

**Run:** `sim.py` (start state, physics, masks), `scene.py` (bodies), `render.py` (videos only), `params.json` (all fitted numbers).

**How it works**
1. *Start state.* x, y and yaw of the box resting on the table are fitted to `mask_box.png`. Nothing else is read from the images for the physics.
2. *Robot.* The palm follows `hand`/`hand_rot` through a stiff weld to a moving target. The 16 finger joints are position servos with a torque limit. Their targets are the recorded `fingers`, which behave as commands and not as measured angles: during a grasp they run to 3-4 rad, and the real fingers stop on the box. If the log begins with repeats of an old pose followed by a jump, the pose after the jump is used from the start (this changes the robot only).
3. *Physics.* MuJoCo, one forward run, 2 ms steps, elliptic friction cones. The box is a free rigid body moved only by gravity and by contact and friction with the table, palm, finger links and fingertips. There is no attachment, no grasp test, no choice between runs and no correction of the path.
4. *Masks.* Every state is seen through the calibrated camera with the robot as occluder.
5. *Pictures.* `camera.mp4`: simulated robot, box and shadows over the given first frame, from which robot and box were removed. `novel.mp4`: a 3D scene from the side; table, curtain and visible box faces take their colours from the first frame, unseen faces are plain cardboard.

**What was fitted on the three dev videos**
- Camera (f = 460 px, pose, time lag): from point tracks on the arm links and the public arm kinematics.
- Hand mount: from fingertip positions in frames without contact. LEAP link lengths and arm joint frames were written down from the public models; link shapes are simple boxes and capsules.
- Box size: from silhouettes at rest. The absolute scale depends on the table height, which was fitted with the physics.
- Mass, centre of mass, inertia, friction, contact softness, servo gain, torque limit, damping, lags, and small changes of mount and tip size: evolution strategy on the silhouette error of the three dev videos together, with random noise on the start pose.

**What is wrong with it**
- The throw at the end is the weak part. Before release the silhouette is mostly within about 10 px; after release small errors in finger timing become large errors in landing place and in the face the box lands on.
- About 30 numbers were fitted on only three videos, so some compensate for missing effects and are not real measurements (for example the lags, centre of mass and tip sizes). Dev scores are therefore better than what to expect on new videos.
- The box is rigid. The real cardboard dents under the thumb and its flaps give way; only a soft contact stands in for this.
- Finger links do not collide with each other, cables are missing, and the arm is made of simple solids.
- The table is one endless plane: a box that leaves the real table would not fall down.

**Dev result:** skill 0.678 (mean error 6.1 / 8.3 / 9.4 px on videos 1 / 2 / 3). With small random shifts of the start pose the average is about 0.69, and single runs vary by about 0.1 to 0.15. These are the videos used for fitting; no video was held out.
