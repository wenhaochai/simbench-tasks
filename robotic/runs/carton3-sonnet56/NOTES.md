# Box-flip simulator

## How it works
- `sim.py` fits the start pose (x, y, yaw) of the box, resting on the table, to `mask_box.png`, runs ONE MuJoCo simulation from the first to the last frame and projects the simulated box through the calibrated camera. Robot occlusion is found by ray casting.
- Robot: the palm is a kinematic body moved along the recorded flange pose. The 16 finger joints are force-limited position servos whose targets are the recorded finger values (clipped to joint limits), so fingers give way on contact and squeeze with limited torque. Finger links are capsules.
- Box: rigid free body. It moves only through MuJoCo contact, friction and gravity. Nothing attaches it to the hand, and no rule uses the gripper opening.
- Rendering (`render.py`): own painter's-algorithm renderer. `camera.mp4` draws robot and box over the first frame with both painted out; `novel.mp4` draws the table, tape, robot and box from another viewpoint.

## What was fitted (on dev/1-3)
- Camera pose and focal length, box size, flange-to-hand transform, joint order and offsets of the hand (hand-clicked fingertips and box corners; about 3 px median). The arm kinematics are the public xArm7 ones on a 12 cm pedestal; the LEAP kinematics were written from memory of its URDF.
- About 33 physical and geometric parameters (friction, mass, servo gains and torque, contact softness, small hand and finger offsets, delay of about 0.1 s) by CMA-ES on the score, plus a weak term on box positions that were recovered from a few dev masks during the lift. That term is used only for fitting, never at run time.

## Result on dev (full run of `score.py`)
Skill **0.30**. Mean error in px (nothing moving in brackets): video 1 26.8 (26.9), video 2 14.0 (21.7), video 3 12.4 (27.3). Video 1 is therefore no better than a still box. Early pushes are close; in video 3 the box is also lifted and put down to the right of the tape, in videos 1 and 2 the lift mostly or wholly fails. Run time: about 15 s without `--render`, 35-60 s with it.

## What is wrong with it
- The grasp is marginal: small changes in parameters, start pose or robot motion decide whether the box is lifted, and it often slips out or is not picked up at all. The turn and the final resting place are the weakest part.
- Several fitted values are effective rather than physical (hand shifted by 2-3 cm from its calibrated place, box 3.5 % narrower than measured, stiff finger servos, very high torsional friction).
- Fitted to only three videos, so expect worse on new ones than on dev.
- One contact point per capsule makes pinches less stable than the real soft fingertips. The box does not deform.
- The arm is only drawn, and does not collide, except for the last wrist segment.
