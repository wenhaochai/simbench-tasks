# Racket-and-ball simulator

`python sim.py IN OUT [--render]`: about 4 s without `--render`, about 20 s with it.

## How it works
1. **Start state** from `first.png` and the ball mask only (`detect.py`): the ball is placed on the table so that its
   silhouette is centred on the mask; the racket's (x, y, yaw) is fitted to the blue pixels and then to its nine
   screw heads.
2. **One MuJoCo run** (`physics.py`, 2 ms step). The recording drives only the wrists and the targets of the
   torque-limited finger servos, so contact can stop a finger. Racket (capsules and a thin net disc) and ball are
   free bodies on a finite table. Nothing is attached, steered or corrected; no decision uses the gripper opening.
3. **Masks and videos** come from a numpy ray caster. `camera.mp4` is drawn over the first frame with robot, racket
   and ball painted out; `novel.mp4` rebuilds table, toys and robot.

## What was fitted, all on the three dev videos, then frozen in `params.py` / `physics.py`
- Camera: focal length and pose (about 1 px). Table height, plaid period, racket dimensions.
- Robot: the shape of both dexterous hands (link lengths, joint placement) from hand keypoints and contacts; a
  fixed rigid correction of each arm's recorded wrist pose (right: 18 degrees and 8 cm; left: 1.6 degrees and
  1.2 cm); arm kinematics (fit error 1.5 mm), used only for drawing.
- Contacts and servos: stiffness and torque limits, a constant servo preload (command beyond the measured finger
  angle), friction, contact softness (the foam ball gives), ball mass, rolling resistance of the net.
- Method: CMA-ES on simulation runs, including runs with wrists and start poses perturbed by up to 6 mm, first
  against racket poses measured from the videos, then against the ball masks.

## What is wrong with it
- The parameters were chosen on the same three videos that give the error below. Expect worse on new ones.
- **The grasp and above all the landing are sensitive.** A few millimetres change where the ball is let go and
  where it rolls. A new recording can miss the ball, drop it early or put it on the wrong part of the net; after
  such a miss the rest of that video is wrong.
- After the put-down the real ball rolls on across the net in some videos; ours often stays near where it landed.
- Finger contact is approximate (capsules, soft contacts, preload), and the net is a flat disc, not a sagging mesh.
  Ball mass, net rolling resistance and contact softness are effective numbers, not measurements.
- Recorded wrist poses differ by up to about 1.5 cm between videos for what looks like the same real pose; a fixed
  correction cannot remove that.
- Drawing: capsule hands and arms, simplified toys, approximate shadows, slightly flat painted-out cloth.

## Dev results
`score.py`: **0.63**; mean error 16.6, 16.4, 19.1 px (still ball: 49.8, 48.0, 45.5). All three runs pick the ball up
and end with it on the racket. With random noise added (standard deviation per axis: right wrist / left wrist / ball
start, one offset per run; 3 runs without noise, 24 to 30 with; error on every second frame):

| noise (mm) | picked up | ends on racket | error / still-ball error (lower is better) |
|---|---|---|---|
| none | all | all | 0.36 |
| 3 / 2 / 1.5 | all | all | 0.41 |
| 6 / 3 / 2 | all | 73 % | 0.56 |
| 10 / 5 / 3 | 83 % | 58 % | 0.70 |
