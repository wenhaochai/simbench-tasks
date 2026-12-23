# Foam-box tipping simulator

**Run:** `python sim.py IN OUT [--render]`. Files: `sim.py` (start fit, physics, masks), `geom.py` (kinematics, shapes, camera), `raster.py` (CPU z-buffer), `video.py` (videos), `params.json` (all fitted numbers).

**How it works**
- *Physics:* MuJoCo, 2 ms steps. The box is one free rigid body made of boxes (base slab with two slots, raised centre, end walls, lip). It moves only by gravity and contact/friction with the table and the robot.
- *Robot:* gripper (fingers, carriage pads, wrist motor, camera), forearm and upper arm as box geoms. Their poses are set from `robot.npz` only (linear interpolation, with velocities so friction acts); they are very heavy, so the box cannot push them off the recording. The gripper opening is not used (it is zero in all dev runs; `grip_gap` is a constant finger half-gap).
- *Start state:* x, y, yaw of the flat box are fitted to `mask_foam.png`, excluding pixels hidden by the robot.
- *Masks:* the box is projected with the calibrated camera; pixels hidden behind the robot are removed. One run, no correction.
- *Videos:* background is `first.png` with robot and box painted out; robot, box and soft shadows are drawn from the simulation.

**Fitted (on the 3 dev runs)**
- Arm kinematics from the recorded joint/hand pairs (exact).
- Camera (f = 450 px), pose of the right arm base: hand-picked fingertip, pad, LED and elbow pixels plus the table-frame rails.
- Box size and table height: first and last masks.
- Mass, friction, contact softness, centre of mass, small shape and hand-position offsets (within a few cm): random search (CEM) on the score in `score.py`, with small random changes of the start pose.

**What is wrong**
- Tipping is very sensitive to contact details. A few mm in the start pose can change whether the box stands up, falls back or slides off, so test runs may score much lower than dev runs. The fit used all three dev videos, so the dev score is optimistic.
- The sim box drifts when the real one stays put, and the final pose is often off (dev 3: it ends leaning on the right arm; the real box stands free).
- Dev score 0.57 (mean error 5.9 / 7.4 / 11.1 px), about 5 s per run, 16 s with `--render`.
- Foam is rigid here: no compression, no dents for the fingers to hook into.
- The robot is drawn as plain blocks without cables; its outline, and so the occlusion in the masks, is approximate. Painted-out areas of the background look smeared.
- The start fit assumes the box lies flat, relief up, with yaw within ±90° of the dev runs.
