# Simulator of the box-turning scene

**How it works.** `sim.py` does one forward run of a rigid-body simulation (MuJoCo, 2 ms steps) from the first frame to the last.
- *Robot:* the palm follows the flange pose computed from the recorded joints. The 16 finger joints are motors (stiffness, damping, force limit) that are told the recorded finger angles, clipped to the joint limits. The box can hold a finger back.
- *Box:* a free rigid body. Only gravity and contact/friction with the table and the hand act on it. Nothing attaches it, guides it or corrects it, and no result is used to choose or change a run. (The mocap/weld pair moves the palm, not the box.)
- *Start:* x, y and yaw of the box lying on the table are fitted to the outline in `mask_box.png` (about 0.5 px).
- *Masks and videos:* own ray caster (`render.py`, `video.py`). Background and box texture come from the run's own `first.png`; tape, grey panel and hidden box faces are redrawn.

**What was fitted, on the three dev videos.**
- By hand-marked points and outlines: camera, table height, box size, arm shape, and how the hand is mounted and its zero angles (fingertips fit to about 3 px).
- By random search (CMA-ES) on the silhouette error of complete unaided runs, each averaged over small random changes of start pose and timing: small corrections of the hand geometry, motor stiffness and force limit, friction, box mass, contact softness, time lag. All values are in `params.json`, the same for every video.
- An early trial with box tracks and a helper spring was dropped; no value here comes from it.

**What we found in the data.**
- The recorded flange positions are 0.12 m higher than the public arm model gives, so the base is raised by that amount.
- In two videos the first 8 joint rows are stale (identical, then a jump that the picture does not show). They are replaced by the first live row.
- The picture lags the log by about one frame.
- During the grasp the recorded finger angles go beyond the joint limits and into the box, so they are treated as commands and not as measured positions.

**Results on dev.** Official skill 0.72 (mean error 8.4, 7.9 and 3.2 px, against 26.9, 21.7 and 27.3 px if nothing moved). In all three the box is picked up, turned and dropped on the correct side. Other parameters reached 0.77 but failed more often when start, timing, hand geometry and friction were disturbed a little, so the sturdier set was kept.

**What is wrong with it.**
- All three dev videos were used for fitting, so expect a lower score on new ones. A hold-out test (search on two videos, score the third; the hand marks still came from all three) gave skills of about 0.4, 0.5 and 0.4. In one of these the grasp missed the lift.
- The landing after the release is chaotic: small differences in the last contact change how the box tumbles. Most of the remaining error is there.
- A weak first grasp in dev video 2 slips in reality but holds for about a second in the simulation.
- Box size and table height cannot be separated well from one fixed camera; the arm base standing on the table settles it, to perhaps 5 mm.
- The hand is made of boxes and capsules from the LEAP dimensions written from memory, without cables. The box is rigid: no flaps, no denting. The fitted fingertip friction is high and may stand in for their softness.
- In the novel view, whatever the first frame does not show is invented (plain table, wood, repeated curtain).
