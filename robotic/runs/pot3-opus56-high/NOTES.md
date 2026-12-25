# Pot / play-kitchen simulator

**How it works.** `sim.py` runs one MuJoCo simulation from the first to the last frame (1 ms steps).
- *Bodies.* The pot is a free rigid body: a thin, slightly conical 48-sided wall, a floor and two handles. The kitchen is fixed (counter, stove plate, sink with walls, tap). The gripper has two fingers with soft rubber pads and springy, wedge-shaped tips.
- *What drives it.* `robot.npz` sets the arm position and the target gap of the fingers, nothing else. The gripper motor has a limited closing force, so the pot wall stops the fingers. The pot moves only through contact, friction and gravity. Nothing is attached, no grasp is decided by a rule, and no path is corrected. A missed grasp simply leaves the pot behind.
- *Start.* The pot position is fitted to `mask_pot.png`. Its rotation comes from the silhouette and from where the handle shows in `first.png`.
- *Clock.* The robot log and the camera drift by a fraction of a frame. `sample_times` picks, from the robot log alone, the moment at which each image looks at the finished run. It changes neither the path nor the physics.
- *Images.* `masks.npz` is the pot of that run, drawn through the calibrated camera and hidden by gripper, counter and cabinet. The two videos come from a small software renderer using the same poses. The background is `first.png`; where robot or pot cover it, it is filled from `plate.png`, a still picture of the empty kitchen (median over dev frames). It contains no motion.

**What was fitted (3 dev videos).**
- Camera and robot-to-kitchen transform, from the screws visible on the gripper (0.18 px RMS).
- Pot, stove, counter and sink shape, from silhouettes and edges.
- Contact parameters, by CMA-ES on the pot pose in the videos: friction of pads, fingers, stove, counter and sink, pot mass, wall thickness, pad softness, finger springs, tip shape and gripper offsets of a few mm. Every candidate was also run from slightly shifted start poses, to prefer values that do not depend on luck.
- All values are in `params.json`; the same set is used for every case.

**What is wrong with it.**
- Result on the 3 dev videos, which are also the videos it was fitted to: mean error 1.1, 0.9 and 0.7 px, skill 0.981. Expect less on unseen videos.
- Dev 1: before the grasp a finger brushes the rim, and the real pot slides and spins about 65 degrees. The simulation gets the slide roughly right but not the spin. The pot is therefore about 3 px off until it is grasped, and its handles point the wrong way while it is carried.
- A finger landing on the rim is a near-chaotic event: 1-2 mm can decide between a grasp and a miss (dev 1 with random start errors of about 1 mm: 1 miss in 40 runs; with 2 mm: 3 in 40). An unseen video with such a contact may end differently from reality.
- The held pot is tilted 2-4 degrees more than in the videos, because the pads are flat boxes and do not wrap around the wall.
- Friction, mass and stiffness are only known as a combination that reproduces three videos, not as measured values.
- The arm above the wrist is a crude shape and is not simulated for contact. Reflections and the exact shadows are missing. In the novel view, surfaces the camera never saw have plain colours.
