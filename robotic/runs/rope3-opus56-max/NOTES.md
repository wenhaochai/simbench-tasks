# Rope scene simulator

`python sim.py IN OUT [--render]`. One CPU thread, no stored video, no per-video settings.

## How it works
1. **Scene** (`scene.py`, `calib.json`): camera, counter plane, arm pose, joint offsets, time lag; public SO-100 geometry.
2. **Start state** (`startfit.py`): a rope model lying on the counter is fitted to `first.png` + `mask_rope.png`, then settles in the physics; the guess is shifted until the *settled* rope lies where the picture shows it. After that nothing is corrected.
3. **Physics** (`physics.py`, MuJoCo): the rope is a chain of 27 capsules with ball joints (tuft, knot, short link, knot, long middle, and the same again). Bending and twist are elastic up to a yield moment, then the rope keeps the new shape. The bead is a free ring that slides on the rope between the knots. The arm joints follow `robot.npz`. Rope and bead move only through contact, friction, gravity and their own stiffness: no weld, no grasp rule, no choice between runs. If the integrator diverges (a numerical check only), the run is repeated with half the time step.
4. **Masks** (`silhouette.py`): outline of rope and bead in the calibrated camera, minus what the arm hides.
5. **Videos** (`render.py`): counter, paper and walls are textured from `first.png` only, hidden places are filled in. MuJoCo draws arm, rope, bead and shadows; without OpenGL a small CPU painter does.

## What was fitted (on the three dev videos, one set for all)
- Camera, arm pose, joint offsets, lag: from finger outlines, paper corners, finger tips touching the counter, knots between the closed fingers.
- Rope and bead sizes: measured in still frames.
- Stiffness, yield moments, friction, densities, size of the finger contact shapes: search on the silhouette error.

## Result on the dev videos
Skill 0.39; mean error 37 / 36 / 59 px, against 68 / 76 / 72 px if nothing moves. The first pick-up, carry and release happen in all three. **The second pick-up is missed in all three**, because the rope does not land exactly where the real one did. Changing the parameters by 0.2 % moves the skill between 0.29 and 0.45 (mean 0.37, three repeats).

## What is wrong with it
- A grasp is decided by millimetres, but the calibration is off by about 5 mm in depth, and the finger tips are 4-6 mm too high in some poses. To absorb that, the contact shape of the fingers is larger than the drawn finger: 7.5 mm longer, 5 mm wider on each side, about 1 mm thicker inside (`tip`, `wide`, `pad`, `pf`). The rope can be held slightly beside or below the visible tip.
- Video 3: the real knot turns up between the jaws, ours is held at the finger tips, so the rope hangs too low.
- The hanging rope swings too far when the gripper stops, and its tail can flip to the wrong side on the paper. This is the main error during the carry and spoils the next grasp.
- Video 2: the closed gripper pushes the rope around near the end; we do not reproduce that.
- Knots are spheres, frayed ends are smooth, finger pads do not deform, contact does not slow the arm.
- Tuned on three videos only, so new ones may score lower.
