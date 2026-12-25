# Foam box tipped by two WidowX AI arms: simulator

**How it works.** `sim.py IN OUT [--render]`
1. *Start pose* (`observe.py`): x, y and yaw of the resting box are fitted to `mask_foam.png` and `first.png`. Nothing else is taken from the images.
2. *Physics* (`physics.py`, MuJoCo, 3 ms steps): one run from the first frame to the last. The arm links follow the recorded joint angles; gripper opening, `hand` and `hand_rot` are not used. Every arm joint has a stiff spring in series, because the video shows the hands give way by 1-3 cm under load. The box is a free body made of convex parts. Only contact, friction, gravity and its own elasticity move it. The far end of its right wall is an elastic flap on a hinge (that wall visibly bends in clip 2). There is no attachment, no path correction and no rule that looks at the outcome.
3. *Masks*: the box is ray-cast through the fitted camera; the simulated robot hides it.
4. *Movies* (`render.py`): own ray caster with shadows. In `camera.mp4` the background is the given first frame with the robot and box removed; box, robot and shadows are drawn from the simulation. `novel.mp4` shows the same run from a low side view.

**What was fitted** (three dev clips, one parameter set, `params.json`)
- Camera, robot bases, table height, finger length: hand-labelled fingertips, box outlines, inner edges of the box.
- Box shape: outlines; about 33 x 32 x 12.5 cm.
- Friction, foam density, contact softness, joint and flap stiffness: search over whole runs with slightly changed starts and parameters, on the official pixel error; before that on short pieces started from the tracked box and on the measured shift of the hands under load.

**Dev result** (mean pixel error, in brackets if nothing moved): clip 1 6.5 (19.9), clip 2 6.5 (19.1), clip 3 4.5 (17.7); skill 0.69. The box ends on its narrow side in all three. With small random changes of all parameters and of the start pose (about 2 mm) the skill on the same clips averages about 0.63. New clips can be worse.

**What is wrong with it**
- The outcome depends on a few millimetres where a fingertip catches the wall. One camera gives heights only to about 1 cm, so contact can start a few frames early or late, or slip where the real finger holds.
- The foam does not dent, and only one wall bends, as a rigid flap. The real wall bends smoothly.
- Clip 1: the box slides about 3 cm along its length as it stands up. Clip 2: the first tilt ends about two frames early, and the second one is faster than in the video. Clip 3: the first drag by the right finger comes late and turns the box too little.
- Joint springs are linear; gear play and friction in the arms are left out.
- The fit also shifts the centre of mass by about 1 cm and gives the left finger less friction than the right. Both stand in for shape and grip details that are not modelled.
- Density, friction and stiffness are the values that make the runs fit, not measurements; three clips cannot separate them. The fit was tested only on these clips.
- Rendering: simplified robot shapes, cables as thin curves, one lamp plus ambient light; the surroundings in the novel view are invented.
