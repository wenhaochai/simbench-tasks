# Rope / SO-100 simulator

`python sim.py IN OUT [--render]`. Files: `core.cpp` (physics and rasterizer; `core.so` is it compiled with
`g++ -O3 -fno-math-errno -shared -fPIC -static-libstdc++ -static-libgcc core.cpp -o core.so`), `model.py`, `render.py`,
`calib.json` (camera and arm), `params.json` (fitted numbers). No video or video frame is stored.

## How it works
- **Rope:** XPBD Cosserat rod (particles plus one frame per segment) with gravity, stretch/shear, bending and twist,
  damping, self-contact, and contact with Coulomb friction against the table and the robot. 2 ms steps.
  Start shape, thickness and bead come from `first.png` and `mask_rope.png`; its own curvature is the rest shape.
- **Robot:** kinematic. Each finger is two capsules side by side, plus one capsule for the gripper body. Their poses
  come from the recorded joints and gripper opening. These are the only way the robot touches the rope: no
  attachment, no grasp rule, no correction. Segments pinched between both fingers also get torsional
  friction about their own axis, capped by a Coulomb limit that grows with the squeeze.
- **One forward run** from the first frame gives the masks; the arm's drawn shape hides the rope behind it.
- **Rendering:** own z-buffer rasterizer. The camera view draws over the first frame with rope and arm painted out.
  The second view puts that picture on a table plane and a back wall and draws the whole robot.

## What was fitted (on the three dev videos)
- Camera from the paper's corners (letter size). Arm forward kinematics from `joints` to `hand` (sub-micrometre fit).
  Arm-to-paper placement and small joint offsets from hand-marked finger tips.
- By random search on the score measure, averaged over three slightly perturbed calibrations so that grasps do not
  depend on millimetre luck: placement correction, finger geometry, gripper scale, time lag, rope stiffness,
  friction, damping, thickness, bead mass.

## What is wrong with it
- Dev skill is 0.585 (mean error 25-33 px against 68-76 px for a still rope). The dev videos were used for fitting,
  so this is optimistic; test videos will likely do worse. The last search was run before the torsional friction was
  made stricter.
- After a few grasps the errors add up: the rope often lands with a different bend or orientation than the real one,
  sometimes folded on itself. A missed or extra grasp ruins the rest of a video.
- Grasping is sensitive to small changes. The fitted placement puts the finger capsules about 2 cm below the recorded
  hand (clamped at the table), more than the real arm's error can be: it makes up for crude finger shapes, and the
  contact in the physics is therefore not exactly where the drawn arm is.
- Several fitted numbers (friction, thickness, height offset) sit near the limits of the search and are effective
  values, not measurements. Rope thickness used in the physics is larger than the real rope.
- Knots are only thicker places. The renders are flat-shaded, the arm is made of boxes, painting out the start pose
  leaves smears, and the second view is only approximate outside what the camera saw.
