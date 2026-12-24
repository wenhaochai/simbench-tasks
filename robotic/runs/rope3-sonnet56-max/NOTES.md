# SO-100 rope simulator

`python sim.py IN OUT [--render]`: one forward simulation from the first frame; `masks.npz` is the visible rope of that run.

## How it works
- **Robot.** The recorded joints go through an SO-100 forward-kinematics model (PCHIP in time, fitted time offset). The arm
  enters the physics only as moving collision bodies: two tapered jaws and the gripper housing. The recorded gripper value
  does one thing: it sets the angle of the moving jaw.
- **Rope** (own C++, XPBD, 1.25 ms steps): 48 particles, inextensible (tridiagonal solve), bending (stiffer in the knots, no
  restoring force below a fitted share of the curvature seen in the first frame), damping, gravity, Coulomb friction on
  jaws, table and itself. A rope clamped between both jaws gets a higher friction coefficient than one resting against a
  single face (soft rope deforms round the edges of a pinch). This is read from contact, not from the gripper value. The
  black nut is a separate mass threaded on the rope that slides, with friction, between the inner knots. There is no
  attachment, scripted motion or path correction.
- **Start state.** Centre line of `mask_rope.png` put on the table plane, nut from the dark blob in `first.png`, length from
  the image blended with a fitted length (the pale end tufts are often missing from the mask), knots at fitted places.
- **Rendering.** Own rasteriser. `camera.mp4` is the first frame, with what arm and rope covered rebuilt at run time (wall
  and paper smoothed in, stone synthesised), plus arm, rope, knots, nut and shadows. `novel.mp4` shows the same run with
  table and walls ray-cast. Nothing from the videos is stored. `csim.so` is compiled from `csim.cpp`.

## What was fitted (on dev/1-3)
- Camera (pose, focal length, two radial terms, principal point), joint zero offsets and small link errors, wrist roll, jaw
  pivot and jaw outlines, paper pose, table height and tilt: from the green jaw marks, the paper edges and the frames where
  the jaws must touch the rope. These are constants in `model.py`.
- About 35 physics and rope-shape parameters (`params.json`): CMA-ES on a sub-sampled version of the score over the three
  videos, with small random shifts of the start position so that grasps do not depend on a lucky millimetre.

## Result on dev
Skill **0.64** (mean error 24 / 26 / 28 px; a still rope scores 68 / 76 / 72). A video takes about 3 s, about 30 s with
`--render`. This is the fit's own set, so expect worse on new videos.

## What is wrong
- Grasps are knife-edge. A few mm decide whether a knot is caught, and where. With the start moved by a few mm (five random
  tries) the dev errors averaged 24 / 28 / 32 px, worst 40, but many parameter sets that scored nearly as well missed a
  grasp in one of those tries. On a new video the likely large failure is a missed or false grasp, after which the rest of
  that video is off.
- After a carry the rope is often laid down with its lower end pointing the wrong way: it has no torsion stiffness, so its
  bends swing freely, and the grip is often further from the end than the real one.
- The open jaws do not always let go: a rope end wrapped over the tip of the fixed finger can stay there and be picked up
  again (dev 2 and 3 end like that; the real rope drops free).
- Friction, damping, masses and jaw sizes are effective values, not measurements: the pinch friction (above 2) stands in
  for the form closure that 48 particles cannot show, and table friction sits at the lowest value allowed in the fit.
- The colliding jaws are fitted about 1.6 times wider than the drawn ones and reach 4 mm past the calibrated tips.
- Calibration errors are a few mm (the paper's punch holes miss by about 5 px).
- The rendered arm is a rough box model and the rebuilt background behind it is smoother than the real bench.
