# Towel simulator: notes

**Run:** `python sim.py IN OUT [--render]`. On the dev videos it takes about 25–30 s without `--render` and about 30 s with it, on one CPU thread. Needs numpy, opencv, mujoco and imageio-ffmpeg.

## How it works
- **Towel.** The first-frame mask is reduced to its four corners (TL, TR, BR, BL). That quadrilateral is filled with a 4 cm particle grid, which becomes a MuJoCo `flex` cloth: a 2D elastic shell (`elastic2d=both`, E = 1e5 Pa, ν = 0.2, 0.2 kg, contact friction 1.0, no self-collision). It lies on a table plane at z = 0.
- **Arms.** Each recorded hand position is mapped from its base frame into the table frame. Each arm drives two kinematic bodies:
  - a **press pad** (1.2 cm sphere) under the hand while the recorded gripper is open;
  - a **pinch clamp**: a top and a bottom plate, 6 cm wide and 30 cm long, that close on the cloth as the recorded gripper closes (3 mm squeeze, friction 5). The bottom plate retracts below the table when open.
- **Physics.** The cloth moves only through contact, friction and its own elasticity. No part is attached to a hand and no path is set by rule. The recorded gripper value only drives the clamp's closing, which is the robot's own motion. Integration is MuJoCo's `discrete` integrator at dt = 2 ms, with 0.6 s of settling before frame 0.
- **Output.** Each frame's cloth vertices are rasterised at (u, v) = (S·X, S·Y) to give `towel`. With `--render`, `camera.mp4` tints that silhouette over the first frame and marks the hands. `novel.mp4` is an oblique render of the cloth and hands.
- **Fallback.** If MuJoCo raises an error, the towel is held at its first-frame position. If a state goes non-finite, the last finite state is held.

## What was fitted, and on what
- **Image scale**: S = 370 px/m, from the grasped edge's image displacement against the hand's travel during the carry (156 px for 0.42 m, 141 px for 0.40 m, 152 px for 0.39 m).
- **Base positions**: world X = BX − y_base, Y = BY + x_base, with BX_left = 0.467, BX_right = 1.287, BY = −0.226. Both arms share one orientation. The hands sit on the towel edge at the press and grasp moments in all three videos.
- **Cloth thickness and clamp**: chosen on the dev scores. Cloth half-thickness 4 mm gave +0.12, 5 mm +0.34, 6 mm +0.36. Grip friction 3 gave +0.30, and a 2 mm squeeze +0.33. The 5 mm, 3 mm, friction 5 point is the centre of that region.

## Result on dev (official `score.py`)
- Skill **+0.34**. Case 1: 11.2 px against 14.4 for the static baseline. Case 2: 8.3 against 11.5. Case 3: 4.6 against 9.9. The static baseline scores 0 by definition.
- Frames before the first grasp match the first frame to within about 0.2 px. The error is all in the fold phase.
- Sensitivity: moving either arm base by ±1 cm changes the dev skill only between +0.32 and +0.35.
- **The dev number is optimistic.** I chose the thickness and clamp values by looking at dev scores. Before that choice, with a 3 mm cloth and other nearby settings, the three-case total ranged from about −0.36 to +0.03, and individual cases flipped between folding roughly right and not folding. The chosen region's neighbours all stayed near +0.3, which suggests a real effect rather than one lucky point. Still, expect less on new videos.

## What is wrong
- The grasp can slip during a fast lift, and the carried flap often lands short of the real fold.
- The 5 mm cloth thickness is a contact device, not a real towel (about 2 mm). The 30 cm clamp is longer than a real finger, to hold the whole edge.
- The lower jaw is a plate that passes through the table plane, so it can slide under the towel. This is a modelling shortcut.
- The arms, the hand orientation and the camera perspective are not modelled. The calibration is a similarity transform fitted by hand, so it is probably off by a few centimetres.
- The truth excludes towel pixels hidden by the arms, and the silhouette here does not.
- `camera.mp4` shows the arms only as markers. `novel.mp4` is a rough oblique render.
