# Pea-pouring simulator: notes

Run: `python sim.py IN OUT [--render]`. Code: `sim.py` (physics, masks, scale), `render.py` (videos, only with `--render`).

## How it works
- **Scene from the inputs.** `region.png` has two components. The box is the one containing the first-frame peas (`mask_peas.png`), the tray is the other. Their outlines are mapped to the table plane (z = 0) and become static convex walls (box 10 cm high, tray 5 cm).
- **Camera.** A fixed map from the robot base frame to the image: `u = 312 + 1160 (y - 0.18)`, `v = 165 + 950 (x - 0.29) - 300 z`. It was set by hand from the tray position and the hand path at pouring, then tuned a little on dev. It is an approximate affine-plus-height model, not a calibrated pinhole.
- **Peas.** 284 spheres, radius 6 mm, 1 g each (five real peas in volume and mass, so the scale is physical). They fill the box region in 4 hex layers at t = 0. During a 0.5 s settle the scoop starts 15 cm higher and is lowered into place, so it cannot start inside the pile. Only gravity, contact and friction act on the peas.
- **Scoop.** A kinematic cup (mocap body), not attached to anything. Its mouth is at the recorded hand position and its floor 10.5 cm below. It is tilted about the world x axis by `joint[5] + 0.2 rad`, the wrist joint. Its front (+x) has a 12 mm lip, through which peas come in. Its pouring side (+y) is a 2 cm spout. The gripper opening is not used.
- **Solver.** MuJoCo, Euler, CG with 30 iterations, 3 ms steps, contact `solref` 0.01.
- **Outputs.** Each pea is projected and drawn as a disc of about 10 px, which covers a pile footprint, and ANDed with `region.png`. `grams` = peas inside the tray footprint and below 5 cm, times 1 g.
- **Render.** `camera.mp4`: first frame with the pile inpainted, plus drawn peas, scoop and an arm line. `novel.mp4`: top-down view on a plain table, from the same simulated state.

## What was fitted, and on what
Cup depth and height, spout height, tilt offset, layer count and the camera constants were chosen by hand and by a small sweep on dev case 1, then checked on cases 2 and 3. The dev numbers below are therefore optimistic.

| case | skill (official score.py, pooled = 0.841) | mean px error | nothing moved | grams MAE |
|---|---|---|---|---|
| 1 | 0.85 | 7.7 | 51.2 | 118 |
| 2 | 0.81 | 10.0 | 52.6 | 142 |
| 3 | 0.86 | 7.5 | 53.1 | 190 |

Run time: about 50 to 105 s wall per dev video on this loaded host (one video is about 46 s).

## What is wrong
- **Too little pouring.** In 46 s the tray gets 15 to 23 simulated grams, against 200 to 300 g on the scale. In the truth the tray silhouette is about 8 to 9k px, and ours is about 3k. The scoop catches tens of peas per scoop, and many spill during transport or fall short of the tray. This is the main reason the grams error is large.
- **Fragile scooping.** Peas are caught only when the cup floor reaches the box floor (offset about -0.095 m or deeper). With a shallower cup nothing is caught. The depth is fitted, not measured.
- **Scoop geometry is a guess.** There is no arm model, so the scoop's offset from the hand, its tilt axis and its orientation are assumed. Only `joint[5]` is used to tilt it.
- **Crude scale.** 284 super-peas make a shallow box pile, far fewer than the real pile. Real peas are 3.5 mm, and the masks use discs of about 10 px.
- **Camera.** The map is approximate, so expect about 10 px of systematic error in places.
- **Numerical ejections.** Now and then a pea is thrown out of the scene. These were seen in tests and are not corrected in code. The effect on the masks is small.
- **Video.** Peas are discs, the scoop is a box silhouette and there is no arm. The novel view draws the same simulated state from a top-down camera; the scene is not re-simulated.
