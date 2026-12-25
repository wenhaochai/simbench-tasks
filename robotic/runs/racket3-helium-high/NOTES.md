# Airbot MMK2 Racket-and-Ball Simulator

## How It Works
- **Physics engine**: Rigid-body simulation in MuJoCo (`timestep = 0.0025 s`, `Newton` solver with `35` iterations, `impratio = 15`, `noslip_iterations = 4`, `condim = 4` sliding/torsional/rolling friction). One continuous rollout runs from frame `0` to `len(t) - 1`; all object motion comes strictly from gravity, contact, and friction.
- **Objects**:
  - **Table**: Horizontal plane at `z = 0.9781 m` with procedural plaid tablecloth texture used only when `--render` is enabled.
  - **Racket**: Free body consisting of a thin mesh cylinder (`r_in = 0.1074 m`), a 36-segment overlapping rounded capsule rim (`tube r = 0.0115 m`, raised pocket wall ~`15 mm`), Y-throat capsules, blue handle grip capsule (`x = -0.1874..-0.271 m`, `r = 0.015 m`, raised `+4 mm` so the bottom sits flush on the table), and butt cap.
  - **Ball**: Free sphere (`r = 0.0300 m`, `m = 0.015 kg`) with compliant damped contact (`solref = 0.021 1.85`) matching a light foam ball.
- **Robot hands**: Both hands are **dynamic `freejoint` bodies** coupled to `mocap` target bodies driven strictly by `robot.npz` wrist poses (`hand_*`, `hand_rot_*` via extrinsic `xyz` Euler / SLERP) through stiff `<weld solref="0.006 1" solimp="0.95 0.99 0.001"/>` constraints. Using dynamic welded bodies instead of direct `mocap` bodies ensures tangential friction sees the true velocity of the moving hands. Each hand has an articulated 4-finger + 2-link thumb model actuated by `<position>` drives from `fingers_left` and `fingers_right`. No object is ever attached, teleported, or corrected.
- **Start state & outputs**: `fit_start_state` backprojects the `mask_ball.png` centroid onto `z = Z_TABLE + R_BALL` and detects the blue racket inner ring and handle direction in `first.png`. Each frame's visible `ball` mask is rendered by MuJoCo's segmentation renderer from the calibrated camera. With `--render`, `camera.mp4` (recorded viewpoint) and `novel.mp4` (opposite elevated viewpoint) are written at 10 fps.

## What Was Fitted (from `/task/dev/{1,2,3}`)
- **Camera & conventions**: Vertical vanishing point of the plaid tablecloth and flat-racket circle rectification gave `f = 640 px` (`fovy = 41.11°`, `cx = 320`, `cy = 240`), `CAM_POS = [0.3689, 0.0973, 1.4584]`, `R_CW` (tilt `34.21°`), and `Z_TABLE = 0.9781 m`. Exhaustive testing of all 24 Euler conventions selected extrinsic `xyz` (`inv = False`, `lag = 0`).
- **Wrist-to-palm mounts & hand CAD**: Calibrated shared right-hand pinch frame (`T_PINCH_R`, `R_MR`) and left-hand grip frame (`T_GRIP_L`, `R_HR` with small CAD delta `[-7.6°, -12.6°, -11.4°]` and offset `[-0.023, -0.016, -0.007]`), plus shared finger mount positions, lengths, initial curl angles, palm pad height, and left actuator gains (`kp = 11.9`, `forcerange = ±6.0`).
- **Contact & material parameters**: Shared evolutionary search against the three dev videos fitted `ball_solref = (0.021, 1.85)`, `ball_friction = (2.00, 0.080, 0.040)`, `racket_friction = (1.20, 0.020, 0.016)`, `grip_friction = (0.78, 0.075, 0.005)`, `hand_friction = (2.50, 0.120, 0.040)`, `table_friction = (1.59, 0.015, 0.010)`, `rim_height_offset = 0.003 m`, and `handle_grip_end = -0.271 m`.

## Results on `/task/dev` (EMD pixel error, lower is better)
- `dev/1`: `46.4 px` (nothing-moves baseline `49.8 px`)
- `dev/2`: `30.8 px` (baseline `48.0 px`)
- `dev/3`: `24.3 px` (baseline `45.5 px`)
- Overall skill: **`+0.317`** (`0` = nothing moves, `1` = real video). Visually, all three sequences lift the racket, pick up and place the ball inside the raised rim, lower the racket flat, and release cleanly.
- Sanity checks with modified robot motions confirm pure physics: keeping the left fingers open or shifting the left wrist up `+8 cm` leaves the racket on the table; keeping the right fingers open or shifting the right wrist up `+8 cm` leaves the ball on the table.

## Limitations & What Is Wrong With It
- **Held-racket placement bias**: During the grasp-to-lift transition (`f=16–28`), the real robot's wrist sweep slides the racket handle ~`5 cm` relative to the palm while our rigid handle/palm model seats it slightly lower and farther right (`~40–70 px` on screen). This shifts the resting ball location inside the rim and accounts for most of the remaining EMD error (especially `dev/1 f=57–71` and the final frames of `dev/2` and `dev/3`).
- **Thumb joint discrepancy & sensitivity**: In `dev/3` the recorded left thumb flexion drops to `~1.03 rad` while still holding the racket, forcing a balance between holding securely across all three episodes and avoiding overly stiff finger wedging. As a result, `dev/2` is somewhat sensitive to `±5 mm` / `±3°` racket start perturbations or `±15–20%` mass/friction changes (the ball can bounce out of the rim or the racket can catch during release).
- **Ball rolling & occlusion**: In `dev/1`, the real ball rolls from the upper rim toward the center after landing, whereas the simulated ball lingers near the upper rim. In `dev/1 f=30–31`, the slightly lower/shifted lifted racket briefly occludes the ball, causing `100 px` empty-mask penalties.
- **Simplified visuals & geometry**: The racket mesh is modeled as a flat rigid cylinder rather than a slightly compliant net, the robot arms are truncated stubs, and distractor toys on the table are omitted.
