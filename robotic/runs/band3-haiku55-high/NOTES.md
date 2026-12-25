# Rubber-band simulator: notes

## How it works
- `sim.py IN OUT [--render]` is a position-based (XPBD-style) simulator written in numpy/OpenCV only.
- **Band:** a closed chain of 100 particles (total mass 4 g, radius 2.2 mm). Neighbour
  distance constraints (stiffness 600 N/m per segment, two-colour Gauss-Seidel), 4 iterations
  per 1 ms substep, velocity damping 0.2/s, gravity.
- **Initial state:** the band mask in `first.png` is back-projected onto the table plane
  (z = -0.067 m) with the fitted camera; the ring's radial midline is resampled to 100 nodes.
- **Table:** plane contact; band-table friction clamps tangential slip by mu=0.8 times the
  accumulated normal correction plus gravity.
- **Pillars:** three vertical cylinders (radius 22 mm, height 139 mm) with radial push-out
  and friction 0.5.
- **Gripper:** the two jaws are kinematic and follow the recorded hand path (`hand`, base
  frame) and the recorded gripper reading (interpolated to a jaw gap, 30 mm open / 3 mm closed,
  with a 0.6 m/s speed limit). The closing axis is the joint-0 pan plus a fixed 53 deg offset.
  The jaw is modelled as a 1-D clamp along the closing axis: band nodes in the jaw zone are kept
  in the gap, and a gap below the band diameter squeezes them. The squeeze overlap feeds a
  normal-load proxy for a velocity-level friction clamp (mu=1.0). Nothing is attached: the band
  moves only through contact, friction, gravity and its own elasticity.
- **Rendering:** `camera.mp4` overlays the band (red) and pillar outlines on `first.png`;
  `novel.mp4` is a top-down view of the table. Both at 10 fps, 216 frames.
- Runtime about 11 s per case, single thread, with or without `--render`.

## What was fitted
- Camera (f = 555.6 px, principal point at image centre, rotation vector and translation):
  fitted from manually identified gripper and pillar points, refined so the grasp matches
  the hand path in cases 1 and 2 (within 0–2 px); case 3 is still 14–30 px off. Expect
  several cm of error.
- Table height -0.067 m; pillar x/y positions from the first-frame image blobs.
- Jaw geometry (`GRIP`): `u_fixed`, `gap_closed`, `jaw_low`, `jaw_half_w` and `phi0` were set
  by hand from the band's position at grasp, then tuned on the dev cases.

## Results on /task/dev (score.py)
- Skill 0.023 overall: case 1 66.2 px vs 74.3 nothing moves; case 2 70.0 vs 66.1; case 3 70.1 vs 70.7.
- The grasp works: the band is squeezed, lifts about 5 cm with the hand and moves sideways.
  Case 1 is the only clear improvement.

## What is wrong / known limits
- The band does not travel to the pillars as in the truth. It slips out of the jaw after
  lifting, drops onto the table near x = 0.19 m and stays there. Pillar contact is never
  exercised in a meaningful way.
- Case 2 is worse than "nothing moves": the long jaw zone disturbs the band during the
  approach (errors rise from frame 30).
- Friction and grip strength are not calibrated against real forces. The squeeze proxy,
  friction coefficients and jaw geometry are tuned on three cases, so they may not generalise.
- Camera calibration, band width (10 px drawn) and table height are estimates.
- Earlier attempts (MuJoCo flex, position-based jaw friction) were unstable and were dropped.
  Position-based jaw friction blew up because the friction correction feeds back through the
  stretch constraints; velocity-level friction is stable.
