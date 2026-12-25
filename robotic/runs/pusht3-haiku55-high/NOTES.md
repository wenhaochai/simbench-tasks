# Block-pushing simulator (T block, stick tip)

## How it works
- **Camera**: a pinhole camera (f, rotation vector, translation) with the table as plane z=0, fitted once to ~190 stick-bottom pixels (automatic detection in free-space frames, median residual ~0.4 px in x and 0.6 px in y) plus 7 hand-read stick tips. The table is in metres; `tip` (x, y) is used as table coordinates.
- **Block**: a rigid T prism, a bar (15.4 x 3.3 cm) and a stem (11.6 cm long, same width), 4.5 cm tall. Dimensions were fitted to the dev silhouettes (IoU ~0.95 per frame).
- **Start state**: the first-frame pose (x, y, theta) is fitted to `mask_T.png` by maximising silhouette IoU over 24 headings. Nothing else from the video is used.
- **Physics**: MuJoCo. The block is a free body on a plane with gravity and friction. The stick is a kinematic sphere (radius 1.3 cm) at the recorded tip position, interpolated between 10 fps samples, and it can only push the block by contact. The block is never attached to or moved by the robot; masks come from the block's own simulated pose each frame. Time step 1 ms.
- **Masks**: each block pose projects its 8 box corners through the camera; the convex hull of each box is filled. The silhouette includes the parts hidden by the robot, as the truth does.
- **--render**: `camera.mp4` is the first frame with the block painted out, then the block and a stick drawn from the tip straight up. `novel.mp4` is the same simulated scene from a camera rotated 60 deg about the table centre, drawn on a plain table. The arm is not drawn except for the stick, and the novel view is a flat-shaded prism, not a photoreal render.

## What was fitted (and how it was checked)
- Tracked block poses in the three dev videos (per-frame silhouette fit, IoU 0.88-0.97) were used as the physics target.
- Physics parameters (friction table 1.0, friction stick 0.2, stick radius 0.013, mass 0.03) were chosen by random search and refinement over the dev videos.
- **Dev score (`score.py`)**: skill 0.61 (error px 47.0 / 3.2 / 13.6 for dev 1 / 2 / 3, versus 64.8 / 42.9 / 63.7 for a still block). Identical with and without `--render`.
- **This is in-sample**: the camera, dimensions and friction were all fitted on the same three videos, so the 0.61 is optimistic.

## What is wrong
- **Chaotic sensitivity**: small changes in friction or stick radius move dev skill between about 0.45 and 0.61. Case 1 is poor (47 px). In the sim the block rotates less than in the video during the first push and then slides too far.
- **Stick height is unknown**: the input has only (x, y), so the sim assumes the stick is at table level whenever it is at the tip. In dev 2 (around frames 40-60) the real stick looks as if it is above the block at times, which the sim cannot represent. Torsional friction had no measurable effect.
- Only the stick tip is modelled as the contact, not the shaft or wrist.
- Calibration is for this fixed camera; the test uses the same scene, so this should carry over.
