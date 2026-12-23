# Ball simulator: notes

Run: `python sim.py IN OUT [--render]`. Writes `OUT/masks.npz` (ball, bool, len(t) x 480 x 640); with `--render` also `camera.mp4` and `novel.mp4`.

## How it works
- **Camera.** The camera is a fixed affine map from robot frame (x, y, z) to pixels, `uv = [x, y, z, 1] @ CAM_A`. I fitted it once on the dev videos: the ball centroid against the right-wrist position in the carry phase (from the grasp to about 12 frames after the lift), 3 videos, median residual about 14 px. A pinhole fit was degenerate (focal length and offset unconstrained) and gave no better residual, so I used the affine model.
- **Ball size.** Radius in pixels comes from the area of the first-frame mask. Radius in metres is that value divided by the fitted scale, which gives about 1.7 cm.
- **Start state.** The ball centre is the back-projection of the first-frame centroid onto the height of the right wrist at the grasp. The table top sits one ball radius below it.
- **Physics (MuJoCo).** A static table box, and the ball as a free sphere (0.06 kg, friction 3). Two kinematic (mocap) bodies stand in for the hands:
  - Right palm: a flat square tray with a shallow rim (cup). Before the grasp it waits under the ball. After the grasp it follows the right wrist in x and y, and its top rises only when the wrist rises above its grasp height. It never goes below the table, so it can only push the ball up.
  - Left plate: at table height, following the left wrist in x and y, plus a fixed offset (fitted on dev 1 from where the ball finally rests).
- Nothing is attached to a hand. The ball moves only by gravity and contact/friction. The recorded finger joints are not used. The grasp time is taken from the wrist rise (2 frames before the first lift above the start height), not from the gripper.
- Silhouette: a disc of the first-frame radius at the projected ball centre. Occlusion is not modelled.
- Rendering: `camera.mp4` is the first frame with the ball inpainted out, with the simulated ball drawn over it. The robot is not drawn. `novel.mp4` is a plain background and the ball seen from a pinhole camera orbiting the scene.

## Fitted or chosen on dev
- Affine camera (above).
- Grasp timing (2 frames before the lift). This was the most sensitive choice: 0 frames gave skill 0.12, 6 frames 0.21, 2 to 3 frames about 0.36.
- Friction 3 and palm half-size 6 cm: small gains, but chosen on dev.
- Left-plate offset (0.073, -0.288) m.

## Dev result (`score.py`)
- Mean error per video: 26.5 / 41.1 / 25.0 px, against 49.8 / 48.0 / 45.5 px if nothing moved. Skill 0.36.
- The choices above were picked on these same three videos, so this number is optimistic.

## What is wrong
- **Release is missing.** In the real videos the ball is put down on the racket, which lies on the table, and falls about 12 cm. In the simulation the ball stays in the palm cup until the end, so the last 20 to 30 frames are far off (about 100 to 150 px). The cause is that the recorded hand never descends, and a friction-only palm cannot let go. Modelling this needs the finger geometry, which I did not do.
- Affine camera: depth is not observable, so the 3D positions along the viewing ray are not reliable. Physics happens in 3D, so gravity and contact are only approximately right.
- The palm is always horizontal. The hand orientation (`hand_rot`) is ignored; I tried several Euler conventions and none gave a clearly upright palm at the grasp.
- The racket is not modelled. Its place is a fixed offset from the left wrist.
- No occlusion: the real silhouette shrinks when the hand covers the ball.
- The ball's pixel radius is constant; the real one grows when the ball is nearer the camera.
- Video 2 carry is worst (41 px): the sim ball rises faster than the real one in frames 36 to 48.
