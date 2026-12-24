# Ball simulator for the MMK2 racket scene

## How it works
- `sim.py IN OUT [--render]`. The yellow ball is the only object that is scored. It is one dynamic sphere in MuJoCo (2 ms steps, 50 per recorded frame) on a table plane.
- Frame: robot frame, z up. The fitted camera projects robot-frame points to pixels. The start state comes from `mask_ball.png`: the mask centroid and radius are back-projected to 3D, and the table sits one ball radius below the ball.
- The robot drives kinematic (mocap) bodies from `robot.npz`:
  - **Right cage**: two walls on +/-x, two on +/-y and a palm plate under the ball, centred on the right wrist (plus a fitted offset). The cage exists only while the right fingers are closed (closes above 0.6, opens below 0.3 on four finger joints, so it has hysteresis); when open it is parked far away, so the approach does not touch the ball. The ball is held and lifted only by contact and friction (friction 2.5). When the cage opens, the ball falls.
  - **Racket**: a disc of radius 0.12 m. While the left fingers hold it, it is welded to the left wrist (rotated by the wrist Euler angles, XYZ convention, fitted offset). When the left fingers close and then open, the weld is released and the racket falls under gravity and rests on the table.
- No attachment of the ball, no rule for its path, no correction before or after the run. The grasp succeeds only if the cage contacts hold it.
- Output: `masks.npz` is the projected ball disc (radius f*r/depth). With `--render`, `camera.mp4` shows the first frame with the ball inpainted out, then the simulated ball, racket and wrist markers. `novel.mp4` shows the same motion from a camera turned 70 degrees about the table and moved back, on a plain background.

## What was fitted (dev/1-3 only)
- Camera: pinhole, f=525 px, centre (320, 240), rotvec [-3.98, 1.241, 0.639], t [0.145, 1.089, 1.210]. The first estimate came from ball centroids while held in the right hand (median residual about 4.5 px). The hand-to-ball offset is absorbed into the translation, so the wrist is taken as the ball centre. f and t were then refined on the official score.
- Ball radius 0.0355 m, from apparent size against depth. Ball mass 0.05 kg.
- Cage: centre offset (0.02, 0.02, -0.02), closure thresholds 0.6/0.85, on at 0.6, opens below 0.3, wall penetration 0.012, palm gap 0.02, friction 2.5.
- Racket: wrist-frame offset (0.078, 0.203, -0.279) with XYZ convention. Its mass is 0.2 kg.
- These were set by a coordinate search on the official skill over the three dev cases. Expect the dev number to be optimistic.
- Frame timing: the ball state recorded for frame i is the state at t_i (checked against the first frame).

## Results on dev (official score.py)
- skill 0.518. Mean error: case 1 20.3 px (static 49.8), case 2 14.5 (48.0), case 3 30.8 (45.5).
- About 1 s per case without `--render`, about 1.5 s with it. Checked with truncated, delayed-grasp and moved-left-hand inputs: no crash.

## What is wrong
- **Outcome**: in the simulation the ball does not land on the racket. The real ball ends on the racket at about (0.5, -0.1, 1.13) m. The model's racket is released about 25 cm away, so the ball rests on the table. This is the largest error in cases 1 and 3, and the judge will see it.
- **Racket pose**: a fixed rotated offset cannot fit both the start and the release positions, so the racket model is a rough guess. The wrist orientation convention is not documented, and the fit residual is 0.2-0.3 m.
- **Release**: the real ball stays in the hand for about 15 frames after the fingers open. The sim cage opens at a fixed closure threshold, so its release timing is only approximate. After the ball falls, it drifts across the table (leftover velocity, little rolling friction).
- **Carry**: during the lift the sim ball lags the real one by 20-60 px. The gripper is a box cage, not fingers, and the finger mapping is a threshold on four joint values.
- Occlusion by the hands is not modelled, so the sim disc is full when the real ball is partly hidden.
- The camera is approximate, with the hand orientation unused and the focal length fitted.
- Renders are crude overlays. The robot is drawn as grey dots and the racket as a flat disc, and the novel view has a plain background.
