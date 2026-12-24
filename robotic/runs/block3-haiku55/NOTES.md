# Block grasp simulator — notes

Run: `python sim.py IN OUT [--render]`. Files: `sim.py` (simulation, silhouette, CLI), `render.py` (videos), `params.py` (fitted constants only, no video data).

## How it works
- **Engine: MuJoCo.** World in metres; robot-frame state × 0.1.
- **Block**: free rigid upright cylinder (radius R, half-height H) on a floor plane (z = 0), friction μ, mass 0.05 kg. Its start (x, y) is fitted to the first-frame mask: the mask centroid is back-projected to the table, then a Nelder–Mead search matches the projected silhouette.
- **Gripper**: a dynamic hand body with three slide joints (x, y, z), each driven by a position servo (kp 2000, damping 30) that tracks the recorded hand position. Two finger boxes are slide joints on the hand (position servos, kp 3000, damping 20). The finger target comes from the recorded opening (closed-gap = 2R − pen, open-gap = s_open, linear in between). The fingers have half-height H, so they cover the block. Nothing is attached and no rule moves the block: it moves only through contact, friction and gravity.
- **Camera**: pinhole, 3×4 matrix (`sim.cam_matrix`). Its position was fitted from frames where the block is held (block centroid vs hand position, robust least squares; median residual 0.8 px). The hand-to-block offset is zero in xy. The world origin is placed at the table.
- **Silhouette**: convex hull of the projected top and bottom circles of the cylinder (rendered with `cv2.fillConvexPoly`). Occlusion by the robot is not modelled.

## What was fitted (on dev 1–3)
- Camera: 7 parameters, from held-block frames plus the resting-block correspondences (`camreg2`).
- Physics: R, H, μ, pen, s_open, finger angle θ. Fitted by Powell on (centroid error / 10 + 1 − IoU) over the three videos, with the same start refinement as at runtime.
- Servo gains and damping were set by hand from isolated grasp tests, not fitted.

## Results
- Dev, in-sample, scored with `score.py`: block error 2.3 / 0.7 / 0.7 px against 19 / 27 / 34 px if nothing moves. Skill **0.954**.
- Leave-one-out (physics fitted on two videos, scored on the third): skill 0.83 (video 1), 0.94 (video 2), 0.98 (video 3); mean ≈ 0.92. The camera was fitted on all three videos, so this check is optimistic about the camera.
- Sanity: with the gripper held open, the block does not move (xy drift 0).
- Speed: 3–11 s per case without `--render`, 4–5 s with it.

## What is wrong / limits
- **Approach push**: in video 1 the real block is pushed by the fingers (~10 px) during the approach; the sim pushes it less. This was the largest remaining error before the final fit.
- **Grasp sensitivity**: the outcome depends on the start position to a few mm. The start is refined from the mask, which helps, but a bad mask (e.g. occlusion in the first frame) could change the grasp.
- **Robot is not simulated**: the arm is absent; the hand is a box with fingers. The `--render` robot is a schematic (a white bar and wrist box), so the judge will see the block and the gripper, not a realistic arm.
- **Novel view**: the fitted camera orbited 60° about the workspace centre. It is a plausible view, not a calibrated one.
- **Camera extrapolation**: the camera is fitted on a small held region (lift ~13 cm, x/y range ~10 cm). Scenes with the block far from this area may project less accurately.
- **Friction is needed for lifting**: with μ and the squeeze (pen) fitted to dev, a much softer or stickier block would change the lift; the fitted μ hit its bounds in some fits, so the friction value is not well determined.
- Block radius and height are fitted together. Their product is well determined from the silhouette area, but R and H trade off somewhat.
