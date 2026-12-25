# Ball simulator: notes

## How it works
`sim.py IN OUT [--render]` builds a MuJoCo scene and runs it from the first frame to the last.

- **Robot = kinematic.** The right gripper is four mocap pads (±x, ±y in the hand frame). Their spacing is set by the recorded right-finger closure (sum of the 12 finger values, mapped linearly between two fitted values). The racket is a mocap body with a rim (ring of capsules), a thin net disc and a handle capsule.
- **Racket phases.** Before the left grasp (left-finger closure, same linear mapping) the racket lies on the table at the pose from its blue rim in the first frame. While held it follows the recorded left wrist with a fitted offset. After release it is put down: the pose at release, lowered until it touches the table.
- **Ball = free rigid sphere**, mass 0.03 kg, friction and gravity from MuJoCo. Its start is back-projected from `mask_ball.png` onto the table plane. It moves only through contact (pads, racket, table), friction and gravity. Nothing attaches it to a body or moves it by rule.
- **Output.** Each frame's silhouette is the projected sphere (radius f·R/depth). Occlusion is not modelled.
- `--render`: the background is the first frame with the racket's rim and handle inpainted; the ball and racket are drawn from the simulation. `novel.mp4` is a second camera on the table from the side and above, with a plain background.

## What was fitted (dev cases 1–3 only)
- Euler convention of `hand_rot`: `yzx`. It won a 12-way test (best silhouette fit of the racket, and the racket lies flat at rest). `XZY`, which the earlier fits used, was rejected.
- Camera (rotation, translation, focal length, principal point at the image centre), table height, ball radius (kept at the 0.028–0.040 m bound; the fit wants the upper end), right-gripper grasp point and pad gaps, racket offset (rotation and translation in the left-hand frame), racket rim radius and handle length.
- Method: CMA-ES on the mean EMD error of the three dev cases, with the racket offset also refit to the blue silhouette.

## Results (dev, in-sample)
- Score: skill 0.37 (mean error 30.6 / 23.6 / 34.0 px vs 49.8 / 48.0 / 45.5 px if nothing moves).
- Holdout check (fit on cases 1–2 only, scored on case 3): case 3 gets 40.0 vs 45.5. That is skill about 0.12. The dev numbers are optimistic. Expect weak transfer to the test videos.
- `--render` on dev takes about 2 s; without it about 1 s. Shorter and longer robot files run.

## What is wrong / missing
- **Camera is weakly determined.** Ring-centre and in-hand ball fits to the wrist position only reach 10–15 px. The scale and focal length are set mostly by the ES fit.
- **Grasp is approximate.** Four pads closing on a sphere, with a fixed gripper offset. Friction and mass are not tuned. Case 3's hold and drop location are off by several centimetres, and the ball lands on the wrong side of the racket.
- **Racket is not physically held.** It is a kinematic body that follows the left wrist while the left fingers are closed, and it is lowered onto the table at release. This is a robot-tool simplification, not contact between the racket and the hand. The left-finger closure also decides when the racket is held. That is a racket decision, not a ball grasp decision, but the put-down timing does affect where the ball ends up.
- **Render is approximate.** The racket is drawn from the model and drifts by 30–60 px during the held phase in case 3. The real racket's net stays in the background as a faint ghost. The gripper is not drawn.
- **Fit is not converged.** The CMA-ES runs were still improving slowly and were stopped at a time budget.
