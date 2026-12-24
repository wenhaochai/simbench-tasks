# Rope simulator: notes

**Status.** Runs end to end and follows the rules: nothing is attached or moved by a rule, and the rope moves only through contact, friction, gravity and its bending forces. It does **not** lift the rope yet. On /task/dev the skill is **−0.019**, marginally worse than predicting no motion.

## How it works
- **Use.** `python sim.py IN OUT [--render]` writes `OUT/masks.npz` (`rope`: bool, T×480×640). `--render` also writes `camera.mp4` and `novel.mp4` (640×480, 10 fps).
- **Camera.** Pinhole model with constants `CAL_P` (intrinsics, rotation, translation, base placement). Fitted by differential evolution to rope pixels in frames where the rope was held, plus three closed-gripper tip clicks (tip residuals ≤ 4 px).
- **Initial rope.** Geodesic path through the mask between its two far ends, back-projected to the table and resampled to 12 mm: 16–17 capsules, 0.185–0.199 m. The bead (dark pixels, V < 70) becomes a 5 mm sphere.
- **Physics (MuJoCo 4.2.0).** Rope = capsule chain (r 2.5 mm, ball joints, no self-collision; friction 0.8, table 0.6). The hand is a mocap body following the recorded `hand` (z ≥ 2 cm). Two jaws (4×40×40 mm, friction 2.0) sit on slide joints, each pushed by a constant ±0.5 N motor toward half the separation implied by the recorded gripper value (6 mm at 16, +1.38 mm per unit above). Closing axis = `pan − wrist_roll`. Implicit integrator, dt 1 ms, 0.3 s settle.
- **Silhouettes.** Capsules are projected through the camera with width 2·r·1.4. First-frame areas match the masks to within 16% (2240/2084/4473 vs 2651/2088/4903 px).
- **Videos.** `camera.mp4`: first frame with the rope inpainted out, simulated rope in yellow, white dots at the jaw tips. `novel.mp4`: the same rope on grey, from a look-at camera at (0.05, 0.45, 0.55) m, f = 560 px.
- **Fallback.** Non-finite state or an exception holds the first-frame rope still (message on stderr). Not triggered on dev.

## Fitted or chosen on dev
- `CAL_P`, the gripper-to-separation map, the closing-axis signs (`SPAN` +1, `SROLL` −1, `PHI0` 0) and the render width 1.4 are fixed constants shared by all runs.
- `GRIP_OFF` (pinch-centre offset along the closing axis) is 0. Offsets of +9 and −9 mm gave −0.026 and −0.027 against −0.019, so they were not adopted.
- The recorded gripper value is only the jaw servo target. It never decides grasp success or picks a run.

## Results on /task/dev (official `score.py`)
| case | mean px error | if nothing moved |
|---|---|---|
| 1 | 68.7 | 67.9 |
| 2 | 76.9 | 76.2 |
| 3 | 74.7 | 72.2 |

Skill −0.019. Masks are identical with and without `--render`. About 12–17 s per case (limits 180 s / 600 s). Altered inputs (hand path shifted 3 cm with the gripper held open; a 150-frame clip) run and return the right shapes.

## What is wrong
- **The rope is never carried.** In dev case 1 the jaws squeeze the rope at t ≈ 7.5–8 s (3–10 contacts, about 0.4–0.5 N per side), with the rope centred across the jaws. When the hand then rises, the contacts end as the jaw bottoms pass the rope, and the rope stays on the table. Freezing the hand's horizontal position at the closing moment (removing the lateral move) does not change this, so the lateral move is not the cause. Why the pinch gives no vertical friction is not identified.
- **Tried without a lift:** friction 2–100, solref, pad shape and height, condim 6, a lighter rope, no self-collision, Euler vs implicitfast, dt 1 vs 2 ms, pinch offsets ±9 mm. At closing, the rope sits 8–11 mm from the recorded hand point along the closing axis in all three cases.
- **Dev skill is negative.** The rope moves a little, sometimes the wrong way (in case 3 its centroid ends about 30 mm from its start), so it is slightly worse than no motion.
- **Video gaps.** `camera.mp4` has no robot arm (only jaw-tip dots) and no occlusion. `novel.mp4` is a grey capsule render, not a calibrated second camera.
- **Guessed parameters.** Rope radius, density, stiffness, friction and jaw geometry are not measured. The jaws are symmetric about the hand point, but the real gripper's jaws look asymmetric, which may explain the offset.
