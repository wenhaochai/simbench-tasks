# Rope pick-and-place simulator — notes

## How it works
- **Initial rope.** The rope centreline is found as a geodesic (Dijkstra) path over the first-frame mask between its two farthest endpoints, smoothed, back-projected onto the table plane (z = rope radius) with the fixed camera model, and resampled to chain nodes.
- **Physics.** MuJoCo model: the rope is a chain of capsules (radius 3 mm, segment 8 mm, 0.012 kg/m) with ball joints, falling onto the table under gravity. The gripper hand is a dynamic body with slide joints (x, y, z) and a hinge (yaw), each driven by a position actuator toward the hand path taken from `robot.npz`. Two jaw plates are slide joints on the hand, also position-actuated, with a force limit. The jaws close radially, perpendicular to the rope. The grasp is purely frictional; nothing is attached or moved by rule. The recorded gripper value only sets the jaw target (`jaw_centre = JAW_G0 + JAW_G1 * max(gv - SQUEEZE, 0)`); it is not used to decide success.
- **Masks.** Each frame, rope capsules are projected through the camera model and rasterised with `cv2.line` at width 2·r·f/Z, giving the `rope` boolean mask.
- **Render (`--render`).** `camera.mp4` uses the first frame with the rope inpainted out as background, the rope drawn in its colour, and the jaws in light grey. `novel.mp4` uses a synthetic grey scene from a different viewpoint with a schematic stick arm, the jaws and the rope.

## What was fitted (and how)
- **Camera** (rotation, translation, focal length, principal point): fitted to green gripper-pad and fingertip points in the dev videos. The fit has residuals of about 17 px on pads.
- **Hand xy affine** (`HAND_AFFINE`): fitted to six grasp-contact labels (rms ≈ 6 mm on labels).
- **Grasp / friction**: `SQUEEZE = 8`, `MU_JAW = 1.5`, `MU_ROPE = MU_TABLE = 0.6`, chosen by sweeping the dev videos. Grasp only worked for `SQUEEZE` in roughly 7–9.
- Translation offsets added to `HAND_AFFINE` (grid ±3 cm) were tried and all reduced skill, so they were not adopted.

## Dev results (`python sim.py` then `score.py`)
| case | error (px) | if nothing moves | 
|---|---|---|
| 1 | 63.9 | 67.9 |
| 2 | 45.5 | 76.2 |
| 3 | 73.1 | 72.2 |

Overall skill 0.162. Runtime about 6–7 s per case, with or without `--render`. Output masks are (T, 480, 640) bool.

## What is wrong
- **Calibration offset of 1–3 cm.** The simulated rope sits beside the jaws rather than between them when the grasp begins. This is the main cause of failure.
- **Grasp works only on dev video 2.** On videos 1 and 3 the jaws never lift the rope, so error is about the same as static.
- **Fragile grasp.** Small changes in squeeze, friction or jaw gain break the grasp.
- **No occlusion** by the arm, and **no bead** (the black bead is treated as rope).
- **No bending-stiffness tuning** of the rope; it is a free chain.
- **Arm drawing.** `camera.mp4` shows only the jaws, not the arm; the schematic arm appears only in `novel.mp4`.
- Bead pixels were checked as possible extra calibration points, but dark-pixel detection inside the rope region is too noisy to use.
