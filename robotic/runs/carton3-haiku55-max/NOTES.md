# Box simulator: notes

**Status: runs on dev and on altered inputs, but the box does not move in the submitted configuration. The only gain is the hand's occlusion of the box. On dev, skill is +0.064 with the occluder fitted to the same dev data, so expect less on the test. The grasp, lift, turn and drop are not reproduced.**

## What the code does (`sim.py`)
1. **Camera** (fixed constants, pinhole, f = 600 px, principal point (320, 240), pose in the arm base frame). Fitted once on dev: 8 wrist-housing image positions against the recorded flange positions (7 within 8 px, one at about 20 px; two readings were rejected as misreadings), plus the three first-frame box silhouettes, with the table at z = 0.
2. **Start state**: `fit_start_pose` puts the box on the table (box size 0.20 x 0.15 x 0.12 m, the fitted silhouette gave a less plausible 0.18 x 0.09 x 0.19 m) at the (x, y, yaw) whose silhouette best matches `mask_box.png` (Powell, 6 yaw starts). The fitted silhouettes have IoU about 0.85 against the input.
3. **Physics** (MuJoCo): a free box with gravity, table contact and friction (mu 0.8, mass 0.2 kg). The hand is 14 kinematic capsules (palm and 3 links per finger, thumb included), placed from `hand`/`hand_rot` (palm 0.14 m along the flange z-axis) and the finger joints. Hand-box contact is controlled by `CONTACT`. It is **off** in the submission (see below).
4. **Masks**: the observed first-frame silhouette is moved by the homography between the simulated box corners at frame 0 and frame t (identity while the box is still), and then the pixels inside the hand's silhouette are removed. The hand silhouette is the convex hull of the palm corners and capsule end points, dilated by 3 px, with its four geometry numbers fitted on dev.
5. `--render`: `camera.mp4` is the first frame, with the box replaced by the simulated silhouette and a rough hand drawn from the capsules (the robot in the background is still the frame-0 pose). `novel.mp4` is the scene turned 35 degrees about the vertical axis through the workspace. Any failure falls back to the static first-frame silhouette.

## Dev results (`score.py`, submitted configuration)
| case | error px | static px |
|---|---|---|
| 1 | 28.5 | 26.9 |
| 2 | 16.8 | 21.7 |
| 3 | 28.0 | 27.3 |

Skill 0.064. Cases 1 and 3 are slightly worse than static; the whole gain is in case 2. The occluder geometry was fitted on these three cases, so this number is in-sample.

Runtime: 2 to 5 s per case, with or without `--render`.

## Why contact is off
- With contact on, the hand pushes the box sideways at table height, and the real box is lifted. Skill with contact on is -0.006 (case errors 29.5, 19.0, 29.7). Friction 0.3 is worse (-0.20); mass 1.0 kg changes nothing.
- I tried 24 combinations of finger extension axis, flexion plane and flexion sign on dev. None lifts the box; most leave it untouched. The palm offset, link lengths and radius were also tried by a small search. The best settings were within noise of zero.
- Calibration does not agree with the grasp geometry. The table height, box height and finger reach disagree; flange-only and joint fits put the table between -0.14 m and 0 m. A 10 cm error decides whether the fingers touch the box at all.
- The hand model is a guess. I did not have the LEAP or xArm models, and the fingers' flexion direction is not verified.

## Rule check
The box moves only in MuJoCo through contact, gravity and the table. Nothing is attached to the hand, no path is corrected, and the recorded gripper opening is not used. In the submitted configuration the robot never touches the box, so the box stays still; changing the robot motion changes the box only through the occlusion.

## Next steps
Get the LEAP hand geometry (or fit finger link positions from the video), fit the table and box heights jointly with the grasp contact, and check that the box is lifted when the fingers close. Then set `CONTACT = True` and compare.
