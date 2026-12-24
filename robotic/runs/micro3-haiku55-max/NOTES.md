# Door simulator: notes

**Files.** `sim.py` runs the model and writes `masks.npz`. With `--render` it also calls `render_out.py`, which writes `camera.mp4` and `novel.mp4`.

**How it works.**
- The door is a rigid panel (0.44 x 0.33 x 0.02 m) on one vertical MuJoCo hinge, with an open stop at 1.2 rad (the angle seen in the dev videos).
- The forces on the door are all computed by MuJoCo:
  - a torsion spring (k = 0.29 N m/rad) that opens it, with damping c = 0.028;
  - a friction latch (3 N m) that holds it shut. It is released when the button is pressed and re-engages when the door is back near closed and nearly still;
  - contact and friction with the hands.
- The button is a sprung plunger (slide joint, 20 N/m, 3 cm travel) on the control panel. The right hand depresses it; the latch releases when travel exceeds 1.2 cm.
- Each hand is a kinematic sphere (radius 0.114 m, mocap body) that follows its hand position in `robot.npz`. The robot frame maps to the door frame by a fitted rotation (-0.74 rad), offset and scale (1.07). The hands move the door only through contact and friction.
- The gripper signal is not used. Nothing is attached to a hand, and no path is corrected.
- Silhouette: the observed closed door (`mask_door.png`, the start state) is moved by the homography of the simulated front face, which is exact for a planar face. The render uses the same silhouette.
- Camera: pinhole with f = 465 px, about 0.8 m from the door at 35 degrees pitch, fitted to the dev masks.

**What was fitted (dev videos only).**
- Camera: closed and static-open frames. The door angle per frame was estimated from the dev truth for this step only.
- Physics: rotation, offset, scale, hand radius, spring, damping, latch friction, plunger threshold and offset. These came from a monotone random search on the mean XOR of silhouettes over the three dev cases.
- Robustness: the shipped set was fitted on each dev case both as recorded and with the right hand 1 cm less deep, so the press time does not depend on one exact reach. The button press is still the most fragile part (see below).
- The press point is the average right-hand position at frame 96 over the three dev cases.

**Results.**
- In-sample (all three dev cases, `score.py`): mean error 11.7 / 7.5 / 12.8 px against 35.1 / 38.9 / 40.6 px for a static door. Skill 0.72. Same with and without `--render`.
- Leave-one-out, same fitting procedure, one held-out case each (fit on the other two):

  | held out | skill | mean error px (static) |
  |---|---|---|
  | case 1 | 0.65 | 12.4 (35.1) |
  | case 2 | 0.79 | 8.3 (38.9) |
  | case 3 | 0.55 | 18.4 (40.6) |

  Aggregate about 0.66. The press point used for the plunger (average of the three dev videos) includes the held-out case, a small leak.
- An earlier fit on all three cases without the reach test scored 0.78 in-sample. It did not open the door when the reach was 1 cm shorter in two of three cases, so I did not ship it.

**What is wrong.**
- Timing is the main risk. The button is pressed by the hand's reach. With the right hand 1 cm less deep, the opening is 3 to 13 frames later; 2 cm less deep, it does not open in two of the three dev cases. A 1 to 2 cm longer reach opens it 3 to 16 frames earlier. Test videos with a different reach will be off.
- The hands are spheres standing in for palm and fingers. The robot-to-door placement and the hand radius are fitted, so contact geometry is approximate.
- The latch is a friction hold. A strong push from a hand can open a shut door without the button.
- The predicted door is not reduced where a hand hides it, so frames with occlusion are overestimated.
- The camera is fitted on three videos only.
- `camera.mp4` shows the first frame with the door region filled in, the door warped by the simulated motion, and the hands as dark discs at their modelled positions, not the real arms. `novel.mp4` is a schematic: plain background, box body, door panel, discs.
