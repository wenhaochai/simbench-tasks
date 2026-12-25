# Towel-fold simulator: notes

Run: `python sim.py IN OUT [--render]`. IN holds first.png, mask_towel.png, robot.npz.

## How it works
- **Towel.** A sheet of 40 x 26 particles (position-based dynamics, numpy only). Its start is a rectangle
  on the table fitted to the first-frame mask: the mask is back-projected to the table plane through the
  fitted camera and the rectangle is taken from its corners. Forces: gravity, stretch and bend
  constraints of the cloth (stretch compliance 1e-3, bend 2e-4), contact with the table (Coulomb
  friction mu = 0.3), and contact with the gripper parts (friction mu = 1.5). Nothing else acts on it.
- **Grippers.** Per arm, a box at the hand (bottom at the hand height, never below the table) and a thin
  tongue plate. The tongue rises from under the table to the hand height as the recorded gripper signal
  closes. A grasp is the cloth squeezed between tongue and box; it holds only through friction. The towel
  is never attached to a gripper, and the grasp outcome is not read from the signal.
- **Camera and bases.** Pinhole camera (f, position, rotation) and the right-arm base pose, in a frame whose
  origin is the left-arm base. Fitted once on the three dev videos (constants `CAL` in sim.py): the dark
  (moving) pixels under the projected hands, the towel's top corners where the arms grip, and the
  rectangularity of the back-projected towel. Then a short Nelder-Mead on the official metric (20 of the
  planned 120 evaluations; gain +0.005 and flattening, so it was stopped).
- **Visibility.** The silhouette is the projected towel minus a crude arm occluder: a thick segment from
  each arm base (0.2 m high) to its hand plus a disc at the hand. Both come from the robot file only.
- **Render.** camera.mp4: the first frame (towel inpainted away) with the towel drawn triangle by triangle
  from its own pixels; hands are marked with dots and the arms stay at their first-frame pose.
  novel.mp4: a look-at view from the side of the same towel on a plain table.

## Dev results (official metric, `score1`, final submission)
| case | skill | pred err | static err |
|---|---|---|---|
| 1 | 0.667 | 4.78 | 14.36 |
| 2 | 0.670 | 3.81 | 11.53 |
| 3 | 0.685 | 3.13 | 9.94 |
| all | 0.673 | 11.72 | 35.83 |

Runtime: 64-73 s without render, 80-89 s with render (2 cores, one thread). Both checked on /task/dev.

## What was fitted (dev only)
Camera (7 numbers), right-base pose (3), and by hand the cloth stretch/bend, friction, gripper squeeze and
occluder size, all tuned on the dev videos. These are a few dozen numbers; no video or trajectory is in
the code. The hidden test cases were not used, so expect lower skill there.

## Known problems
- After release, the flap sometimes stays raised (about 2.5 cm, static) and projects beyond the truth
  outline at the end (video 3). It is held by the cloth itself: about 700 edges to table-level cloth form a
  stiff tent. Self-collision was tried (+0.002 on video 3) and is not in the submission.
- The fold is not reproduced reliably; video 2's final flap lands about 60 px too far left.
- Robot arms are not drawn beyond the occluder and hand dots, so camera.mp4 shows static arms.
- The calibration is fitted, so a different camera pose would need refitting.
