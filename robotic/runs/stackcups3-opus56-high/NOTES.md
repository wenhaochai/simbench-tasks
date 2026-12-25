# Cup stacking simulator

**How it works.** `sim.py` does one forward run:
1. `start.py` finds the three standing cups: it tries all placements of three model cups on the table against `mask_cups.png`, then refines the best ones on the mask outline (least squares).
2. `physics.py` runs MuJoCo (2 ms steps). The arm and the two fingers are kinematic: their joints follow `robot.npz` (interpolated), and nothing else is moved. Each cup is a free rigid body (10 g): a hollow cone of 20 wall panels, a rim and a closed end. Gravity, contact and friction are the only things that act on it. The fingers hold it with a grid of soft friction contacts on each pad; the softness stands for the thin wall that gives under the grip. There is no weld, no attachment, no test for a successful grasp, no choice between runs and no correction of the path.
3. `scene.py` draws the cups and the arm with a z-buffer (`raster.py`, numpy only, no GPU/GL) through the calibrated camera; the cup pixels not hidden by the arm are the mask.
4. `render.py` (with `--render`) draws both videos from the same run. The background is the given `first.png` with the cups painted out by cloth texture taken from the same picture. No image from the dev videos is stored. For `novel.mp4` that picture is laid on the table plane and continued with cloth and tiles.

**What was fitted on the three dev videos** (`params.json`, `robotmodel.py`):
- Camera pose, focal length and lens term, together with small joint zero offsets of the arm (up to 1.7 deg), from two screws on the hand, the finger edges and the cup outlines.
- Cup: 90 mm rim, 61 mm closed end, 108 mm high; table height.
- Outline of the arm, gripper, wrist camera and its cable, from the arm silhouette; colours by eye and by sampling.
- Contact: pad friction 1.1, table friction 0.47, finger side friction 0.15, contact time constant 11 ms, fingertip length and width. Chosen in the middle of a flat region and checked with disturbed inputs (start 1.5 mm, joints 0.25 deg): all three cups stacked in 18 of 18 runs.

**Result on dev.** Skill 0.964 (mean error 2.0-2.6 px against 63-65 px if nothing moves); all nine cups are gripped, carried and placed. These videos were also used for fitting, so expect somewhat less on new ones. With altered motion the outcome changes as it should: a gripper that never closes lifts nothing, one that opens in mid carry drops the cup.

**What is wrong with it.**
- The cups do not bend visibly: the wall is rigid and the give is in the contact, so pads sink a few mm into the cup. The grip is too stiff: roughly 200 N where a real cup would see some ten newtons. Softer pads let the cup shift in the hand and fitted the videos less well.
- Placed cups end 1-5 mm from the real ones. Small pushes of neighbour cups while the fingers close or open are the least certain part. If the table friction is far off (0.3 or 0.9), some runs shove or tip a cup, and the stack can then fail.
- In fast swings the hand is up to about 10 px off the video, because of calibration, arm flex and timing of the recording.
- The arm is built from simple solids. The cable is a drawn curve that follows the hand; it hides cup pixels but has no physics. Shoulder and foot, which the camera hardly sees, are guesses that show only in `novel.mp4`.
- Light is a simple model: soft shadows, no light through the cup wall, no change of camera exposure.
