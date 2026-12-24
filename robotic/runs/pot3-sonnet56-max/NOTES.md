# Toy-kitchen simulator: notes

`python sim.py IN OUT [--render]`: 4-6 s without and 15-20 s with `--render` (one CPU, 0.5 GB).

## How it works
1. **Start state** (`initial.py`): the pot's x, y, yaw are fitted to `mask_pot.png` (stove, counter or sink
   floor); the wood and blue colours in `first.png` help with yaw.
2. **Physics** (`physics.py`, MuJoCo, 1 ms steps): the pot is a free rigid body; the kitchen and floor are
   fixed shapes. The hand follows the positions in `robot.npz` through a stiff, force-limited controller
   (changes of orientation are applied directly); the two fingers are force-limited servos. Only contact,
   friction and gravity move the pot, in one run.
3. **Gripper command**: finger position from the recorded opening, minus 3 mm per finger when nearly closed
   (fading out between openings 0.3 and 1.2), because the recording shows where the fingers stopped while a
   closing gripper keeps pushing. Force is capped at 6 N; friction decides whether a grasp holds.
4. **Pictures** (`raster.py`, `video.py`): own rasteriser. `camera.mp4` is `first.png` mapped onto the
   kitchen with robot and pot painted out, plus the simulated meshes. `novel.mp4` shows the same meshes from
   higher up on the right.

## What was fitted, from the three dev videos
- Camera: the gripper's screws tracked through the videos, finger tips and pot outlines. Screw error
  0.23 px median, after allowing each frame its own time shift (about ±0.05 s). A new video's shifts are
  unknown, so only the mean lag (−27 ms) is used.
- Finger-tip offset, finger spacing per opening unit, pot shape, counter and stove heights, sink depth,
  kitchen outlines, colours, the robot's waiting pose (only to erase it from the background), and one
  lighting term (the pot is darker at the sink).
- Physics, tuned by hand on the dev masks, not measured: pot 0.1 kg with a low centre of mass; friction
  0.45 (pot on kitchen), 0.7 (finger pads), 0.05 (rounded finger ends); grip 6 N, arm 150 N.

## Result on dev (`score.py`)
Mean error 2.1 / 0.6 / 0.4 px (nothing moves: 50 / 69 / 26), skill 0.979. Everything was tuned on these
three videos, so expect worse on new ones.

## What is wrong
- **Video 1 is partly luck.** A finger hits the rim before the grasp. The real pot slides flat; the
  simulated one hops and tips for two frames, then lands near the real spot. With start-pose errors of about
  1 mm and 3° the grasp succeeds in only 5 of 13 runs (skill over the three videos then drops from 0.98 to
  about 0.65-0.75). Videos 2 and 3 stay near 1 px. Changing arm stiffness, finger position, contact
  softness, mass or friction did not make it reliable.
- No dev video ends in a failed grasp, so failures are untested against reality.
- The pot is a rigid polygon shell and the gripper is boxes and capsules.
- No joint angles are given: the arm above the wrist is a guess, drawn only, and cannot touch anything.
- Painted-out areas look too smooth, the robot casts no shadow, lighting is approximate, and `novel.mp4`
  has flat colours and nothing beyond the kitchen.
