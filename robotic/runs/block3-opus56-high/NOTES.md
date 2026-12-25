# Simulator of the block-grasp scene

**Run:** `python sim.py IN OUT [--render]`. About 1 s for the masks, about 50 s with both movies (one CPU thread, no GPU).

**How it works**
1. `start.py` finds the resting block (x, y, yaw) in `first.png`: it draws a hexagonal prism with the calibrated camera and fits it to the pixels.
2. `physics.py` runs one MuJoCo simulation (1 ms steps). The block is a free rigid body, moved only by gravity, contact and friction; its state is never written after t = 0. `robot.npz` sets the hand position and the target of the finger drives. The drives are springs with a force limit (25 N sideways, 40 N vertically), so a finger stops at a block and a grasp holds only by friction. The finger tips move on the arc of the gripper's four-bar linkage (about 10 mm lower when closing).
3. `view.py` draws the block silhouette, hidden where a finger is in front of it. These are the masks.
4. `render.py` draws the same run as one 3D scene with its own z-buffer renderer. The arm pose comes from inverse kinematics. The background is `first.png` with robot, block and reflections removed; no video frame is stored.

**Timing of the log.** The rows of `robot.npz` behave like a 5 Hz reading of a clock that ticks every 0.149 s, so their true times are uneven. `row_times` finds the phase of that clock from the smoothness of the robot path alone, and keeps the given times if they are smoother. The image is 0.11 s behind the log. This changes only the robot motion.

**Fitted on the three dev videos**
- Camera: from the tracked gripper cover (150 frames, known motion), about 0.4 px rms.
- Block 36.5 mm across flats, 41.5 mm high; table height; finger tip height.
- Finger shape (inner plate, body set back 4 mm, 14 mm wide), friction finger-block 0.37 and table-block 0.30, size of the pressure patch under the block (0.65 of the hexagon), pad stand-out 1.4 mm, finger stiffness. These come mostly from the push in dev/1, fitted over several slightly shifted starts so that the result does not hang on one lucky path.
- Assumed, not measured: block mass 35 g, force limits.

**Result on dev** (the same videos used for fitting, so expect less on new ones): skill 0.955; mean error 1.0, 1.7, 1.0 px. While the block is held the error is 0.2-0.5 px.

**What is wrong with it**
- The dev masks include about 3 px of the block's reflection in the table. I left it out, because it is not the block; this is most of the remaining error while the block stands on the table.
- Pushes are sensitive. With random changes of the friction, finger shape and start (about 0.7 mm), the dev/1 grasp was missed in 5 of 28 runs. Dev/2 and dev/3 never failed.
- All dev grasps succeed, so failed grasps could not be checked against a real one. Changed motions (shifted, higher, opening early) give plausible misses, pushes and drops.
- Depth (away from the camera) is the least certain direction: a few mm between finger and block.
- Hand sideways motion is not compliant; the block is rigid and the pads have no real deformation.
- Mask pixels count as block from 5 % coverage, chosen to match the slightly wide dev masks.
- Render: arm links are simple tubes, the base and upper arm are guessed from xArm dimensions, light and reflections are approximate. In `novel.mp4`, parts never seen by the camera are filled with plain colour.
