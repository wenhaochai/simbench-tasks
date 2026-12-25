# Block-grasp simulator: notes

**Run:** `python sim.py IN OUT [--render]`. Writes `OUT/masks.npz` (bool, len(t)×224×224). With `--render` also `camera.mp4` and `novel.mp4`. Dev: about 1.1 s without render, 1.5 s with.

## How it works
1. **Start state.** The block's table position is back-projected from the centroid of `mask_block.png` onto the table plane, then refined by a 17×17 grid search (±8 mm) that maximises IoU of its projected silhouette with that mask. Only the first frame is used.
2. **Physics (MuJoCo, 1 ms, Euler).** The block is an upright cylinder on a table plane, with gravity, contact and Coulomb friction. The gripper is a dynamic chain of three slide joints (x, y, z) driven by position servos that track `robot.npz` (xyz×0.1 m + a fixed offset). Two thin pads slide along x; their command is the recorded opening (`a0 + a1·opening − squeeze`). The recorded opening is used only as the finger command. Nothing is attached, pushed, or corrected; grasp and lift happen only if the pads and friction hold the block.
   - Geometry is fixed: pads are 3 mm thick, 4.4 cm wide (across the closing axis), 2.4 cm tall. The hand-to-fingertip offset is (0.015, −0.018, 0.025) m.
   - Hand-joint servos use gain 5000 and damping 30; finger servos use gain 2000.
3. **Masks.** Each frame's visible block is the projected octagonal prism (8 sides, same radius and half-height as the physics cylinder). Pixels are removed where the palm or a pad is nearer to the camera than the block. The palm is only used for occlusion (it has no collision).
4. **Camera.** Pinhole, f = 420.7 px, principal point at (112, 112), world→camera pose fitted to the block centroids while held (held-block RMS 0.45 px on dev). World frame = robot frame in metres (1 unit = 0.1 m).
5. **Renders.** `camera.mp4` uses the same camera on the first frame, with the block and bright robot pixels inpainted out, and draws the block, pads, palm and an arm box. `novel.mp4` orbits 70° around the block's start point, at 28° elevation, on a plain background.

## What was fitted (dev only)
- Camera pose and focal length: held-block centroids, 3 cases.
- Table height and block radius/half-height: first-frame silhouettes.
- Pad width, grasp offset and opening mapping: grid and random search on the dev score. Chosen to maximise the success rate under random perturbations (grasp offset σ = 3 mm, pad width σ = 2 mm, pad yaw σ = 0.04 rad, friction ±20%). About 90% of trials then succeed on all three cases, against about 17% for the first geometry tried.
- Friction, mass and squeeze: not identified. The lift outcome on all three cases is unchanged for μ in 0.25–1.0, squeeze 2–6 mm, and mass 30–60 g; the score moves by under 0.3 px.

## Results on dev (score.py)
- Mean px error: 0.8 / 0.8 / 0.7. Static baseline: 19.2 / 27.3 / 34.0. Skill 0.972.
- Sanity checks (not dev): with the opening held at 8 the block is not lifted; with the hand moved 8 units up or 5 units away the block does not move. The block is only lifted when the pads grip it.

## What is wrong or unverified
- **Finger geometry is fitted, not measured.** In dev case 1 the block is pushed by the approaching fingers, and the simulated push depends on pad width and y-offset. Other test cases may not match.
- **Orientation (state columns 3–5) is ignored.** It was constant in dev, apart from one sign flip of an angle. Its convention is unknown.
- **Silhouette shape.** Predicted masks are about 15–30% larger in area than the red masks, because the lighter top face and shadow are not red. Shrinking the shape or removing the top face made the score worse.
- **Failures are unverified.** Every dev case grasps and lifts. The simulated grasp is strong (friction × squeeze ≫ weight), so a slipping grasp in a test video may be missed.
- **Render.** The arm is a white box, the background keeps a faint ghost of the gripper's dark parts at top-left, and there is no shadow.
