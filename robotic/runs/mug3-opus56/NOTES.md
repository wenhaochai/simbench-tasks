# Mug-tree simulator

**Run:** `python sim.py IN OUT [--render]` (about 6 s; about 1-2 min with `--render`). MuJoCo for physics, own numpy rasteriser for all images (no GPU).

**How it works**
1. `start.py` fits the start state to `first.png` / `mask_mug.png`: mug (x, y, yaw, upright on the mat) and tree (x, y, yaw) by silhouette least squares.
2. `sim.py` makes one forward run at 0.5 ms. The recorded joints move the UR5 chain. Each finger is a sliding body pulled to the recorded opening by a spring-damper with a force limit (stands in for the soft finger). The mug is a free rigid body (24 wall boxes, floor, 7 handle boxes) that feels only gravity, contact and friction with fingers, gripper, mat and tree. Nothing attaches, steers or corrects it, no outcome is tested, and there is one run only.
3. The poses at the video times are projected with the fitted camera. In the masks, gripper, arm and trunk hide the mug; the handle opening and thin branches in front of it count as mug, because the given masks do this.
4. `camera.mp4` draws robot, mug and shadows into the first photo (mug and arm removed from it), with the depth of the tree model. `novel.mp4` is fully drawn, from the other side of the arm.

**Fitted on the three dev videos**
- Camera pose and focal length (377.5 px), and the video delay (1.86 frames behind the robot log), from point tracks on the gripper.
- Mug size, tree shape (two placements) and mat height, from silhouettes. Handle and gripper shapes were measured by hand in the images.
- Finger contact line in the hand frame: 8.5 mm / -9 mm offset and 0.06 rad lean, from how the held mug sits. Gripper log delay (1 frame), contact width and friction were chosen for low error and for hanging with disturbed start states.
- Guessed, not measured: mug mass 0.1 kg, finger stiffness and damping, mat friction.

**Results on dev** (these videos were also used for fitting, so expect worse on new ones): skill about 0.98, mean error about 1 px per video. With start-state noise (3 mm, 1-3 deg; 18 runs, one of each three without noise) the mug hung in all runs, skill 0.97.

**What is wrong with it**
- Fingers are rigid with a spring at the base. The real ones bend around the wall; the constant lean and offset stand in for that, also when the gripper is open, where it is less right.
- The final tilt and swing on the branch depend on friction and are off by a few degrees or pixels. The mug can sit differently on the branch than in reality.
- The tree is fixed to the table and cannot tip or slide. The mug is rigid.
- The two topmost branches are partly guessed (outside the image). Cables are drawn stiff, and the arm shape is simplified.
- Shadows in `camera.mp4` are approximate; the first photo keeps its own shadows, and a faint patch remains where the mug stood.
- If no tree is found in the first frame, its usual place is used.
