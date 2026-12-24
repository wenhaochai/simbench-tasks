# Mug-on-tree simulator

## How it works
- **Start state** (`scene.py`): the mug's x, y and yaw (upright on the table) are fitted to `mask_mug.png`. The tree's x, y and yaw are fitted to the wood-coloured pixels of `first.png`.
- **Physics** (`physics.py`, MuJoCo, 1 ms steps, one continuous run): the mug is a free body built from 36 wall pieces, a bottom and a boxed D-handle. The tree (base, post, four branches) and the table are static.
- **Robot**: only the hand (body and two finger bases) is set from the recorded pose and velocity. Each finger is a slide with a position servo toward the recorded opening, limited to 25 N. The mug is held only by contact and friction (including torsional friction). Nothing is attached, corrected or switched based on the gripper reading. The arm links are drawn but do not collide.
- **Output** (`raster.py`, `video.py`): a small z-buffer renderer, no OpenGL. `camera.mp4` draws the robot and mug over the first frame (mug painted out, tree pixels kept). `novel.mp4` is fully rendered, with the table textured from the first frame.

## What was fitted (on the three dev videos)
- Camera pose and focal length, from points on the robot and mug outlines.
- Table height, mug size, finger length and offset.
- Time offset: video frame k shows robot row k−1.7.
- Tree shape, from two tree positions in the first frames.
- **One branch** (the one the mug goes on): one view fixes its depth poorly, and with the image-only values the mug missed it in all three runs. Its height, direction, slope and length in the simulation were searched so that the hang succeeds. It sits about 2 cm lower than the image-only estimate, which is still used to locate the tree.
- Mass (90 g), friction and grip force are chosen by hand and were not identified.

## Results on dev
Mean error 2.5 / 3.8 / 3.0 px, skill **0.94** (run time about 10 s, about 30 s with `--render`). All three grasp, carry and hang. Changing friction, mass, grip force, time step or finger length one at a time kept skill at 0.93–0.94. So did small shifts of the mug's start pose (tested with slightly different branch values).

## What is wrong with it
- **0.94 is a training score.** The camera, geometry and branch were fitted to these same videos, so expect less on new ones. The hang is the fragile part: many nearby branch settings fail in one or more runs, and a failed hang costs most of that video's score.
- The tree is assumed to keep its shape and roughly its orientation, and to stand on the same mat. The mug must start upright. Only the branch used in dev was tested.
- The wood detection is colour-based. Under different light it falls back to a default tree position.
- Mug-table and mug-tree friction are not independent: MuJoCo takes the larger of the two geoms' values, so lowering the tree's alone has no effect.
- The soft fin-ray fingers are rigid boxes.
- The rendered robot is simplified (no cables, plain shapes). Painting out the mug and re-texturing the second view leave some blur, and there are no real reflections or lighting.
