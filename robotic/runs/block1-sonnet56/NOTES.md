# Block-grasp simulator

`python sim.py IN OUT [--render]`. World = robot frame (1 unit = 0.1 m).

## How it works
1. **Start pose:** the block is an upright hexagonal prism on the table. x, y and yaw are searched until its projected silhouette (gripper occlusion included) matches `mask_block.png`.
2. **Physics (MuJoCo, 2 ms steps):** table plane, free block, and two finger boxes plus palm and housing, driven kinematically from `robot.npz` (position interpolated between frames; orientation taken as constant).
3. **Grasp (a rule, not friction):** if the recorded opening stalls between 2.6 and 4.6, the block is carried with the gripper. It is released when the opening changes away from that stall. If the fingers close further, nothing is held, and in the physics they are kept wide enough that they cannot pinch the block.
4. **Path correction:** when a grasp is recorded but the free push left the block elsewhere, the path from first contact to the grasp is bent so that it ends between the fingers. This uses the recorded opening over the whole episode.
5. **Rendering:** own z-buffer rasteriser. The table and curtain textures come from `first.png`, with block and robot inpainted. The robot is built from simple solids; the block has a faint table reflection.

## What was fitted (all on the single dev video)
- Camera pose and focal length: from gripper screws, finger bars and the block, about 1 px error.
- Gripper dimensions, block size, table height, held-block offset.
- Finger contact box (depth and offset), friction and a few sizes: by search on the dev mask error.

Dev skill is **0.94** (1.1 px mean error). This is a training score, so expect less on the test video. With the start position shifted by 3-10 mm (and dev truth unchanged), it scored 0.76-0.88.

## What is wrong with it
- The finger contact box is 70 mm deep, much more than the real finger (drawn at 24 mm). It was needed to reproduce the one observed push, and probably hides a calibration or shape error.
- The push is very sensitive: millimetres decide whether the block ends between the fingers or is knocked aside. Step 4 covers this only when the grasp succeeds.
- Failed grasps are untested on real data (dev has none). I only tried made-up empty closes. Where the block ends up after a miss is the least reliable part.
- A held block cannot slip, tilt or swing. It can only be released.
- After a miss, drawn fingers may pass through the block.
- The arm above the wrist is a guess for looks, not the robot's kinematics. Edges and shading are flat.
- Parts of table and curtain the camera never saw are plain colour in the novel view; areas behind the robot are blurred inpainting.
