# Mug-on-a-tree simulator

## How it works (`sim.py`)
1. **Start state** (`perception.py`): table pose (x, y, yaw) of the mug tree, from wood colour and edges, and of
   the mug, from a silhouette fit to `mask_mug.png`. Only the first frame is used.
2. **One physics run** (`physics.py`, MuJoCo, 1 ms): the recorded joints (UR5 forward kinematics) place the hand;
   the recorded opening is the target of a force-limited servo on the two fingers. The mug is a free body (32 wall
   boxes, floor disc, handle boxes). The tree is static; each peg is an elastic stick on two hinges.
   The mug's pose is set once, at the start. After that only contact, friction and gravity move it.
3. **Masks** (`render.py`): own z-buffer through the calibrated camera; gripper and tree trunk occlude the mug.
4. **Videos** (`video.py`): robot, mug and pegs drawn in 3D over the first frame (mug and arm painted out). The
   novel view is all 3D, with the table textured from the first frame and extended where the frame shows nothing.

## What was fitted, offline, on the three dev videos
- Camera pose and lens from hand-marked points on the gripper (0.3 px); video lags the robot log by 0.2 s.
- Shapes of mug, mug tree and gripper from the images.
- By random search (CEM) on the mask error, also with perturbed start poses: table height (7 mm in the robot
  frame; one camera cannot see it), friction of fingers (0.84) and tree (0.17), grip force (10 N), torsional
  friction, peg stiffness (2.9 Nm/rad) and radius (4 mm), finger offset (2, -1 mm), mug wall thickness for
  contact, and the **collision shape of the handle** (`meshes.MUG_CONTACT`), which is a few mm longer, higher and
  thinner than the visible one (used for detection and drawing).
- At run time nothing is fitted except the two start poses. Mass (80 g) is assumed; it hardly matters.

## Results on dev (one CPU)
Skill 0.983; mean error 0.9 / 0.8 / 0.7 px ("nothing moved": 54 / 41 / 51). About 30 s per video, 140 s with
`--render`.

## What is wrong with it
- **Expect less on new videos.** 14 parameters were tuned on the same three videos they are scored on.
- **Hanging is a close fit.** The peg passes the handle's top bar with millimetres to spare. With random errors of
  about 2 mm and 2 degrees in the start poses and peg, the mug missed the peg in 2-4 % of trials; with twice those
  errors in 17-46 %. A miss ruins the rest of that video.
- Friction on the tree and the handle's collision shape are values that make the model behave, not measurements.
- The real fin-ray fingers bend around the mug; here they are rigid.
- After release the real mug drops and swings a little sooner than the simulated one (up to ~7 px for a few
  frames). Video and robot log also jitter against each other by about 0.05 s.
- It knows this scene only: this camera, this mug and tree, a UR5 with this gripper. The tree is found by colour.
- Videos: flat shading, arm made of cylinders, mug opaque (the real one is translucent). The background is the
  first frame, so real shadows and reflections differ. The novel view's far surroundings are invented.
