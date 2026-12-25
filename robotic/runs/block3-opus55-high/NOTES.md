# Simulator notes

**How it works.** `sim.py` fits the block's start pose, runs one MuJoCo simulation and writes the masks. `render.py` (only with `--render`) ray casts the same state with no OpenGL.

- **Units.** `robot.npz` is xArm-style. Position is mm/100 (1 unit = 0.1 m). Orientation is deg/100: roll 180°, yaw 90°, constant, so the gripper points down. The opening is about the finger gap in cm. The world is the robot frame plus a constant shift. Physics runs in metres.
- **Robot.** A 5 kg hand on slide and ball joints, with `gravcomp`. Every 1 ms step its `qpos`/`qvel` are set from a PCHIP/slerp spline of the record, with a 45 ms video lag. Mocap bodies would give friction zero velocity.
  - Two pads on slide joints, coupled by an equality constraint, are driven to `opening/100` m by a position servo capped at 20 N.
  - The opening is only a finger command: nothing decides success.
  - Hand body, palm and pads are collision boxes.
- **Block.** A free octagonal prism mesh, 40 g. Friction is 0.5 with the table and 0.6 with the pads. It is held only by contact friction. The start pose (x, y, yaw on the table) is fitted to `mask_block.png`, reflection included. If it overlaps the start gripper, it is pushed clear.
- **Masks.** Pinhole camera plus k1. Pixel rays hit the block and the gripper boxes; the block shows where it is nearer.
  - While the block rests upright on the table, `mask_block.png` is the look, moved with the simulated pose by an affine map from projected keypoints.
  - Otherwise: the model silhouette plus a mirrored reflection slab that fades on lift.
  - A block fully hidden by the model gripper falls back to its unoccluded silhouette.
- **Render.** The robot and block are inpainted out of `first.png`. The simulated block, gripper, schematic 2-link arm and soft shadows are drawn on top. `novel.mp4` uses a front-left camera, with the table and curtain textured from the cleaned first frame.

**What was fitted (dev videos).**
- **Camera:** pose, focal length, k1, from gripper template tracking (0.64 px RMS) plus block silhouettes.
- **Block and table:** 3.5 cm across flats, 4.34 cm tall, plus table height and reflection size, from silhouettes of resting and held frames.
- **Gripper:** closing centre and opening scale from the finger lines.
- **Hand-tuned:**
  - The pad front edge and the frictions are set by the push in dev video 1. The block slides along the right finger front, and the sim tracks the measured path within about 0.05 units.
  - The palm depth was set so the block top stays visible.
- **Dev skill 0.977** (0.7 / 0.7 / 0.5 px).

**What is wrong.**
- All dev grasps succeed, so failures are untested. Pushes are sensitive: a few mm of pad edge or friction can flip the outcome.
- Pad back edge, hand and palm shape, grip force and friction are guesses. No slip was ever observed.
- The block's yaw is poorly observed.
- Held block: about 1 px vertical bias in videos 1 and 2.
- The rendered arm is schematic. Shadows and reflections are rough. Inpainting leaves faint ghosts.
