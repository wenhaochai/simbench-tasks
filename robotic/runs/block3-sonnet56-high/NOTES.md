# Block-grasp simulator

## How it works
1. **Start state** (`vision.fit_start`): block (x, y, yaw), standing on the table, fitted so that its rendered
   outline and top face match the first frame. Nothing else is read from the video.
2. **Physics** (`physics.py`, MuJoCo, 1 ms steps): the block is a free hexagonal prism under gravity and frictional
   contact with the table, two finger pads and the gripper body. The hand is kinematic, following the recording;
   the fingers are force-limited servos (6 N) toward the recorded opening, pressed 1.9 mm further in so a grip has force.
   Nothing attaches, moves or corrects the block.
3. **Masks** (`vision.MaskModel`): ray-cast visible pixels of the simulated block, gripper occluding. The true masks
   are a colour threshold that, for a block on the table, misses part of the lit top face and includes its reflection.
   Both differences are measured on frame 0 and drawn moved along with the simulated block (appearance only).
4. **Videos** (`render.py`): own ray caster. Background is the first frame with robot and block painted out; robot
   model (xArm-like), shadows and table glare on top; `novel.mp4` puts the same scene into another camera.

## What was fitted (dev videos only)
- Camera (pinhole, f = 430 px): 6 screws on the gripper tracked in 150 frames, plus the finger tips.
- Timing: frame i shows 0.32·row(i-1) + 0.51·row(i) + 0.17·row(i+1) of the recording (cut screw error 0.75 → 0.62 px).
- Table height, block size (37.6 mm across flats, 42.5 mm high), pad gap and tip height: silhouettes and pad edges.
- Camera depth against the tool point, pad depth (34 mm), friction (table 0.55, pads 0.34): from the push in video 1,
  chosen so the dev runs also succeed when the start pose is perturbed (±2 mm, ±7°).

## Dev result
`score.py`: skill 0.98 (mean error 0.7 / 0.4 / 0.4 px). These videos were used for fitting, so expect worse on new ones.

## What is wrong or uncertain
- **No failed grasp was available.** All three dev grasps succeed. Misses, knocks and slips follow from the contact
  model but are unvalidated; a near-miss that hinges on a few mm may come out the other way.
- **The push is sensitive.** In video 1 the finger front slides along the block; small changes in pad depth or
  friction can leave the block behind (about 20 px error). The gripper never rotates and the block is seen from one
  side, so depth offset and finger shape are the weakest constants. Pads are plain boxes; block mass (30 g) is a guess.
- Frames at lift-off are 1–2 px off: the recorded heights step unevenly.
- The colour-threshold correction assumes dev-like lighting and fades out when the block tips or leaves the table.
- Rendering: the arm's joints are approximate (only the tool pose is recorded), shadows and reflections are cosmetic,
  areas the robot hid in frame 0 are painted in, and in `novel.mp4` the scene beyond the recorded view is plain.
