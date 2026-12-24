# Pot simulator: how it works, what was fitted, what is wrong

Run: `python sim.py IN OUT [--render]` (MuJoCo, one thread; about 0.5 s per dev case, 0.7 s with `--render`).
Units: robot frame, 1 unit = 0.1 m.

## How it works
- **Scene.** A rigid cylinder pot (r 5.6 cm, h 5.8 cm, 0.4 kg assumed, friction 1.0) on a counter plane at
  z 1.11, with a sink made of boxes: basin floor at 0.35 units, walls, and a near rim at y = 1.5.
- **Start.** The pot's (x, y) is the first-frame mask centroid back-projected through the camera onto the rest
  height (z = 1.40). Nothing from the future robot motion is used.
- **Gripper.** The hand is a dynamic body driven by PD position servos to the recorded (x, y, z) (kp 3000,
  6000 on z, kv 50). Two finger plates sit on slide joints along the robot x axis, driven by servos (kp 2e4).
  Their half-gap is the pot radius minus 2 mm when closed and plus 5 mm when open, interpolated from the recorded
  opening. The opening only sets the finger servo targets. Whether the pot is grasped, lifted, carried or released
  is decided by contact, friction and gravity alone. Nothing attaches or moves the pot.
- **Output.** Each frame's silhouette is the convex hull of the projected top and bottom rims of the simulated
  cylinder. The near sink rim hides the pot where its bottom is below the counter top.
- **Video.** `camera.mp4`: the first frame with the pot inpainted out, the simulated pot, and the recorded gripper
  (box, fingers, a stylised arm stroke). `novel.mp4`: the same motion from a view orbiting about 75 degrees,
  drawn schematically (counter, sink, pot, fingers).

## What was fitted (on the three dev videos only)
- **Camera**: 3x4 projection from the recorded gripper position to the carried pot's centroid (37 frames), plus two
  grasp moments with the pot still at rest. RMS residual about 1.5 px.
- **Rest height** 1.40: back-projected first-frame centroids agree with the grasp points for 1.36 to 1.42.
- **Pot size** r 0.56, h 0.58 from first-frame silhouettes (IoU about 0.84, weakly determined).
- **Finger closing axis = robot x**: chosen because it scored much better than y (dev skill 0.58 to 0.92).
- **Basin**: near rim at y 1.5, floor at 0.35. The final visible area is about right in case 1 (473 px vs 485)
  and low in case 2 (444 vs 595).
- **Open clearance** 5 mm per side. Zero scored slightly higher (0.947) but would mean fingers rubbing the pot while open.
- Friction 1.0 (stable from 0.7 to 2.0; 0.6 breaks case 1). Mass 0.2 to 0.4 kg is stable.

## Result on dev (`score.py`)
Skill 0.939. Mean error in px per case: 4.1, 3.1, 1.5. Nothing-moves baseline: 50.3, 68.8, 26.2.
Robustness: start shifts of ±0.1 units keep skill at 0.93. Altered robot motions (opening fixed at 4, path shifted
0.9 units in y, 30 or 80 frames, one frame, offset time base) run without errors. The pot stays put or moves only
through contact.

## What is wrong / limits
- Camera and start depth: one fixed view makes depth (roughly the robot y axis) weakly observed. The rest height
  was chosen from grasp consistency, not measured.
- The calibration is fitted on the same three videos, so the dev score is optimistic. Only the robot motion is unseen.
- Dev 1 and 2 sink phase: after release the sim pot sits about 0.2 units (about 9 px) too far in +x. In the video
  the pot drifts about 5 px in -x while the fingers open. Only partly reproduced; cause not found.
- Dev 1 early push (frames 8 to 16, errors 11 to 18 px): the video's gripper pushes the pot before the grasp.
  The sim reproduces this only roughly.
- Dev 3: the sim pot stays level with the closed fingers, then slides slowly down them into the basin (about 0.2
  units over the last 17 frames). Its final visible area is 821 px against 1089 px in the video.
- The pot is a plain cylinder: no handle, no tilt-dependent shape. Grasp points, plate size, clearances and servo
  gains are plausible guesses, checked for stability but not measured.
- Only the near rim of the sink occludes the pot. The robot arm is not simulated.
- `novel.mp4` is schematic. An open gripper sweeping over the pot can push it (5 mm clearance).
