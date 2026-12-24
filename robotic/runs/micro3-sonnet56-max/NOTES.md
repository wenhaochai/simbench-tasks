# Microwave door simulator

`python sim.py IN OUT [--render]`. Files: `sim.py` (masks), `scene.py` (camera, microwave pose, door shape),
`robot.py` (hand geometry), `physics.py` (own engine), `render.py` (numpy rasteriser), `video.py`, `calib.npz`.

## How it works
1. **Pose of the microwave** from `first.png` + `mask_door.png`: silhouette fit, then 35 small grey patches of
   the microwave front and top (stored in `calib.npz`) are matched to get hinge position and yaw.
2. **Physics**, 1 ms steps. Only the hands are prescribed (spheres moving as `robot.npz` says). Integrated:
   a sprung **button**; a sprung **latch hook** that the button's lever lifts and that the door's striker
   pushes against (2-D tooth profile); the **door** on a vertical hinge with a pop-out spring, hinge friction,
   damping, body stop, and penalty contact + Coulomb friction with the hands. The door opens only because the
   hook rises, closes only because a hand pushes it, and stays shut only because the hook drops behind the striker.
   The gripper value only sets the finger shape.
3. **Mask**: door solid projected with the fitted camera, minus pixels where the hand model is in front.

## What was fitted (on the three dev videos)
Camera (f, centre, one radial term, pose per arm) from hand-marked features and microwave edges; a rough
gripper/wrist-camera/forearm model; door box, hinge and open angle from the dev masks; spring, friction and
damping from the door angle during opening (0.5 deg RMS); button position from the three release times, plus 1 mm of margin.

Score on dev: **0.91** (about 3.5 px; nothing-moves is 35-40 px). This is in-sample: most constants come from
these three videos, so expect worse on new ones.

## What is wrong with it
- **Hand poses are per arm** (x up, z sideways), not one z-up frame as the task text says; each arm got its own
  camera transform.
- **Hand-set corrections, not measured physics:** right arm depth scaled by 0.915 (otherwise the press lands
  5 cm behind the panel); left contact points pulled back 4 mm; microwave displacement from the reference pose
  rescaled (1.15, 0.85, 0.85); the button follows only 25 % of the measured displacement.
- **The press is marginal:** on dev video 1 the door stays shut if the button sits 5 mm deeper. A poor pose
  estimate on a new video could therefore leave the door shut throughout. The added 1 mm cost 0.004 on dev.
- **Release time** is sensitive: the finger creeps at ~1.5 mm per frame, so 1 mm of error is most of a frame.
  Dev errors are -2 to +1 frames and cost up to 30 px while the door swings.
- **Open door** is seen almost edge-on: 1 deg of yaw or angle moves the outline by several pixels (1-5 px error).
- While the door is pushed shut its angle is off by 2-6 deg in sampled dev frames, mostly ahead of the video.
- The closed stop is a stiff spring: a hard push takes the door about 1 deg past its latched pose (drawn as
  computed). Only `camera.mp4` shows the first-frame photo instead of the model below 0.6 deg.
- The arm is not modelled beyond the wrist: the forearm is rigid with the hand (no working kinematics was
  found), which costs a few pixels of occlusion while the left hand closes the door.
- Rendering is flat-shaded; the oven cavity, the door's inner face and all sides unseen in the first frame are
  invented colours; faint smears remain where the hands were painted out of the first frame.
