# Pot simulator: notes

## How it works
- `sim.py IN OUT [--render]` builds one MuJoCo scene per call: a rigid pot (truncated cone with a pour spout, free joint), a counter top with a sink hole (walls and floor), and a robot hand.
- The hand is a carriage of three servoed slide joints that follow the recorded gripper position (`state[:, :3]`, 1 unit = 0.1 m), with two pad fingers. The pads close by the recorded opening, treated as a command. The hand has real velocity, so friction at the pads acts.
- The pot moves only through contact, friction and gravity. Nothing attaches it to the hand, and no grasp decision uses the opening.
- Camera: a pinhole (focal 382.6 px, principal point at image centre) fitted to the pot's centroid during carries in the three dev videos (RMS 1.0 px). Its constants are hard-coded.
- Start state: the pot centre is back-projected from the first mask onto the counter plane. The yaw is chosen by a 72-step search and refined by Nelder-Mead on silhouette IoU with the first mask. Nothing else is set per video.
- Output: each frame's pot silhouette is the convex hull of the projected pot body. Occlusion by the arm is not modelled.
- `--render`: `camera.mp4` is the first frame with the pot inpainted out, then the simulated pot and a schematic hand/arm. `novel.mp4` is the same scene turned 40 degrees about the vertical axis, on a plain background with counter and sink outlines.

## What was fitted (dev only, all three videos)
- Camera: pinhole on carry centroids.
- Pot: height, radii, spout, mass, friction. Grip: pad size and friction, opening and closed pad distances, finger gain, hand gain and damping.
- Counter height (pot rest centre) and sink rectangle and depth.
- Method: Nelder-Mead on the mean per-frame EMD of the three videos (`score.py` measure).

## Result on dev (in-sample, so optimistic)
- Mean pixel error 4.1 / 3.7 / 0.7 for videos 1 / 2 / 3 against 50 / 69 / 26 if nothing moved. Skill 0.942.
- Runs take about 1 s per video, with or without `--render`.

## What is wrong or unknown
- After the release the real pot lies tilted or flat in the sink. The sim pot drops upright and sits about 4-6 px off for the last 15 frames of videos 1 and 2.
- Video 1 has an early push (frames 8-13, about 14 px error). In the sim, the open left pad pushes the pot only when the hand is further along. The real timing differs.
- Arm and gripper occlusions in the real mask are not modelled, so the silhouette is the full pot.
- The sink is a rectangle fitted by eye and the gripper geometry is approximate. Results are sensitive to the rest height `zc0` (+-0.02 breaks the grasp) and to pad friction.
- Not validated on unseen pot positions. An open gripper that sweeps past the pot can drag it across the counter; this is physically consistent but I have no truth to check it against.
- The rendered arm, palm and fingers are schematic; the novel view is a plain stylised scene.
