# Toy pot, stove and sink: how the simulator works

**Pipeline** (`python sim.py IN OUT [--render]`)
1. `sim.py` fits the start pose of the pot (x, y, yaw, on stove or counter) to the first frame: the silhouette must match `mask_pot.png`; a handle pointing at the camera is found by its colour.
2. `physics.py` runs one MuJoCo simulation (1 ms steps) over the times of `robot.npz`. The pot is a free rigid body: base, 36-facet wall with a round rim, band, two handles with round edges. The gripper is a separate body on position servos that follow the recorded pose. Two thin finger plates follow the recorded opening, aimed 1 mm further closed, with at most 14 N. Robot and pot share no joint, weld or force; contact with friction alone decides whether a grasp holds, slips or misses.
3. `geom.py` projects the poses with a z-buffer; fingers, gripper, counter and sink edge can hide the pot.
4. `render.py` draws `camera.mp4` (simulated pot and robot over the first frame) and `novel.mp4` (from the right and above, kitchen as textured planes). `kitchen.png` is one still of the empty kitchen, made from the development videos; it fills what robot and pot hide in the first frame and textures the second view. No video is stored.

**Fitted on the three development videos, then the same for every run**
- Camera and robot-to-kitchen transform. The video lags the recording by 0.1 frame; timing jitter in the recorded positions is evened out by at most 0.3 frame.
- Shape of pot (silhouettes) and fingers (averaged close-ups).
- Position of the fingers relative to the pot: 1 to 2 cm along the viewing ray, linear in x, plus a small correction towards the sink.
- Friction, pot mass, arm stiffness, grip force, so that pushes, grasps and resting places match.

Result on these same videos: skill 0.98, mean error 1.4, 0.7 and 0.8 px. Expect less on new ones.

**What is wrong with it**
- Video 1 is near a tipping point: a finger lands on the rim, squeezes the pot away and must clear the rim by millimetres at the second try. With random start errors of 1 mm and 2 degrees the pot reaches the sink in only 14 of 20 runs, with twice that in 6 of 12. Videos 2 and 3 end within 1 cm in 20 of 20 runs with 3 mm and 7 degrees.
- In that push the simulated pot hops for a moment (14 degrees of tilt; about 3 seen in the video) and hardly turns; the real one turns by 60. So the gripper then holds it across a handle, not by the bare wall, and lets go one or two frames late.
- Pot and fingers are rigid. Wall thickness and hidden parts of sink and pot are guesses.
- The drawn forearm has no collision. Kitchen parts the camera never saw are plain colours.
