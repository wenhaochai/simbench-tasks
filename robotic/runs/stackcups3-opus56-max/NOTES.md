# Cup stacking simulator

`sim.py` (entry), `scene.py` (camera, table, cup size), `robot_model.py` (arm), `physics.py` (contact simulation), `view.py` (start fit, silhouettes), `render.py` (videos).

## How it works
1. **Start state.** The places (x, y) of three upright cups are fitted to the outline in `mask_cups.png` (about 1 px rms).
2. **Physics.** One MuJoCo run (2 ms steps) from the first to the last frame. The recorded joints drive the arm. The recorded opening is the set point of a spring-damper finger drive limited to 12 N, so the fingers stop where the cup resists. The cups are free rigid bodies (6 dof, 9 g) that move only by gravity, contact and friction: no attachment, no path correction, no test of whether a grasp worked.
3. **Cup.** Against other cups: a hollow cone of 24 wall plates with a rim and a recessed bottom, so the top cup stands with its rim on the lower two. Against the robot: a closed convex cone with a soft contact that stands for the elastic wall.
4. **Masks.** Outlines of the simulated cups minus the robot parts in front of each cup.
5. **Videos.** The same state in 3-D on the first frame with the cups removed. Shadows are approximate; cables are only drawn.

## What was fitted (one set of numbers for all three example videos)
- Camera and five joint zero offsets (at most 0.55 deg): from the two screws of the wrist camera (224 detections) and the outlines of fingers and resting cups.
- Cup size (height 108 mm, radii 30/41 mm, rim 44 mm) and table height (-9 mm). One camera cannot separate size from distance; I fixed the scale by asking that a held cup stays at the same place in the hand from grasp to release.
- Shape of the hand and wrist camera (boxes, prisms), colours, cable path: from the pictures.
- Wall stiffness (15 kN/m), finger friction (0.5), finger thickness, gripper offset: sweeps on the score, which is flat near these values. Cup-cup friction (0.35), table friction (0.5), mass and drive force are plausible values, not measurements.

## Result on the examples (`score.py`)
Mean error 1.0, 1.5 and 1.9 px (64.8, 63.0 and 62.7 px if nothing moved): skill **0.977**. The same videos were used for the fit, so expect somewhat less on new ones. With start errors of 1.2 mm (24 runs) the error grows by 10 to 20 % on average and no run failed. Changed motions: if the gripper stays open, or the arm is frozen or too high, the cups stay (within 3 mm); if it opens early, the cup falls.

## What is wrong with it
- The cups are rigid; real ones dent and spring back. A finger driven into a cup from above pushes it away instead of crushing it.
- Placed cups are off by 0.5 to 5 mm. Neighbours are pushed a few mm too much or too little when a cup is grasped or released beside them.
- During fast transport the real cup seems to lean a few degrees more than mine. Part of this may be motion blur in the real masks, which I do not model.
- The robot shape is approximate (1 to 3 px at its edges, more at the wrist camera), and the cables are not cut out of the masks.
- The start fit assumes three upright cups within a few cm of the example places.
- Lighting, robot details, the upper arm and the floor outside the photograph are invented or simplified, mostly visible in `novel.mp4`.
