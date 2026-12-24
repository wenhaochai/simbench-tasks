# Foam box tipped by two WidowX AI arms

**How it works.** `sim.py` finds x, y and yaw of the box flat on the table from `mask_foam.png` (silhouette overlap), then makes one MuJoCo
rigid-body run (2 ms steps) from the first frame to the last, and draws what that run gives. Nothing is corrected during or after the run.
- `physics.py`: the 12 arm joints follow `robot.npz` (smooth interpolation, very large inertia). The box is a free body of 13 blocks. It feels only
  gravity, the table and contact with friction. It is never attached to anything, and `gripper_*` is not read.
- The closed fingers sit on the hand with damped springs and a flex limit. This stands for the give of fingers, arms and foam surface.
  With rigid fingers the pinch between the two arms either slips or throws the box.
- `scene.py`: camera, arm kinematics (agree with `hand`, `hand_rot`), simple link shapes, the box. `raster.py`: z-buffer for masks. `render.py`: colour
  and lamp shadows. `novel.mp4` is the same run seen from the front of the table, low.

**What was fitted (on the three dev videos, one set of values for all).**
- Camera (focal length, one distortion term, pose) and right arm base: hand-marked finger tips and box corners. Video lag: 50 ms.
- Box: 0.315 x 0.309 x 0.116 m, rails, notches, plateau, front wall. Link shapes: robot outline.
- Physics: friction (table 0.61, robot 0.76, twist), mass (0.11 kg), contact time, centre of mass, finger springs (0.8 kN/m sideways, flex up
  to 3.6 cm), and shifts of the two arm bases (up to about 1.5 cm and 0.3 degrees). Found by random search and CMA-ES on the silhouette error of whole runs. The values are in `PAR`, `LBASE`, `LYAW`, `RBASE`.
- `background.png` is one still of the empty scene (camera view of the table, rails and cloth), put together from dev frames with robot, box and most
  shadows removed. It is used only as a texture with `--render`. No video frames are stored or replayed.

**What is wrong with it.**
- Skill on the dev videos is 0.54 (mean error 4.4, 8.1 and 13.5 px), but these are the videos it was fitted on. With small random changes of start pose
  and parameters it is about 0.49 on average, and new videos may well do worse. We took the parameter set that was best on average under such changes,
  not the one with the best single run (0.56).
- Video 3 is the weakest: the real box twists and tips early in the lift, the simulated one tips later. In video 2 the real box is stood up,
  falls back and is stood up again. In the simulation it stays up after the first time.
- Tipping depends on how a finger tip slides over an edge of the foam. A few millimetres or a little friction can decide between tipping, slipping
  and dropping, so single runs on new motions can end differently from the real one.
- Mass and friction were not measured. They are only values that make the motion right, and other sets fit about as well.
- The foam is rigid: no dents, and the give is all in the fingers, which bend more than real ones. The joints are taken as exact, with no give under load.
- Cables are fixed loops, link shapes are simple blocks, and shadows come from one lamp. The masks ignore the cables.
