# Cup-stacking simulator

`python sim.py IN OUT [--render]`: about 8 s without rendering, about 90 s with it (one thread).

## How it works
1. **Start state** (`fit.py`): the three cup positions on the table are fitted so that their outlines, as the camera
   sees them with the arm in front, match `mask_cups.png`. Cups start upright, upside down, at rest.
2. **Physics** (`phys.py`, MuJoCo, 2 ms steps): the cups are free rigid bodies (convex, upside-down frusta). The
   table is a slab that ends at the edge seen in the video, with a floor below. The arm links are bodies whose pose
   and velocity follow the recorded joints. The two fingers slide on the hand, coupled like a one-motor gripper,
   on position servos limited to 6 N; the recorded opening (less 3 mm per finger) is only their motor command.
   The cups move only through gravity, contact and friction. No attachment, no correction, one run.
3. **Masks and video** (`world.py`, `render.py`, `video.py`): a small numpy rasterizer (no OpenGL) and a fitted
   camera. The background is the first frame with cups and arm painted out. `novel.mp4` projects it onto the table
   and adds a plain floor and wall.

## What was fitted, all on the three dev videos
- Camera pose, focal length, centre and one distortion term (wrist-camera screws, cup outlines, grasp positions).
- Table height, table edge and cup size (86 mm rim, 58 mm base, 108 mm high). Mass (8 g) is an assumption.
- Shapes of the hand, fingers, wrist camera and cables (from silhouettes in the videos). The arm's kinematics are
  the Piper's DH table, which reproduces the recorded hand pose to under 0.1 mm.
- Chosen by hand and checked by parameter sweeps: friction (finger 1.0, cup and table 0.6), squeeze, grip force,
  and damped cup-table contact (thin plastic does not bounce).

## Results on dev
Skill 0.963 (mean error 2.0 to 2.6 px; 63 to 65 px if nothing moved). All three stacks succeed.
With random errors of 3 mm in the start positions and 0.004 rad in the joints, 35 of 36 runs still stack; with
6 mm and 0.006 rad, 90 % of 90 runs do. Most outcomes are decided by where the finger tips pass the cups.

## What is wrong
- **The dev score is probably optimistic**: everything was tuned on those three videos.
- Placed cups are typically a few millimetres from where the real ones end up.
- **Cups do not deform.** A real cup would dent or crumple. Here, a changed motion that presses a cup into the
  table can sink it in or squirt it out at several m/s. Damping makes this rarer but does not remove it.
- Cables are drawn but touch nothing. A small real nudge of a standing cup (about 5 mm, dev 3), probably by a
  cable, is missed.
- The arm is built from simple convex pieces; there is no motion blur, and cup translucency is only shaded.
- In `novel.mp4`, everything the real camera never saw (cup and arm backs, floor, wall, cable ends) is a guess.
