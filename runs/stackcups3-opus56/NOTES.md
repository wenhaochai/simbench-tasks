# Cup stacking simulator
`sim.py` (physics, masks) and `render.py` (pictures only). Engine: MuJoCo, 1 ms steps, one run from first to last frame.

**How it works**
1. *Start*: three upright cups stand on the floor plane; their six x, y values are fitted so that their outline matches `mask_cups.png`.
2. *Robot*: Piper kinematics (DH table; reproduces the recorded `hand`). The arm joints follow the recorded angles (monotone cubic interpolation, position and velocity set at every step). Each finger is a sliding body on a force-limited spring-damper (at most 15 N) whose target is half the recorded opening.
3. *Cups*: free rigid bodies, 10 g. Wall and lid are a 48-sided cone hull; the rim is a disc plus 32 small feet. They get only gravity, contact and friction forces (floor, fingers, other cups). There is no weld, no attachment, no path correction, no grasp test and no choice between runs. If the fingers do not press on a cup, it stays where it is.
4. *Masks*: segmentation render of cups and robot through the fitted camera. Without OpenGL a software fill is used.
5. `--render`: `camera.mp4` is the simulated scene drawn over the given first frame, where the start cups are painted over with nearby carpet; shadows come from the scene light. `novel.mp4` is the full 3D scene seen from the side; its floor picture is the rectified first frame.

**What was fitted (on the three dev videos)**
- Camera (focal length, centre, pose) and cup size (top radius 29.8 mm, wall base 41.4 mm, rim 43.4 mm, height 105 mm), from cup outlines at rest and hand-marked points on the robot. Remaining outline error about 0.4 px.
- Hand, finger and arm shapes: built from simple solids, adjusted by eye on overlays.
- 13 values by a search (CMA-ES) on the dev mask error: finger length, offset, gap and pad slope, four joint zero offsets (below 1 degree), a 10 ms time shift, finger friction and torsional friction, floor friction, pad stiffness.

**Checks**: dev skill 0.97 (mean error 1.7, 2.0, 2.1 px; 62.7-64.8 px if nothing moves). With fingers held open, or the arm turned away, no cup is lifted. With random start errors (1 mm), joint errors (0.2 degrees) and finger gap errors (0.4 mm), all 24 runs still ended with a stack.

**What is wrong with it**
- Cups are rigid; the real thin walls bend when squeezed. Pad stiffness and the finger gap stand in for this, so contact forces are not calibrated.
- Mass and friction values are plausible, not measured; only their effect on the motion was fitted.
- Placed cups are typically 1-4 mm off, and a held cup can tilt a few degrees differently.
- All fitting used the three dev videos, so the dev score is optimistic.
- The robot is simplified. The cable is drawn in the videos only, does not collide, and is missing from the masks. No motion blur; cups are drawn opaque.
