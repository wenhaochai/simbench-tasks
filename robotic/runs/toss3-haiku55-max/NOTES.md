# Red-cube simulator: notes

**Status: a working physics simulator, but it does not reproduce the throw.** On the three dev videos `score.py` gives skill **0.105** (mean error 39 / 25 / 35 px, against 40 / 32 / 37 px for "nothing moves"). The start matches the first frame to a few pixels and the grasp and carry follow the video roughly (case 1 lifts too high). The cube leaves the gripper too early and lands about a third as far as in the video (case 1: the simulated cube ends at u = 278 px, the video at u = 534 px, from a start at u = 137 px).

## How it works (`sim.py`, `render.py`)
- **Camera**: pinhole, fixed, principal point at the image centre, f = 380.8 px, centre C = (-0.309, -0.385, 0.094) m, rotation vector in `sim.py`. Metres in the robot base frame, z up.
- **Start state**: the red cube's centre is the back-projection of the centroid of `mask_cube.png` onto the plane z = 1.25 cm (side 2.5 cm, yaw 0). Nothing else is fitted to the first frame.
- **Physics** (MuJoCo, 2 ms steps): table plane (friction 0.5); red cube, a 30 g box (friction 0.8); a black cube, if one is found dark in `first.png`, as a free box; two thin jaw plates. The jaw plates are prescribed bodies: pose and velocity come from `hand` (finite differences) and from `gripper` (jaw separation 31 mm at reading 16, about 0 at reading 0.7). Their velocities are set each step, so the cube moves only through contact and friction. Jaws span hand-4 cm to hand; jaw-cube friction 3.0. The jaw axis is fixed in the base frame (pan is ignored).
- **Output**: each frame's cube box is projected and its convex hull filled. Nothing is attached, no path is corrected, and the recorded gripper value only sets jaw separation.
- **Render** (`--render`): `camera.mp4` is `first.png` with the saturated red/blue arm and red cube inpainted away, then the simulated cube, the black cube and the jaw plates drawn on top. `novel.mp4` orbits the camera 60 degrees about the table centre at 1.5x focal length, over a plain table colour, with the same objects. The arm links are not drawn.

## What was fitted, and how
- Camera: from the carried cube's visible centroid against the hand position in the carry frames, with one free grasp offset per video and a prior (sigma about 1 cm). The fit gives a 2.6 px median residual. Its depth scale is uncertain by about 15%.
- Jaw friction (3.0), jaw span (hand-4 cm to hand) and squeeze (31 mm at reading 16) were chosen by a small grid on the dev score. A Nelder-Mead over camera, friction and span found no improvement.

## Tried and rejected on dev
- Fitting yaw to the first mask (-0.12), modelling jaw occlusion (0.101 against 0.106 without), 2.9 cm cube with wider jaws (worse), low cube-table friction (much worse: the cube is pushed during the approach), constant shifts of the start position by 1 cm (all 8 shifted runs score below the unshifted one, between -0.29 and -0.01).
- **The last point means the result is fragile**: a 1 cm error in the start position makes the jaws clip the cube on approach. The camera is only good to about 1 cm near the table.

## What is wrong
1. **The throw.** In the video the cube is at table level and slides/rolls about 30 cm at roughly 0.4-0.5 m/s before it hits the black cube. The recorded hand speed at release is about 0.4 m/s, and the simulated cube falls off the gripper at about 6 cm height, so it lands about a third as far. Not fixed. Possible causes: the follower moves faster than the recorded joints, the cube tumbles at release, or the table is much more slippery than assumed.
2. **Size.** A 2.5 cm cube gives a silhouette of about 1700 px against about 2265 px in the video. Either the cube is larger or the camera scale is about 15% off; a bigger cube scored worse on dev, because the grasp then fails.
3. **Occlusion.** Masks ignore the arm and jaws, but the truth excludes occluded pixels.
4. **Yaw.** The cube starts at yaw 0 and tumbling is not modelled.
5. **Render.** The arm is not drawn, only the jaw plates and cubes.

## Files
`sim.py` (simulator and CLI), `render.py` (videos). Run `python sim.py IN OUT [--render]`. About 0.6 s for 230 frames without render, about 1.4 s with render.
