# SO-100 red cube throw: simulator

## How it works
- `kin.py`: forward kinematics of the arm, fitted to the recorded `hand` points (error < 1e-7 m).
- `model.py`: arm links and jaws as convex polyhedra (outlines traced from the video and back-projected
  onto the arm plane), the cubes, a pinhole camera, and a small ray caster (no OpenGL).
- `fit.py`: start state from the first frame: red cube (x, y, yaw) from its mask; black cube, if seen,
  (x, y, yaw, size) from its dark blob.
- `physics.py`: MuJoCo, 1 ms steps. The arm bodies are set to the recorded pose and velocity every
  half frame (gravity compensated, very heavy). The cubes are free bodies: only contact, friction and
  gravity move them. No attachment, rules, corrections or choosing between runs. The recorded gripper
  value only sets the angle of the moving jaw.
- `sim.py`: one run; visible red silhouette = red cube in front of arm and black cube.
- `render.py`: background made from `first.png` (arm and cubes painted out by smooth fits), arm and
  cubes ray cast on it; `novel.mp4` uses a table and a wall plane textured from the same image.

## What was fitted (on the three dev videos)
- Camera pose and focal length (about 607 px) from hand-picked arm landmarks and cube silhouettes;
  red cube side 3.04 cm; table at z = 0; jaw angle = 0.0234 * gripper - 0.406 rad.
- Video lags the joint record (first measured as about 1.4 frames; refitted with the physics).
- With an evolution search on the silhouette error: that lag, frictions, contact time constants and
  damping, cube mass, jaw squeeze and small offsets of the gripper. The final search averaged over
  slightly shifted start states, to avoid values that only work by luck.

## Result on dev
Skill 0.828 (`score.py`); mean error 4.6, 4.7 and 9.6 px. Final lag 1.75 frames. Run time about
3 s, about 11 s with `--render`, on one thread.

## What is wrong
- In dev 1 the simulated red cube knocks the black cube, which stays still in the video.
- The throw is chaotic: a millimetre in the start or a few ms in release can change bounces, tumbling
  and the final place a lot. Expect test error to be clearly worse than dev error.
- The physics values are effective ones tuned on three videos, several at odd values (e.g. low table
  friction, high cube-cube friction); they are not measurements. Parameters could be overfitted.
- The arm is coarse (flat-shaded blocks, no cable, rough upper arm and base, which are mostly unseen).
- No motion blur, table reflections or real shadows; the painted-out background can show faint patches.
- The novel view knows nothing the first frame does not show.
