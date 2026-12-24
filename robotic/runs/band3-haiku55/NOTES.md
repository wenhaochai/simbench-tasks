# Rubber-band simulator: notes

## How it works
- `sim.py IN OUT [--render]` is a small particle-rope simulator written in numpy (not MuJoCo).
- **Band:** the first-frame mask's outer contour is resampled to 60 particles and mapped onto the
  table plane with the camera model. The particles form a closed chain of elastic springs (rest
  length 0.97 x the start length, tension 0.3 N at 50 % strain, 2 g in total), with gravity and damping.
  The time step is set from the stiffest spring (`dt = min(2.5e-4, 0.2 sqrt(m/k))`).
- **Contacts (the only ways the band can move):**
  - table (z = 0): normal support plus Coulomb-like friction (mu = 0.6);
  - the three pillars: finite vertical cylinders, side contact with friction, and top contact;
  - a gripper contact sphere (radius 2 cm) at the recorded hand point (the point between the finger
    tips, from `robot.npz`). It pushes the band out and drags the touching particles along with it
    (friction, factor 0.5 of the sliding velocity).
- **Nothing is attached or scripted:** no grasp rule, no path correction, and the recorded gripper
  opening is not read by the simulator. A grasp, if any, comes only from contact and friction.
- **Camera:** a fixed 3x4 projection, fitted once from dev videos. For each frame, the lowest purple
  (gripper) pixels were matched to the recorded hand point, with RANSAC and a DLT fit. About 57 of 212
  samples were inliers, at about 5 px median error. Pillar layout (x, y, radius, height) was measured
  once from the dev-1 first frame and is hard-coded, because the pillars are fixed in the scene.
- **Mask:** the particles are projected to the image and drawn as a closed polyline with a width of
  area/length of the first-frame band. Occlusion by the arm is not modelled.
- **--render:** `camera.mp4` is the first frame with the simulated band in white and the hand point as
  a yellow ring. It does not show the arm, because no arm model is used. `novel.mp4` is a top-down view
  of the table plane with the same motion.

## What was fitted, and on what
- Camera projection P (RANSAC DLT, dev videos only).
- Table height z = 0 in the base frame. A test at -0.02 to -0.055 was worse.
- Pillar layout, from dev 1.
- Spring tension, mass, friction, damping and gripper sphere radius were set by a one-at-a-time sweep on
  the three dev videos. The base values were the best tried (skill 0.138). Neighbours were all lower:
  tension 0.2 N -> 0.006, 0.5 N -> -0.006; mass 1 g -> -0.28 (unstable before the adaptive step), 4 g -> 0.07;
  friction 0.3 -> -0.02, 1.0 -> 0.09; damping 1/s -> 0.02, 3/s -> 0.03; gripper radius 1.2 cm -> 0.006, 1.5 cm -> 0.06;
  drag 0.2 -> 0.07, 0.9 -> 0.02. So the result is sensitive, and the base is probably tuned to dev.

## Result on dev (score.py)
- Skill 0.138 (static first frame = 0). Per video: 1: 50 px vs 74 px if still; 2: 72.5 vs 66 (worse than
  still); 3: 60 vs 71.

## What is wrong
- The band does not stretch around the pillars the way the real band does. In the sim it tends to hang
  from the gripper and fall, rather than being hooked over the pillar tops.
- The grasp is a contact sphere, not fingers: the two-jaw model with the recorded opening gave no
  grasp at all in tests and was removed.
- Parts of the band hidden by the arm are still predicted, which costs error.
- Video 2 is worse than doing nothing; the sim should not be trusted to beat "still" on unseen scenes.
- Parameter sensitivity is high (e.g. mass 1 g blew up before the adaptive step was added).
- The camera model is a 3x4 fit with a nearly degenerate third row; depth (z) estimates are unreliable,
  so only the table-plane mapping is used.
