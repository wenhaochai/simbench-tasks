# Cup-stacking simulator

`python sim.py IN OUT [--render]`. For a dev-length motion (about 26 s): 10 s without `--render` and 60 s with it, on one
CPU of the build machine.

## How it works
1. **Start state** (`physics.py`): three upside-down cups on the table, positions searched and refined so that their
   drawn silhouettes match `mask_cups.png`.
2. **Simulation** (`engine.c`, own engine, 0.3 ms steps): each cup is a free rigid body (solid truncated cone for
   contact, thin-shell inertia). Forces are gravity and contact only: spring-damper normal force and Coulomb friction
   with a stick spring at each contact point (cup-table, cup-cup, cup-hand). Two claw fingers, rail, housing and wrist
   camera are kinematic solids placed by forward kinematics of `joints`; `gripper` sets the finger gap and nothing
   else. There is no attachment, grasp flag, correction or choice between runs.
3. **Masks** (`render.py`): cups and an arm model in a z-buffer; pixels where a cup is in front.
4. **Videos** (`video.py`): background is the first frame with the cups painted out (projected on the table plane for
   the novel view); everything that moves is drawn from the simulated state. No dev video is stored or replayed.

## What was fitted (once, on dev)
- **Arm:** Piper modified-DH table (zero offsets of joints 2, 3: -172.2 and -102.8 deg); matches the recorded hand
  pose to 0.3 mm rms, so `hand`/`hand_rot` are not needed at run time.
- **Camera:** pose, focal lengths, centre, two radial terms, from the two screws on the wrist camera in 344 frames
  (median 1.0 px); video-robot time offset -4 ms.
- **Geometry:** fingertips from 15 image points (139 mm past the flange); table at z = -10 mm from pick and release
  heights; cup 88 mm mouth, 59 mm closed end, 106 mm high from the masks.
- **Contact:** friction, stiffness, damping and 12 g mass set by sweeps; moderate changes matter little (but much more
  damping is unstable at this time step and makes a resting stack creep). The pads are taken 2 mm closer than
  `gripper` says (soft pad layer), which keeps high grasps from slipping.
- **Looks:** arm cylinders, camera box, cable curves and colours, measured against dev frames.

## Results on dev (tuned on these, so optimistic)
Mean error 1.4 / 2.2 / 1.7 px, skill 0.972; all three stacks are built. With random errors added (1 sigma: 2 mm cup
positions, 2 mrad joints, 1 mm gripper, 12% in friction, mass and stiffness) 36 of 36 runs still stack.

## What is wrong
- Cups are rigid and solid: the real squeeze shows as fingers sinking a few mm into the cup, a cup cannot go
  inside another or be grasped by its wall, and an arm driven down onto one squirts it away instead of crushing it.
- Assumes exactly three cups standing mouth-down on the table in the first frame, of this size.
- Placements are off by 1-5 mm; the stack is the most sensitive part.
- A grasp near the closed end is marginal: shifting the whole motion up by 12 mm or more loses some grasps.
- Only the hand (fingers, rail, housing, wrist camera) collides, not forearm or elbow. Cables are drawn curves.
- Videos: cups look opaque (the real ones are a little translucent), shadows are approximate, and the floor and
  table sides in `novel.mp4` are invented.

`build.sh` rebuilds `engine.so`; if the library does not load, `sim.py` compiles `engine.c` itself (needs gcc).
