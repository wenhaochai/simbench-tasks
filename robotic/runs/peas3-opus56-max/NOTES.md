# Scoop simulator: notes

**How it works.** `sim.py` runs one discrete-element simulation (own C code, `dem.c`) from the first to the last frame.
Every pea is a sphere (r = 3.0 mm, about 19,000) with gravity, a spring-damper normal to each contact, a tangential friction
spring with a Coulomb limit and an elastic-plastic rolling resistance. Box, tray and board stand still. The scoop is a thin
rigid shell that follows the recorded joints (`robot.npz` -> forward kinematics) and acts on the peas by contact and friction
only. Nothing is attached, steered or corrected; `gripper` is not used.

* **Start state**: `surface.py` fits a height map of the heap to the line where the peas meet the box walls and to the scoop's
  shadow in `first.png`, and the tray position to its red outline. A packed bed made off-line with the same engine
  (`bed.npz`) is cut at that height and settles for 0.15 s before the first frame.
* **Masks**: peas drawn with a z-buffer into the recorded camera (1.15 r wide, like half peas), hidden by box, tray and scoop,
  then cleaned like a colour mask (close 3, open 11). **Grams**: mass of all peas inside the tray.
* **Videos** (`render.c`, `movie.py`): own renderer with shadows. Still parts take their colour from `first.png` only.

**What was fitted on the three dev videos** (constants, the same for every video): camera, lamp, scoop shape and place in the
hand, box and tray sizes; 0.02 s delay between video and log; friction pea-pea 0.5, pea-scoop 0.10, rolling 0.10; a heap 6 mm
above the fitted height and a pea density of 1400 kg/m3, so that volume and mass agree with picture and scale; mask cleaning;
a weak prior on the shape of the heap. On these same videos: skill 0.986 / 0.985 / 0.984, mean mass error 8.9 / 7.0 / 7.0 g.
New videos may be worse.

**What is wrong with it.**

* When the scoop is held only slightly tilted (second pours), real peas trickle out for about 10 s; the simulated ones jam
  after 2-3 s. Dev video 1 therefore ends about 20 g too light.
* Real peas are flat halves, not spheres. The piles are a little too small (25 % less area in dev video 2) and lie a few
  pixels too far along the pour. In dev video 3 about 50 peas (8 g) fall over the tray's near rim; in reality about one.
* The 6 mm offset has no direct proof; it may hide small errors of the scoop's shape.
* The scoop is rigid in the hand (in dev video 3 the real one slips a little). Box and tray cannot be pushed.
* Contacts are softer than real ones. On a very slow computer they are made softer still, so that the run ends in time
  (the log says so); if even that is not enough, the last state is held.
* Pours are chaotic: tiny changes move the mass in the tray by about 5 g.
* Arm, gripper and bracket are simple shapes in the videos and do not hide peas in the masks.
