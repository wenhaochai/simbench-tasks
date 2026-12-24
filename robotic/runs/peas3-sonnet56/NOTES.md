# Pea scoop simulator

**How it works** (`sim.py`, `dem.c`, `ras.c`, `scene.py`, `render.py`; rebuild: `gcc -O3 -march=x86-64-v3 -ffast-math -fPIC -shared dem.c -o libdem.so -lm`, same for `ras.c` -> `libras.so`)
- Peas are equal spheres (8.5 mm, about 2,700) in a position-based granular solver: gravity, non-penetration, static/kinetic Coulomb friction between peas and with scoop, box, tray and table. No rotation, 1.5 ms step, one iteration.
- The scoop is an open pyramid (4 triangles), the only robot part in the physics. Its pose comes from `joints` through forward kinematics. It touches peas only through contact and friction; the gripper value is not used.
- Box and tray are tapered rounded rectangles. The box starts as a flat bed, settled under gravity. Tray peas visible in the first mask would be added (no dev case has any).
- Masks: pinhole camera, depth-tested rasteriser with scoop and container walls as occluders. Grams: particles in the tray x mass per particle.

**What was fitted, all on dev**
- Kinematic chain from joints -> hand (exact). Camera and five scoop corners from hand-picked pixels (about 3 px). Box and tray from their corners.
- Friction, particle size, bed height, grams per particle, by sweeping against the masks and scale.
- Final 8.5 mm setting: skill 0.977 on dev/1 and dev/3 (every 2nd frame; mask error about 1.2 px). dev/2 was not re-scored at this setting and was the hardest case in the sweeps. Dev cases were also the fitting data, so expect worse on test.

**What is wrong**
- The table is assumed at z = 0, but the scoop path goes up to about 3.6 cm below it and passes through the box side wall. A lower table is probably the truth: it halved the box mask error and made pour amounts more proportional, but scored worse overall (0.96) with the time available to tune it.
- Because of this, well over 100 peas can be knocked onto the table by the end. The real videos show almost none.
- Scale mean error is about 19 g on dev/1 and 25 g on dev/3 at the final setting (3-14 g at 8 mm grains). Some later pours that carry almost nothing in reality carry much more in the simulation.
- Peas are spheres, not flat split peas; the pile shape in the tray is a few pixels off.
- Videos are plain: no shadows, the arm is rough cylinders, the camera view reuses the first frame as background.
- Run time: about 90 s without `--render` at the final setting. On a heavily loaded machine wall-clock time was several times longer.
