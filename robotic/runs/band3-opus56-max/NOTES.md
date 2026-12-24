# Elastic band simulator: notes

**How it works.** `sim.py` runs one forward simulation from the first frame to the last.
- *Band* (`src/band.c`, own engine, loaded with ctypes): closed ribbon of 3 x 84 mass points, 14.5 mm wide. Inner forces: stretch, cross and shear springs, bending in both directions, twist, damping. Outer forces: gravity, air drag, contact. Explicit steps of 0.05 ms (smaller only if the integration diverges). A band at rest is not integrated while no jaw is near it.
- *Contact*: penalty force and Coulomb friction (stick and slip) against table, wall, three pegs with caps, and four convex hulls for the two jaws.
- *Robot* (`scene.py`): public SO-101 kinematics driven by `robot.npz`; it moves only the robot bodies. The moving jaw is a servo with limited force: around the recorded angle it closes up to 0.8 mm further until the band or the other jaw stops it, and a large contact force pushes it open. The band is held only by contact and friction: no attachment, no grasp test, no path correction, no choice between runs.
- *Start* (`start.py`): closed path through the first-frame mask; the local mask width gives the tilt of the ribbon. This shape is taken as stress-free.
- *Pictures*: everything is drawn from the simulated state. `render.py` paints arm and band out of `first.png` for the background. Loose threads, screws and cables are decoration.
- `src/band.so` needs AVX2; if it does not load, `engine.py` compiles `src/band.c` with the C compiler of the machine.

**What was fitted**, once, on the three dev videos, same values for every video (`calib.json`, `PRM` in `core.py`).
- Camera, platform, pegs, joint offsets, small joint corrections that depend on load and on the other joints, tool tilt, time lag: bundle adjustment on hand-picked image points, with round object sizes (platform 300 mm, pegs 20 mm, caps 32 mm) as priors.
- By small scans on the mask score, preferring values whose neighbours also work: band stiffness, drag, friction, servo force, robot 4 mm lower, and how far the tips press into the table before the arm gives way (6 mm).
- Jaw shape, from the images: closed jaws meet at the tips and leave a V-shaped slot above them.

**What is wrong with it.**
- The dev score (0.86) is optimistic, because the values were chosen on the same three videos.
- Success depends on millimetres. With random robot offsets of about 1 mm the mean dev score falls to about 0.74: video 1 loses the grasp in 2 of 4 tries, when the robot is about 2 mm lower. Videos 2 and 3 hold.
- The free loop swings differently from the real one just after the grasp (errors of 10-35 px).
- While the band is stretched over the third peg it slides up the jaws. How far it slides decides where it rests behind the caps; this is only roughly right (4-14 px).
- Image points on the real arm are missed by 3-4 px on average, up to 15 px.
- Material values are effective values, not measurements. The knot is only a stiffer, heavier spot. The band does not collide with itself.
- The arm gives way only upwards at the table, not under the pull of the band, and it does not touch the pegs.
- The arm in the videos is built from simple solids.
