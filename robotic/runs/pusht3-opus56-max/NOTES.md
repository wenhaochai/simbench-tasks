# Simulator of the stick and the red T block

**How it works.** `sim.py` finds the start pose of the block from `mask_T.png` (the T prism whose outline follows the mask). `physics.py` then runs one forward simulation in 4 ms steps. The block is a rigid T, 160 x 159 mm and 33 mm high, that moves in the table plane only through these forces:
- gravity, carried by a few support points (a slightly warped block stands near its three ends); the loads follow from static balance and shift while the block is pushed;
- Coulomb friction of each support point on the table;
- the small sideways part of gravity on a table that is not quite level;
- contact with the round stick: a stiff spring that can push but never pull, and Coulomb friction (a start pose that overlaps the stick is pushed out slowly; this does not occur in the dev videos).

`robot.npz` moves only the stick. `camera.py` projects the T prism to the masks. With `--render`, `render.py` draws arm (inverse kinematics of the tip), stick, simulated block, table and room from geometry; in `camera.mp4` the room visible in `first.png` takes its pixels from it. If the machine is very slow the pictures get coarser, the simulation does not change.

**What was fitted, on the three dev videos.** Camera, block size and stick radius (11.9 mm) from outlines and contacts. Then the physics (`params.json`): stick friction 0.13, table friction 0.20, support points, centre of mass (4 mm towards the stem end), effective push height 28 mm, slope 0.6 degrees, stick offset 0.3 mm. Many different fits agree about equally well with the videos; the submission uses the average of their parameters, for one simulation. Lamp and colours were matched to the videos too.

**How good it is.** Skill on the dev videos is 0.99, but these are the fitted videos. With one of the six large pushes left out and the rest fitted from a neutral guess, the left-out push has a mean error of 14, 6, 1, 1, 6 and 6 mm. The 14 mm case is the first push of video 1; the rest of that video then goes wrong as well (68 mm). With a whole video left out: about 6 mm for video 2, 5 to 22 mm for video 3, 28 to 200 mm for video 1, depending on the fit.

**What is wrong with it.**
- Pushing a block from behind is unstable: 1 mm in the start pose or centre of mass can grow to centimetres, and later pushes then miss. A test video with such a push can go wrong.
- Support points, centre of mass and slope are effective values that fit the motion, not measurements.
- The block cannot tip, lift or fall off the table. Friction does not depend on speed or place.
- The given masks are 1 to 3 mm off when the arm hides most of the block, and the camera is up to 25 ms off the robot clock. The simulator does not imitate either.
- The renderer simplifies the arm, its cable, the light and the unseen part of the room.
