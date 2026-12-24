# Rope simulator: how it works
`sim.py` fits the start state, runs one MuJoCo simulation, and writes `masks.npz` (and the two films with `--render`).

**Scene (`model.py`, `scene.py`).** SO-100 arm with the public link geometry. The arm joints follow the recorded `joints` (spline between the 10 Hz samples). The jaw is a real hinge driven by a spring motor with a force limit; its command is the recorded opening minus one constant (`squeeze`), at all times. The fingers are two convex wedges. The rope is a chain of 24 capsules with ball joints (bending spring + damping), four knots (ellipsoids, stiffer cord there) and two frayed ends. The black hex nut is a free rigid body made of six pieces with a hole; it slides on the cord and is stopped only by the knots.

**Forces on the rope.** Gravity, contact and friction with table, fingers and nut, and the rope's own elasticity. There are no attachments, no equality constraints, no scripted object motion, and no test of whether a grasp succeeded. If the friction does not hold, the rope falls.

**Start.** The rope curve, its direction (which end is which) and the nut position are fitted to `first.png` + `mask_rope.png` (silhouette + dark nut, least squares). After that nothing looks at an image. 0.4 s of settling runs before frame 0.

**Pictures.** `masks.npz`: camera rays cast against the simulated geoms. `camera.mp4`: simulated arm, rope and shadow over a background made at run time from the first frame, with the arm and rope removed and the hole filled from a rendered static scene. `novel.mp4`: everything rendered from the other side of the table. No video frames are stored.

# What was fitted (three dev videos)
- Camera (focal length, distortion, pose), joint offsets, gripper scale and a 0.05 s video delay: from the green stickers on the fingers and the paper's corners and holes. Stickers are matched to about 2-3 px. The paper came out nearer 192 x 269 mm than letter size.
- Rope length, knot places, radii and nut size: silhouettes of frames in which the rope lies still.
- Friction, stiffness, damping, masses, pad thickness, motor squeeze (`params.json`): random search on the mask error of seven dev segments (some restarted from later frames where the rope lies still), then the best few were compared on whole clips from slightly disturbed starts.

# What is wrong with it
- The outcome is sensitive: a grasp a few mm away changes how the rope swings and lands, so late frames can be far off even when the grasps are right. The parameters were tuned on the same three videos used for checking, so the dev score (about 0.46) is optimistic. With starts disturbed by about 1 mm the same parameters scored 0.37 on average.
- Masses and friction are effective values, not measured ones; paper and granite have the same friction. The paper does not move (in the videos its corner lifts a little).
- Knots are smooth ellipsoids and do not deform; the cord has no plastic set beyond a share of its start shape.
- The fingers do not collide with the table, because the calibrated tips reach a few mm below it when grasping.
- Arm shapes are simple boxes placed by eye; most cables are missing.
