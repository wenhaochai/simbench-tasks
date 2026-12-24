# Rope simulator
**Run.** `sim.py`: start state (`startfit.py`) → MuJoCo simulation (`physics.py`) → silhouettes and videos by an own numpy ray caster (`render.py`, `video.py`; no OpenGL needed). About 1 min without `--render`, 4-6 min with it.

**Physics.** The arm is the public SO-100 kinematic chain. Joint positions and velocities follow `robot.npz` (monotone cubic interpolation); the two fingers are rigid convex bodies. The rope is a chain of 32 capsules with ball joints (bending stiffness, damping, internal dry friction so that it keeps bends), four knots and thicker frayed ends. The bead is a free hexagonal ring of six boxes threaded on the rope: it slides between the inner knots by contact alone. All contacts (fingers, table, bead, rope) are solved with elliptic Coulomb friction, 1 ms steps. The rope and bead are never attached, moved or corrected by any rule: a grasp holds only by finger friction and by a knot jamming between the fingers. One run gives the masks and both videos. If the integration diverges, the same model is run again with half the step.

**Fitted on the three dev videos.**
- Camera (focal length, lens distortion, pose), joint zero offsets, gripper scale, video delay (~45 ms): from the green finger pads, the sheet (corners, holes) and the fact that the finger tips reach the table when grasping.
- Rope layout and sizes (length, knot spacing, radii, bead size) from still frames; finger outline from rectified views.
- Contact and material values (friction, bending, masses, contact softness, effective finger length and small arm offsets): by hand and by random search on the mask error.

**Start state.** The mask is completed by colour (it is ragged), then the rope centre line on the table (length fixed) and the bead position are fitted to it, both rope directions tried.

**Rendering.** The background comes only from the given `first.png`: rope and arm are painted out and the table, sheet and walls are used as textured planes; for the novel view, table areas never seen by the camera are filled with mirrored granite. No dev frames are stored.

**What is wrong with it.**
- Calibration is good to 1-3 px on the fingers but some mm in depth. Grasps decide everything afterwards, so a small error can turn a hold into a miss or a grip at another place along the rope.
- In dev 1 and dev 2 the second grasp is missed: the rope stays on the sheet while the real one is lifted. The first grasps and dev 3 are followed.
- Fingers are rigid and slightly too long: the extra length stands in for finger flex and squashing of knots.
- Knots are spheres, the frayed ends are capsules, the rope has no contact with itself, the sheet is flat.
- Parameters were chosen on the same three videos that they are scored on, (skill 0.605 there, in-sample), so expect a lower score on new ones. The motion is chaotic after a drop.
- Arm links behind the gripper and the base are simple boxes; no motion blur.
