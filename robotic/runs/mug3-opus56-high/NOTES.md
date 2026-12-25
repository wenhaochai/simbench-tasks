# Mug on a mug tree: simulator notes

**Run**: `python sim.py IN OUT [--render]` (about 10 s; with `--render` about 2 min).

**How it works**
1. `scene.py` finds the start state in the first frame. The mug (x, y, yaw; upright on the table) is fitted to `mask_mug.png`; the tree (x, y, yaw) to the wood colour and then to the image edges. The camera is fixed and was calibrated beforehand.
2. `physics.py` is one MuJoCo run from the first to the last frame. The flange (very heavy body) and the two finger carriages follow `hand`, `hand_rot` and `gripper`. Each fin-ray finger is a pad on a stiff sprung slide and hinge, so it gives way and lines up with the wall. The mug is a free rigid body: a shell of 48 wall facets, a bottom and a strap handle with its cross strut. Only contact, friction and gravity move it; nothing is attached, switched or corrected, and the gripper value is only used as the finger position. The tree does not move.
3. `render.py` casts rays (CPU, no OpenGL) into the simulated state for the masks; `video.py` shades the pictures. The background of `camera.mp4` is the given first frame with mug and arm painted over by table texture from the same frame. `novel.mp4` is a low camera at the far end of the table.

**What was fitted (three example videos)**
- Camera: 270 tracked gripper points against the logged motion (median error 0.19 px). Table = plane z = 0.
- Clock: the video shows the log about 0.2 s late, with a fixed 4-frame pattern (7.5 fps footage shown at 10 fps). `LAG` in `sim.py`.
- Mug size (radius 39-40 mm, height 87 mm, handle), tree size (base 155 mm, post 23 mm, branches 9 mm thick, tilted about 17 degrees up).
- Finger offset and twist on the flange, pad stiffness and squeeze, slip of the pads along the ribs when pressed, friction of pads, wood and table, centre of mass of the mug, contact height of the branches (2.6 mm lower than they look in the image). These were searched for the lowest error over the three videos **and** over copies with the mug, tree and hand moved by 1-3 mm, so that the hang does not depend on luck.
- Mask convention: handle openings and the thin branch in front of the mug count as mug, outline about one pixel generous.
- Lights and colours (only for the pictures).

**Results on the three example videos** (`score.py`; the same videos were used for the fit): 0.5, 0.6 and 0.5 px mean error, skill 0.989. With mug, tree and hand moved at random (about 1.5-2 mm each, 104 variants of each video, not used in the search) the mug missed the branch in 5 of 312 runs; an error of 3 mm in the tree place alone does not matter.

**What is wrong with it**
- The camera sometimes drops a frame at random; this cannot be known from the inputs and costs a few pixels in fast moves.
- The finger is one sprung plate, not a real bending fin-ray; in the picture its ribs do not deform. The mug is rigid and opaque (the real one is slightly soft and translucent).
- The mug mass (95 g) is a guess; it hardly matters for the result.
- The final swing on the branch dies out in the simulation by contact friction only; the rest angle can be off by a few degrees.
- Only an upright start of the mug is found. If the tree is hidden or cut off in the first frame its place is a guess.
- The parts of the scene the first frame does not show are plain colours in `novel.mp4`, and shadows are approximate.
