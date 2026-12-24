# Rope pick-and-place simulator

**Run**: `python sim.py IN OUT [--render]`. One forward MuJoCo run, 1.5 ms step, from 0.4 s before the first frame to the last.

**How it works**
- `robot.py`: public SO-100 kinematics turns `joints`/`gripper` into poses of the gripper body and the moving jaw. These two bodies are the only things driven by `robot.npz` (pose and velocity prescribed, very large mass). Everything else on the arm is drawn, not simulated.
- `sim.py`: the rope is a chain of 25 capsules with ball joints (bending and twisting stiffness, damping, stiffer at the knots). It has four ellipsoid knots and two thicker frayed tails. The bead is a free body: a ring of 8 boxes threaded on the rope, so it slides until a knot stops it. Forces are gravity, elastic bending, and contact with friction (finger-rope, table-rope, table-bead, bead-rope, rope-rope). There is no weld, attachment, scripted grasp or test of the gripper value: a grasp holds only through jaw pressure and friction, and it can and does slip.
- `rope.py`: the start state. The rope template (fixed knot spacing, length scale free by a few %) is fitted to the silhouette in the first frame, assuming it lies on the table; the bead comes from its dark blob. The given mask is completed by comparing colours with a picture of the empty scene.
- `render.py`: a small software rasteriser (no GPU). It makes the masks (rope and bead minus what the robot hides) and the two videos.

**What was fitted on the dev videos**
- Camera pose, focal length and distortion, arm base pose, joint offsets and a small reach-dependent sag: bundle adjustment on the green finger marks, the paper corners and holes, with finger tips kept above the table. Median error about 1-2 px.
- Video lag against the joint log: about 0.06 s.
- Rope template (knot spacing, radii) and finger shape: from still frames.
- Contact, stiffness, friction and mass, plus a constant few-mm offset of the gripper: random search on the mask error over pick episodes of the three videos.
- `plate.png` is one still picture of the empty scene (temporal median, rope and gripper removed). It is used as background texture and to clean the first mask. No video frames or trajectories are stored.

**What is wrong with it**
- Grasps hang on 3-5 mm: the arm calibration and the height of the rope are about that good. When a simulated grasp fails or takes another part of the rope, the rest of that video is wrong. Dev score 0.40 (mean error 31, 42, 56 px against 68, 76, 72 px for a still rope), on videos also used for fitting, so expect less on new ones. Contact is chaotic: a small change in the start state moved one dev video from 38 to 56 px.
- Knots are rigid ellipsoids; real knots squash and catch on the finger edges.
- The rope's relaxed shape is taken from the first frame; real cord keeps new bends.
- Depth along the low camera's view is weakly known (1 px is about 2-3 mm).
- The robot is drawn from simple solids; the base in `camera.mp4` is part of the background picture and does not turn. In `novel.mp4`, granite the camera never saw is a repeated patch.
