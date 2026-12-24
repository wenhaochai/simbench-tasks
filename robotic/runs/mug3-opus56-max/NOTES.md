# Mug on the tree: notes

**How it works.** `fit.py` finds the start state in the first frame, `physics.py` runs one MuJoCo simulation (1 ms steps), `masks.py` draws the mug's silhouette, `render.py` draws the videos.
- The log moves the six arm joints and the two finger slides, nothing else.
- The mug is a free rigid body (32 wall plates, bottom, strap handle). Only gravity, contact and friction act on it. Nothing attaches it, corrects its path or judges the grasp from the recorded opening.
- Each soft finger is two spring-damper hinges. The grip force is what the bent fingers push back with, so the mug can slip, roll or drop.
- Tree and table do not move.
- `camera.mp4`: the first frame with mug and robot painted out is the background; robot, mug and shadows are rendered from the simulation. `novel.mp4` is a full 3D scene; its table texture comes from the first frame.

**What I fitted, on the three dev videos**
- Camera, from tracked gripper points (median error 0.5 px). Images lag the log by about 0.2 s, in a pattern that repeats every 4 frames.
- Shape of mug and tree, from masks and frames.
- Friction, finger stiffness and finger offsets, by a search on the mask error after the grasp that also punished missed hangs. Then mat height, handle reach and branch height by hand (1.5 to 2 mm each), to match the pose in the hand and widen the hang margin.
- Per run, only the start poses are fitted, to the first frame: mug from its mask, tree from its colour.

**Result on dev:** 1.1 / 0.8 / 0.7 px, skill 0.983. These are the videos I tuned on, so expect less on new ones.

**What is wrong with it**
- The hang is a close call: in two of three videos the branch enters near the edge of the handle opening. It still works with the tree moved 4.5 mm to the bad side and misses at 6 mm. With random start errors (about 2.4 mm, 3 degrees) 59 of 60 runs hung.
- Largest error: the swing just after release (7 to 9 px for about 1 s in video 1).
- The mug sits about 2 mm too low in the hand, and in video 2 about 7 degrees turned.
- Camera and tree model disagree by about 1.5 px between the two tree positions. Lens distortion is not modelled; a small fitted tilt of the tree hides part of it.
- Friction values are effective numbers; the mug's mass (75 g) is a guess.
- The arm follows the log whatever it hits: it can press the mug several mm into the mat, or shoot it away when it jams it against the tree. The mat has no edge to fall off.
- The label masks count the handle openings and the branch in front of the mug as mug. I copy that in `masks.npz` only; physics and videos have real openings.
- On a slow machine the drawing quality drops to stay in time; without EGL a plain software renderer is used.
