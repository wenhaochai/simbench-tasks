# Elastic band and SO-101 arm: how the simulator works

**Run:** `python sim.py IN OUT [--render]`. About 15 s, with `--render` about 60 s, one thread. The engine is `band.c` (own code, called through ctypes); `libband.so` / `libband_generic.so` are its builds (`build.sh`), and it is compiled on the fly if neither loads.

**Steps**
1. `scene.py`: calibrated fisheye camera, table plane, wall, three pillars, arm kinematics (`calib.txt`). Joint angles and gripper opening pose the robot links. That is their only use.
2. `start.py`: from `first.png` and `mask_band.png`, fits a closed curve on the table plus the lean of the strip, for a band of known length and width. This is the start state; parts hidden by the arm are guessed as a smooth bridge.
3. `band.c`: one run from first to last frame. The band is a thin-shell ribbon of 80 x 5 particles (small-step XPBD, 0.2 ms): stretch, shear and width springs, bending with internal friction (so that it keeps the shape it lies in and forgets it when bent), gravity, air drag, damping. Contact with Coulomb friction against table, wall, pillars, both fingers, gripper body and camera tray. The robot acts on the band only through these contacts: the grasp is the band squeezed between two finger shapes, and it slips or falls if the squeeze or friction is not enough (try an open gripper). No attachment, no path correction, no branch on the gripper value, no choice between runs.
4. `masks.npz`: visible part of the band by z-buffer against robot and pillars. `render.py` draws the same state: `camera.mp4` in the recorded view (background = first frame with arm and band painted out), `novel.mp4` from the side. Cables and loose threads are drawn only; they have no physics.

**What was fitted, and to what**
- To the three dev videos by hand-clicked points and bundle adjustment: camera, table/wall/pillar positions, joint zero offsets, wrist roll zero, gripper angle scale, a 30 ms delay between joint log and picture. Residual about 0.5 px for the static scene, 1-4 px for the robot.
- To the dev band masks by random/evolutionary search: band length, width, mass, stiffnesses, damping, friction coefficients, internal friction, and shape of the finger pads. The search scored each set on repeated runs with small random changes of start position, timing and joint angles, to avoid sets that work by luck.
- Dev score (`score.py`): skill 0.844, mean error 9.5 / 9.9 / 13.1 px. The same three videos were used for tuning, so expect less on new ones. With random disturbances (start 5 mm, timing 30 ms, joints 0.4 degrees, one standard deviation each) the skill is about 0.82, and the band ended on the pillars in all 72 such runs.

**What is wrong with it**
- In the first half second of the lift the real loop turns with the gripper sooner than ours, which lags and swings (20-40 px for a few frames). A stiffer band fixes this but then misses the first pillar in dev 1, so the bending model is not right.
- Where the loop catches the first pillar is sensitive. Depth along the pillar can be off by 1 cm until the band is stretched. With an unlucky start the loop could miss a pillar.
- The joint log jitters by up to 40 ms against the pictures; that cannot be removed and costs some px in fast motion.
- Robot shape is modelled by hand from the pictures: finger pads are flat and rigid; real ones are ribbed and give a little.
- The band shifts by a few mm in the first half second, before it is touched, while the fitted start shape settles; the real one lies still.
- The band is uniform. The real one has a seam, frayed edges and local twists that we do not model. Strands do not collide with each other.
- Some fitted numbers (stretch stiffness, drag, friction of the pads) are effective values, not measurements.
