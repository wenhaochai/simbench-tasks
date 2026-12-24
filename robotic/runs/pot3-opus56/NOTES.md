# Pot, stove, sink: how the simulator works
**Run.** `sim.py` (1) fits the pot's start position and turn to `first.png` + `mask_pot.png` (outline and wood/blue colouring), (2) runs one MuJoCo simulation from first to last frame, (3) draws the pot, fingers, hand and counter edge with a small z-buffer renderer to get the visible pot. `--render` adds both videos (`render.py`, `look.py`); drawing never feeds back into the physics. Units: 0.1 m, kg, s; 1 ms steps.

**Physics.** The pot is a free rigid body: 28 wall boxes, a base and two handles. Gravity, contact and friction are the only things acting on it. There is no attachment, no path correction, and no test of whether a grasp worked. The robot base follows the logged position (linear between samples). Two linked fingers are driven towards the logged opening, slightly over-closed (`squeeze`), with a limited force, so the pot wall stops them. Each finger has a rubber inner face (high friction) and a hard plastic back and rounded tip (low friction). Counter, raised hob and sink cavity are fixed bodies.

**Fitted on the three dev videos**
- Camera, pot size, counter/hob height: least squares on six screws of the hand tracked through all frames and on pot outlines (at rest and carried). `camera.txt` is the result. Assumes the logged angles are degrees/100, i.e. the tool is tilted 20 degrees.
- Finger position and shape: first by overlay on the pictures, then refined with the contact parameters.
- Friction, finger force, wall thickness, sink depth, fingertip rounding and small geometry corrections: random/evolutionary search on the mask error of all three episodes, with the start pose disturbed so that lucky single runs are not chosen. The score below is therefore on the data used for fitting.
- Hand-set, not fitted: pot mass 0.25 kg, camera delay 0.1 frame.

**Result on dev:** skill 0.975; mean error 2.3 / 0.8 / 0.6 px (50.3 / 68.8 / 26.2 px if nothing moved). About 20 s without `--render`, 40-50 s with it, on a busy machine.
Changed motions (from episode 2): never closing, passing 0.5 to the left or 0.4 too high leaves the pot on the hob; opening in mid-air drops it on the counter.

**What is wrong with it**
- Episode 1 has a sensitive event: the finger comes down on the handle/rim and the pot squirts away. With start errors of about 1.5-4 mm and 2 degrees, 6 of 7 runs went the right way; the seventh missed the later grasp (49 px mean error). A similar event in a test video can go wrong. The pot's turn after that shove is also not right.
- Release: the real pot leaves the fingers slightly earlier and tilts while falling; ours falls later and straighter (up to about 9 px for one frame). In episode 1 the real pot ends leaning in the sink, ours ends flat.
- The log and the video drift by up to about 0.4 frame; we use one constant delay (1-3 px while carrying).
- The arm is a perfect follower: no give when it presses on something. The sink has a flat floor and straight walls, with no drain.
- Pictures: hand and arm are simple shapes, the arm above the hand is guessed and does not bend, and whatever the pot and robot hide in `first.png` is painted in. In `novel.mp4`, surfaces the camera never saw have plain colours.
