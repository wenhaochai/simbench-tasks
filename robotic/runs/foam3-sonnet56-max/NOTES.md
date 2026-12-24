# Foam-piece tipping simulator

`python sim.py IN OUT [--render]`: about 5 s without `--render`, 30 s with it.

## How it works
1. **Kinematics** (`model.py`): 6-joint chain fitted to the recorded joints -> hand
   data (residual < 0.01 mm).
2. **Camera and bases**: pinhole with a radial term plus both base poses, fitted to
   finger tips, wrist cameras, status LEDs and table rails (median error 2-3 px).
   Focal length chosen as the one at which a rigid piece best explains its outlines.
3. **Start** (`observe.py`): position and heading of the flat piece fitted to
   `mask_foam.png`; the two through slots settle the quarter turn.
4. **Physics** (`physics.py`, MuJoCo): one free rigid body of boxes (slotted base,
   raised middle, walls, notch).  Arm links follow the recorded joints exactly
   (position and velocity set every 3 ms).  Only gravity, contact and friction move
   the piece.  One forward run; no attachment, correction or choice between runs.
   The gripper opening only moves the finger bodies.
5. **Drawing** (`render.py`, `video.py`): own z-buffer rasteriser.  `camera.mp4`
   uses a background made from `first.png` alone (arms and piece cut out, wood
   refilled with patches of visible wood); `novel.mp4` is a low view from the front.

## Fitted to the three examples (`params.json`)
Table height, friction, mass, size factors, contact softness, finger shape, the
three inner depths one camera cannot measure, and corrections of up to 2.5 cm and
3 degrees to each arm base.  Finger and base corrections apply **to the contact
model** (and the arms in `novel.mp4`); the camera view and mask occlusion use the
camera-fitted arms.  Search: CMA-ES on the task's error over shifted start poses;
the final set is the mean of two of the best.  Several values sit at or near the
edge of their search range: read them as effective values, not measurements.

## Results on the examples
`score.py` skill **0.71** (mean error 6.6 / 6.3 / 3.4 px; still box 19.9 / 19.1 /
17.7).  The piece ends standing in all three.  These videos were used for fitting,
so this flatters it.  Sensitivity, same videos: start shifted up to 1 cm and 2
degrees (9 cases), mean skill 0.69; arm bases nudged randomly by about 4 mm per
axis (24 cases), median 0.67, one in ten below 0.52, worst 0.23.

## What is wrong with it
- Real foam gives way under the pointed finger tips, which then hook it.  Here the
  piece is rigid and hooking is imitated by friction and soft contact, so whether
  the lift catches is **sensitive**: a small change can turn a clean tip into a
  slide or a fall back.
- Example 1: mid-run the real piece twists on its end; the simulated one stays
  nearly square until the arms bring the real one back.
- Example 2: the simulated piece hangs at about 60 degrees while the real one is
  already upright, and misses its later sag.
- Arms are infinitely stiff, so they can press into the piece with unrealistic force.
- Robot shape is hand-made from primitives (no meshes, no cables).
- Parts of the table hidden in the first frame are invented.
- One camera: table height and piece size are only fixed together through contact.
