# Push-T simulator

`python sim.py IN OUT [--render]`. Files: `geometry.py` (camera, block, masks, start pose),
`physics.py` (engine), `model.py` (fitted numbers), `render.py`, `robot.py` (pictures),
`plate.png` (picture of the empty scene).

## How it works
* **Start**: pose (x, y, angle) fitted to `mask_T.png`. Nothing else in the run looks at an image.
* **Physics** (own engine, planar rigid body, 4 ms implicit steps, damped Newton):
  - the stick is a vertical cylinder moved as recorded; it touches the bar and stem through a
    stiff, critically damped unilateral spring with Coulomb friction;
  - the block's weight rests mainly on four "feet" near outer corners (as for a slightly warped
    block), with Coulomb friction at each; the loads obey statics (centre of pressure under the
    centre of mass);
  - the push acts above the table, so it tips load towards the push direction.
* **Masks**: the 3D T prism at the simulated pose, projected with the fitted camera.
* **Videos**: software z-buffer renderer; UR5e posed by inverse kinematics from the tip position.
  `camera.mp4` draws arm and block over `plate.png`; `novel.mp4` is a 3D room seen from the side.

## What was fitted (dev data only, before hand-in)
* Camera (from stick-tip pixels and silhouettes), T size (bar 160 x 42 mm, stem 118 x 42 mm,
  32 mm high), stick radius 12 mm. Silhouettes of known poses match to about 0.3 px.
* Physics: stick friction 0.19, table friction 0.13, push height 23 mm, contact stiffness, foot
  loads, centre of mass (within 3 mm of the middle), small stick offsets (under 1 mm).
* Arm base and tool length, from hand-marked points.
* `plate.png` is one still picture: the per-pixel median of dev frames with arm and block cut
  out. It is scenery for `camera.mp4` and the table texture of `novel.mp4`; it does not move and
  the physics and masks never read it.

## How good to expect it to be
On dev (fitted on these): skill 0.99, mean error 0.2 to 0.8 px per video. This is optimistic.
Fitting on two videos and testing on the third: 4 s windows err about 1.4 px; over the whole
video two cases err 0.5 and 2 px, one errs 35 px. Even this leans optimistic, because the same
folds were used to choose the form of the model.

Run time on one core: a few seconds without `--render`, about 2 to 3 minutes with it (very long
recordings are drawn without smoothing to stay inside the limit).

## What is wrong with it
* **Long pushes are touchy.** A centimetre of drift can turn a near miss of the stick into a hit
  (or the reverse); from then on the block is in the wrong place. This is the 35 px case.
* The foot loads are inferred from motion, not observed, and three videos constrain them weakly.
  Table friction is the least certain number.
* Planar only: the block cannot tip over, be lifted or fall off the table, and the table has no
  edge. A very fast hit slides it arbitrarily far. Only the stick touches it, not the arm.
* The arm is an approximation (a few pixels off, simple shapes and lighting, no logos, only soft
  stand-in shadows); its wrist angle and cable are fixed by rule, not measured.
* Outside the recorded camera's view, `novel.mp4` shows an invented room.
