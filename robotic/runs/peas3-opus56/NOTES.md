# Peas from box to tray: discrete-element simulator

**How it works.** `sim.py` reads the first frame, the region mask and the recorded joints. Every pea is one sphere (about 4500, 8.5 mm) in our own
discrete-element engine (`engine.c`, compiled to `engine*.so`; `build.sh` rebuilds it, and gcc is used if neither library loads). The forces on a pea are gravity,
normal spring-dashpot contact, Coulomb friction with a tangential spring, rolling resistance (real peas are flat and do not roll freely) and very weak air drag.
Box, tray and table are fixed triangles. The scoop (four triangles of an open pyramid) follows the forward kinematics of the arm from `joints`
(smooth spline between the 10 Hz samples, 10 ms steps) and acts on the peas only by contact. No pea is ever attached, steered or corrected.
Peas slower than 3 mm/s for 0.1 s sleep until something moving touches them, as in usual rigid-body engines (speed only). The gripper opening is not used.
There is one run, first frame to last. `masks.npz` is that run ray-cast through the calibrated camera with scoop, box and tray as occluders, then smoothed
like the given masks (close, open, 2 px margin at the blurred scoop rim). `scale.npz` is the mass of the peas lying in the tray below its rim.

**Start state.** The box is filled with peas that settle with no friction (a dense bed), cut at the height field seen in the first frame, then settled again with friction.
The height comes from the shadow that the scoop throws on the peas in `first.png` (one number, shrunk halfway to the dev mean).
The tray position is fitted to the tray part of `region.png`.

**Fitted on the dev videos.** Link offsets of the arm (reproduce `hand` exactly); camera pose, focal length and distortion, scoop shape,
lamp position, table height, box and tray size (joint fit to clicked corners and shadows, 1-3 px); friction, rolling resistance, start level and drawn pea size
(against the scale and the masks). Constants are in `scene.json` and `PAR` in `sim.py`. No video data is stored.

**Rendering.** `render.py` draws the simulated peas, scoop and arm with a shadow map. The static scene is coloured by projecting `first.png` of the same run
on the box, tray, carton and table; what the scoop hides there is painted in.

**Results on the dev videos.** Mean error 0.8 / 0.7 / 1.4 px (51-53 px if nothing moved), skill 0.981; scale error 12 / 5 / 33 g on average.
These videos were also used for fitting. About 90 s without and 280 s with `--render`, two runs at a time on two shared cores.

**What is wrong with it.**
- Real peas are flat and smaller; ours are fewer, larger spheres (each drawn as two smaller peas in the videos, looks only), so pile edges are coarse.
- The second scoop from the dented bed picks up too little, and the slow trickle while the scoop is held tilted is too weak:
  the tray ends 10-60 g light after the second pour. First pours are within about 25 g.
- The start height field has one free number; a very different heap in the box would not be captured.
- The arm in the videos is drawn as simple tubes and boxes, and the white bracket is only roughly shaped.
- In the novel view, surfaces the recorded camera never saw have a flat colour.
