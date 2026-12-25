# Peas and scoop simulator: notes

Run: `python sim.py IN OUT [--render]`. Without `--render` it runs in about 35 s per dev case; with it about 40 s (one CPU thread).

## How it works
- **Physics.** Each simulated pea is a rigid sphere (a "cluster" of about 11 real peas, radius 10 mm, mass 2.2 g, so the density matches dried peas). MuJoCo runs gravity, contact and friction (condim 6 for rolling friction, CG solver with 10 iterations, dt 2 ms). The box and the tray are static walls, the table is a plane.
- **Arm.** Only the scoop moves. It is a kinematic (mocap) body placed at the hand position plus a fixed tool offset, with the wrist orientation from a kinematic chain fitted to the recorded joints. The scoop is an open pan: floor, back wall, two side walls and a low front lip. Nothing is attached to it; a pea moves only through contact forces. No path is prescribed, the recorded gripper signal is not used, and nothing is replayed.
- **Start.** Clusters are placed on a grid (pitch 20.5 mm) over the box footprint wherever `mask_peas.png` shows peas, in 4 layers. A 0.6 s settle lets them come to rest before the arm moves.
- **Masks.** Each cluster is projected into the camera as a disk of 10 mm radius, then cut to `region.png`. The disk size gives roughly the silhouette coverage of the real peas.
- **Grams.** Clusters inside the tray floor rectangle, times 2.2 g each.
- **Render (`--render`).** `camera.mp4` is the first frame with the start peas inpainted, plus the scoop polygon and the pea disks. `novel.mp4` is a grey table with the box and tray as prisms, seen from a higher side view about 40° away.

## What was fitted (on /task/dev)
- Kinematic chain joints→hand: rms 6 µm against the hand positions.
- Camera: pitched pinhole fitted to the bracket: f = 284 px, pitch 1.08 rad, centre (0.709, 0.302, 0.315) m. Reprojection rms 4.8 px.
- Container floor rectangles: back-projected from the `region.png` outlines onto the floor.
- Scoop mount (orientation, tool offset, height offset) by random local search to maximise tray count and retained peas. The search used the dev cases, so this is a fit.
- Friction 0.35, rolling 0.001, cluster radius 10 mm (chosen to make the pile stack sensibly).

## Dev results (official scorer, `score.py`)
- Silhouette skill 0.859 overall (case errors 8.4, 8.0, 5.6 px against 51–53 px for "nothing moved").
- Grams: the simulated tray mass is too low. Final values are 99, 108 and 46 g against true 200, 209 and 300 g; MAE 53, 77 and 169 g.

## Known problems
- **Grams are under-predicted.** Too few clusters reach the tray (about 45 in case 1), so the pour transfers less than the real scoop. The mount was fitted for silhouette and tray count, not for grams, and it is probably not right for every pour.
- **Scoop geometry is a guess.** Its size, wall and lip heights are estimates. Its appearance in the video is a dark polygon, not a model of the real part.
- **Cluster coarseness.** A cluster stands for 11 peas, so the pile is blockier than the real one. Individual pea motion is not captured.
- **Renders are approximate.** The arm is not drawn (only the scoop), the camera background is the first frame with the start peas inpainted, and the novel view has no shading or shadows. The novel-view containers are simple prisms.
- **Camera fit** is from 9 bracket points, so the absolute position of the scene may be off by a few pixels.
