# AgileX Piper 3-Cup Stacking Simulator — Notes

## How It Works
`sim.py` runs a single deterministic **MuJoCo 4.2.0** rigid-body physics rollout (`dt = 0.002 s`, 50 substeps per 10 fps video frame, `implicitfast` integrator, elliptic friction cone, 60 iterations, single CPU thread).

1. **First-frame state fitting (`fit_initial_cups`)**: Fits the `(x, y)` positions of three identical upside-down frustum cups on the table (`z = Z_TABLE`) purely from `IN/mask_cups.png`. It generates two candidate seeds—connected components / morphological-erosion peaks (falling back to k-means) and greedy single-cup template subtraction—then refines all three poses jointly with Nelder-Mead against the union-mask IoU with a soft non-overlap penalty.
2. **Robot actuation**: The 6-DOF AgileX Piper arm uses its exact Modified DH kinematics (`d1=0.123`, `a2=0.28503`, `a3=-0.021984`, `d4=0.25075`, `d6=0.091`, offsets `-172.22°`, `-102.78°`), matching recorded `hand` to `0.07 mm` mean and `hand_rot` (extrinsic `xyz` Euler) to `0.009°`. Arm joints and the symmetrically coupled parallel-jaw gripper (`<equality><joint joint1="gf_l" joint2="gf_r"/></equality>`) are driven exclusively by linearly interpolated `joints` and `gripper` from `robot.npz` via PD position actuators (`gravcomp="1"` on arm links only so joint tracking matches `robot.npz` without sag).
3. **Contact-only object motion**: Each cup is a 6-DOF `freejoint` body with a 32-sided closed convex frustum collision mesh and full gravity (`-9.81 m/s²`). Grasps, centering, transport, release, and stacking arise purely from normal contact force and sliding/torsional friction (`condim="4"`) between the tapered gripper finger meshes, cups, and table. There are no weld/attach constraints, grasp rules, state overrides, or video replays.
4. **Masks & rendering**: `OUT/masks.npz` is extracted from MuJoCo's segmentation renderer (`main_cam`, `bool (len(t), 480, 640)`), naturally including occlusion by the robot wrist, rail, RealSense D435i camera, bracket, and fingers. With `--render`, `OUT/camera.mp4` and `OUT/novel.mp4` (3/4 studio view) are rendered procedurally with woven cloth and ceramic tile textures generated in memory (`OUT/_tex`, cleaned up on exit) at 640×480, 10 fps.

## What Was Fitted (from `/task/dev/{1,2,3}`)
- **Camera** (fixed pinhole, `cx=320, cy=240`): `f=689.25 px` (consistent with orthogonal tape vanishing points: `694.3 px`), `pos=[0.6059, 0.0070, 0.6551] m`, tilted ~22° toward the arm base. Jointly calibrated from 8 fingertip observations on open-gripper frames and 9 isolated cup silhouettes.
- **Table & scene**: `Z_TABLE=-0.00307 m`, black tape frame `x∈[0.408, 0.570]`, `y∈[-0.122, 0.129]`, table edge `y=0.290 m`.
- **Cup geometry**: `R_bot=44.04 mm`, `R_top=31.49 mm`, `H=106.40 mm`, mass `14 g`.
- **Gripper & friction**: Tapered finger mesh (`z∈[0.052, 0.142] m`, tip thickness `4.2 mm`, pad `x_shift=-0.016 m`, `JAW_PAD_OFFSET=0.0005 m`), `table` friction `0.28` (`priority="1"` so paper rims slide and self-center on the cloth instead of tipping), `finger` friction `1.8` (`priority="2"`), `cup` friction `1.25`.

## Dev Results (`score.py`)
- `dev/1`: **4.8 px** (nothing moved: 64.8 px) | `dev/2`: **4.0 px** (63.0 px) | `dev/3`: **4.9 px** (62.7 px) | **skill = 0.928**
- Single-thread runtime: **5.2–5.5 s** without `--render` (limit 60 s), **34.8–36.4 s** with `--render` (limit 600 s).
- Sanity tests: open-gripper trajectory leaves cups near start (end-vs-init IoU `0.903`, no fake grasp); truncated 120-frame input matches length; synthetic separated/touching/rotated cup layouts fit with IoU `0.985–0.999`.

## Known Limitations
- **Rigid cups & simplified wrist occlusion**: Real cups flex slightly under pinch; the wrist camera, bracket, and cable are modeled as simple rigid boxes (cable omitted), causing ~3–5 px residual errors during heavy occlusion.
- **Small placement offset**: Placed cups sit ~5–8 mm closer to the base (`-X`) and slightly `-Y` than reality in some grasps due to minor finger-pad curvature and cup-tilt differences.
- **Lighting & appearance**: Procedural shading matches scene geometry and shadows cleanly, but is more stylized than the real RGB video (e.g., flat cloth color, sharp shadow edges, no lens distortion or motion blur).
- **Large perturbations**: Because the cups are tapered and unattached, severe uncalibrated changes in cup size, surface friction, or grasp depth beyond the finger pad span (`x_shift=-0.016 m ± 12 mm`) could cause slipping.
