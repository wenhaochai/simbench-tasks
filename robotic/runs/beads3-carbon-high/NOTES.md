# Dual-Arm Granular Bead-Sweeping Simulator

## How the Simulator Works
- **3D Scene & Kinematics (`sim.py`)**: Two 6-DOF AgileX Piper arms are mounted coplanar on
  the table plane $Z=0$, with the Left Arm base at world origin $(0,0,0)$ and the Right Arm
  base at $(t_{WR}, \text{yaw}_R)$. Each gripper holds a rigid flat paintbrush handle/ferrule
  fixed in the recorded hand pose `(hand, hand_rot)` from `robot.npz`. Intermediate arm joint
  positions (`J1..J5`) are evaluated from `joints` via 6-DOF Product-of-Exponentials (PoE) FK.
- **Start State ($t_0$)**: From `mask_beads.png` (filtering isolated frame-0 specular reflections
  on the 3D brush ferrules), the simulator populates ~1,800 3D cylindrical craft beads
  ($r = 2.7\text{ mm}, h = 4.5\text{ mm}, m = 0.5\text{ g}$) on $Z = h/2$ and settles the packing on
  the bare table to zero-velocity static DEM equilibrium at $t_0$.
- **Compliant Bristle Ribbon & 3D Granular DEM (`_sim_core.cpp`)**: One continuous forward run
  integrates from `t[0]` to `t[-1]` ($\Delta t \le 2\text{ ms}$ substeps) using physical forces only:
  - *Elastic bristle mechanics*: Each brush's bristle bundle is modeled by $M=25$ laterally
    coupled 3D cantilever nodes ($k_{\text{bend}}, c_{\text{bend}}$) with curved-elastica table
    heel bending (`elastica_blend`), vertical-compression lateral splay (`splay_alpha`),
    bristle-table Coulomb friction, and inextensible chord clamping.
  - *Brush-bead & bead-bead DEM*: Adjacent filaments form a continuous triangulated ribbon
    tapering from ferrule half-thickness $r_{\text{root}} = 4.0\text{ mm}$ to chisel tip $r_{\text{tip}}$.
    Exact closest-point-on-triangle contact applies viscoelastic normal + Coulomb tangential
    forces to beads and equal-and-opposite Newton-3rd-law reactions to bristle nodes. A 2D
    spatial hash resolves 3D bead-bead viscoelastic normal and Coulomb frictional contacts.
  - *Table support & friction*: Beads move under gravity, viscoelastic table normal support,
    exact implicit static/kinetic Coulomb table friction ($\mu_{\text{table}}$), and rolling drag.
- **Occlusion & 3D Rendering (`_render_3d.cpp`)**:
  - `masks.npz`: Projects 3D beads through the rectilinear pinhole camera (`2x2` supersampled +
    sensor PSF threshold) and subtracts frustum-clipped 3D triangles of both robot arms, wrist
    brackets, grippers, handles/ferrules, and deflected bristles (`z_near = 0.15 m`).
  - `--render`: A C++ `2x2`-SSAA (`448x448 -> 224x224`) Z-buffer renderer shades the 3D arms,
    brushes, flexing bristles, soft table drop shadows, and 3D beads over a clean background
    reconstructed from `first.png` (`camera.mp4`) and from an elevated oblique 3D viewpoint
    (`novel.mp4`, 10 fps H.264).

## What Was Fitted
- **Kinematics & Camera**: 6-DOF PoE screw axes fitted solely to `(joints, hand, hand_rot)`
  (`0.16 mm` accuracy); rectilinear pinhole camera ($f = 194.3\text{ px}$, $(c_x, c_y) = (130.6, 120.8)$,
  $27.5^\circ$ nadir tilt), target square, and Right-Arm base pose $(t_{WR}, \text{yaw}_R)$
  calibrated from multi-frame table geometry and brush poses on `dev/1..3`.
- **Brush Mounts, Material & PSF**: Gripper jaw offsets/angles, brush widths ($\approx 112\text{--}119\text{ mm}$)
  and bristle lengths ($\approx 44\text{--}47\text{ mm}$), elastica/splay coefficients, DEM stiffness
  and Coulomb friction, and camera PSF threshold fitted via pattern search on `dev/1..3`.

## What Is Wrong With It
- **Single-segment elastica bristles**: Modeling each filament with one compliant tip node and
  heel-blend kinematics captures primary bending and splay, but misses higher-order S-curve
  buckling, wet/clumped bristle hysteresis, and hair gaps that occasionally leak stray beads.
- **3D translation without full 6-DOF bead tumbling**: Beads interact in 3D with cylindrical
  height anisotropy rather than integrating full 3D rotational inertia and hollow-core
  interlocking, mildly smoothing single-bead scatter trails and multi-layer pile edges.
- **Simplified CAD & lighting**: Robot links, wrist brackets, and shadows use analytic
  cylinders/frustums and a single softbox light direction rather than textured CAD meshes.
