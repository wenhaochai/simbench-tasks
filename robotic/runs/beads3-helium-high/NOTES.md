# Simulator Notes

## How it works
`sim.py` simulates the red bead bed as a collection of ~2,350 rigid spheres (`r = 2.8 mm`) driven solely by gravity, unilateral bead-table contact with Coulomb friction, pairwise bead-bead non-penetration with Coulomb friction, and swept brush-bead contact with Coulomb friction. `robot.npz` drives only the two brush poses (and their visual wrist/gripper bodies for occlusion and video rendering); beads move exclusively through contact and friction forces computed in the Gauss-Seidel position-based granular solver (`sim_core.c`, compiled to `sim_core.so`).

At frame 0, beads are placed in a slightly jittered hexagonal monolayer on the fitted table plane `z = z_table` inside `mask_beads.png` (tiny disconnected blobs far outside the bed, such as the ferrule red reflection in `dev/1`, are excluded). Each 0.1 s frame is advanced in 10 substeps with 75 alternating-direction Gauss-Seidel constraint iterations per substep using a spatial hash grid (`O(N)` per iteration). Each moving brush uses swept signed-side collision against its previous frame plane so beads never tunnel through the blade, while beads outside the blade width can spill around the ends. During frames where both brushes clear the table reach and bead velocities are below 0.5 mm/s, physics stepping is skipped naturally.

For `masks.npz`, beads are projected with the calibrated pinhole camera (`r_render = 2.3 mm`) and depth-occluded against convex hulls of both robot wrists, handles, ferrules, and bristle blades. With `--render`, MuJoCo renders `camera.mp4` (rendered at 299×224 to match the 4:3 webcam aspect ratio, then resized to 224×224) and `novel.mp4` (224×224 oblique viewpoint showing the table, brushes, and sweeping contact), with table color, back-projected black frame, 4 yellow markers, robot base brackets, smooth tapered handles, metallic ferrules, and cream/white bristles.

## What was calibrated and fitted (on `dev/1`, `dev/2`, `dev/3`)
- **Camera and dual-arm frames**: Detected yellow tape wraps on the moving brush handles (527+ frames across `dev/1..3`) showed the left and right `hand` poses live in separate arm frames separated by `t_LR ≈ [0.010, 0.581, -0.006]` m, and the camera is a 4:3 image resized to 224×224 (`fx ≈ 136.1`, `fy ≈ 181.4`, `cx = cy = 112`). Jointly fitting yellow tape reprojection and brush silhouette IoU (49 sweeping and parked frames) recovered the camera pose (`cam_pos ≈ [0.003, 0.306, 0.414]` m), brush mount rotation (`r_loc ≈ [0.9°, 0.9°, 2.7°]`), handle/ferrule dimensions, and confirmed the back-projected black frame is orthogonal to <0.5° (~0.33 m square).
- **Physical and geometric parameters**: Fitted via grid sweeps across `dev/1..3`: `z_table = -0.012 m`, `L_bristle = 0.058 m`, `hw = 0.054 m`, `ht = 0.008 m`, `r_bead = 0.0028 m`, `spacing_fac = 0.98`, `r_render = 0.0023 m`, `mu_bb = 0.80`, `mu_tbl = 0.90`, `mu_br = 0.80`, `bb_relax = 0.95`, `bb_iters = 75`, `vel_damp = 0.30`, `substeps = 10`, and contact blade offsets `off_r = [-0.008, -0.020, 0.0] m`, `off_l = [-0.008, +0.020, 0.0] m` in each hand frame (keeping visual occlusion and rendered brushes aligned to the video frame pose `occ_off_r/l`).

## Results on `dev/`
Scored with `/task/score.py`:
- `dev/1`: 1.6 px mean error (vs 14.5 px still)
- `dev/2`: 1.7 px mean error (vs 17.0 px still)
- `dev/3`: 1.9 px mean error (vs 18.2 px still)
- **Overall skill: 0.897**

Single-threaded runtimes: ~22–32 s per video without `--render` (limit 180 s); ~194–260 s per video with `--render` (limit 600 s).

## What is wrong / limitations
- **Monolayer approximation**: The solver constrains beads to 2D horizontal motion on the table plane; real beads can stack slightly into 2-layer ridges in front of the brush, causing simulated end areas to be ~8–15% larger than ground truth in dense piles.
- **No bristle slip-under**: Real flexible paint brush bristles occasionally let isolated beads pass underneath, leaving light scatter inside cleared regions; the rigid swept blade clears the interior completely.
- **Contact vs visual blade offset**: With zero per-arm contact offset (`off_r = off_l = occ_off`), the model reaches `skill = 0.769` on `dev`, with simulated piles stopping ~1.5–2 cm short of real pile edges along the sweep direction. Adding the fixed hand-frame offsets (`Δx = -0.010 m`, `Δy_r = -0.025 m`, `Δy_l = +0.015 m` relative to `occ_off`, giving `off_r = [-0.008, -0.020, 0.0]` and `off_l = [-0.008, +0.020, 0.0]`) lifts skill to `0.897`, which likely absorbs unmodeled bristle compliance, camera/hand calibration error, or pile-front geometry; if a test sweep moves in the opposite direction with the same brush, that directional offset could introduce ~1–2 cm error.
- **Thin residual trails**: Occasional 1-bead-wide horizontal streaks appear between adjacent sweeps (e.g., across the middle of the C) where simulated end-cap spill leaves beads right along the boundary between two passes.
- **Rendering simplifications**: `camera.mp4` and `novel.mp4` use simplified MuJoCo primitives without cast shadows (for single-thread CPU speed) or lighting gradients, and the brush wrist/arm stops at the forearm cylinder rather than showing the full 6-DOF robot arm.
