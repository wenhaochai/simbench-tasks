# Push-T simulator

## How it works
- **Camera** (`scene.py`): pinhole model fitted to the stick tip detected in the dev videos (median 0.9 px).
- **Block**: T prism, bar 16.2 x 4.3 cm, stem 11.8 x 4.3 cm, 3.1 cm high, fitted to the dev silhouettes. Start pose fitted to `mask_T.png` only.
- **Physics** (`push.c`, own planar engine, 0.4 ms steps): the block has 3 degrees of freedom (x, y, yaw). Forces: Coulomb table friction from gravity on 63 support points with non-uniform pressure; contact with the stick (a kinematic circle following `tip`) as spring-damper normal force and stick/slip Coulomb friction. Nothing else moves the block: one forward run, no corrections.
- `libpush.so` is built from `push.c` (rebuilt with gcc if it fails to load).

## What was fitted (CMA-ES on the 3 dev videos, `params.json`)
Table and stick friction, stick radius, tip offset, time lag, pressure distribution, tangential stiffness, a small linear correction of the tip position (camera/robot calibration), and the collision outline. The objective averaged over slightly perturbed start poses, to avoid fits that work only by luck.
The collision outline differs from the drawn one by a few mm. Table friction sits at the lower limit I allowed (0.25), so it is poorly determined.

## Accuracy, and what is wrong
- Dev error with the fitted parameters is about 0.06 of the "nothing moves" error (skill about 0.94). This is **training error**.
- **Expect much worse on new videos.** In leave-one-video-out tests (fit on two, run the third) the error was 0.25 to 0.55 (skill about 0.45 to 0.75). Those runs used the same parameters and objective, with fewer iterations.
- Pushing is sensitive: a near-miss or a corner contact can go the other way after a millimetre of difference, and the run then stays wrong. With start poses perturbed by 1.5 mm and 1 degree, mean dev error is about 0.12.
- The model is flat: no tipping or lifting, and the stick height is ignored.

## Rendering
- `camera.mp4`: flat-shaded block and arm drawn over `plate.png`, a **single static background image made from the dev videos** (median with block and robot masked out). It holds no motion.
- `novel.mp4`: a fully synthetic scene from the side.
- The arm is a stand-in: only the stick position is recorded, so joint angles, links and cable do not match the real UR arm. No shadows.
