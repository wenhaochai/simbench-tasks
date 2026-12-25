# Towel folding simulator

**How it works.** `sim.py` runs one forward simulation from the first frame to the last and draws it.
- *Robot* (`robot.py`): forward kinematics of the YAM arm, recovered from `joints -> hand` (error < 1e-9 m). Recorded joints and gripper move rigid convex bodies (two jaws, jaw mounts, palm per arm) and nothing else. The table stops a hand that would go below it.
- *Towel* (`towel.py`, `cloth.c`): the outline of `mask_towel.png` is projected onto the table and meshed (8 mm grid, about 4000 points); this flat shape is the rest shape. Own XPBD engine, 0.5 ms steps: gravity, air drag, stretch / compression / shear / bending, contact with Coulomb friction against table, robot bodies and the towel itself. While cloth and nearby bodies are at rest the state is kept until a body moves.
- *Grasp*: no attachment, no grasp test; the gripper signal only moves the jaws. Closing jaws push the cloth together by friction, it buckles between them and is held only while they squeeze it. With the gripper kept open the towel only gets wrinkles (tested).
- *Pictures* (`render.py`, `armgeo.py`, `raster.c`): z-buffer renderer, recorded camera with lens distortion. `masks.npz` = towel where nothing is in front of it. The towel texture is `first.png`; `table.png` is one still of the empty table (made from the dev videos) for what towel and arms hide in the first frame. `novel.mp4` looks from the front left. The camera cables are drawn as elastic rods.
- `cloth.so` / `cloth_base.so` (with / without AVX2) come from `build.sh`; if neither loads, `towel.py` compiles them.

**What was fitted (three dev videos).**
- Camera, right base, joint zero offsets, time shift (-0.3 frames): bundle adjustment on about 2000 point tracks on the arms (median error 0.6 px). Roll of the right wrist, jaw shape, cables, arm height: silhouettes of the arms. Lamp: shadows.
- Material, friction and pressing depth (`PAR` in `towel.py`, `PRESS`, `SQUEEZE`, `GAP` in `robot.py`): random searches with about 150 runs per video; the values are the middle of the region where all grasps hold, not the best single run. Table friction 0.9, fingers 1.05, thickness 2.9 mm, 430 g/m2.
- Dev skill 0.92 (mean error 0.7 / 0.9 / 1.2 px). These videos were used for the fit. With all parameters jittered by some 5-20 %: median 0.92, in 2 of 14 runs one of the three grasps failed.

**What is wrong with it.**
- Whether a grasp holds depends on tenths of a millimetre of pressing depth. The jaws are rigid, the real ones flex. The collision bodies sit 4.5 mm lower than the drawn arms (`PRESS`) so that contact does not depend on calibration errors.
- The closing jaws pull the whole sheet about 1 cm too far; small wrinkles and the exact place of the folded corner are not predicted, only the large shape. Folds are somewhat too sharp, and gathered cloth can stay up where the real towel sinks down.
- The fitted parameters are effective values, not measured ones: several combinations fit equally well.
- Towel printed on both sides with the same picture; arms are simplified shapes, some cables, screws and the lamps on the arm are missing.
