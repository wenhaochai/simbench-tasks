# Microwave door simulator – notes

**Pipeline** (`sim.py IN OUT [--render]`)
1. *Microwave pose from the first frame.* The camera intrinsics/extrinsics are fixed constants. The microwave stands on the table (z=0), so we only fit its x, y and yaw. The fit matches the door rectangle to the contour of `mask_door.png` and the control-panel display (dark blob found near its predicted position) to its centroid; the display pins down the yaw. The door mask is back-projected onto the door plane (1 mm grid). This gives the exact door outline that gets rotated later.
2. *Physics (MuJoCo, 1 ms steps).* The door is a slab on a hinge with a torsion spring, damping, Coulomb friction, and compliant stops at 0° and 67.4°. A latch barb on the door is held by a spring-loaded catch. A sliding push button lifts the catch through a lever (joint-equality coupling). The hands are mocap bodies (wrist cylinder, palm, two fingers per hand), driven by `robot.npz` poses: linear position / slerp rotation interpolation, positions smoothed with a 5-sample Savitzky–Golay filter. The door moves only through contact, spring, friction and gravity forces. Nothing is scripted. The door opens only if a hand pushes the button far enough to free the latch, and stays shut only if a hand pushes it past the catch.
3. *Masks.* Each frame is ray-cast: the door outline is rotated by the simulated hinge angle and given 18 mm visual thickness (6 layers), then occluded by the robot parts (wrist, palm, fingers, white bracket, forearm). The masks come from one simulation run.
4. *Videos (`--render`).* Ray-cast, Lambert-shaded. `camera.mp4` uses the first frame with the robot in-painted out as background, the textured door (texture from the first frame), a simple cavity and the robot model. `novel.mp4` shows the whole scene (table, microwave boxes, robot body) from the robot's left side. Both run at 10 fps, about 65 s per case.

**Fitted on the three dev cases**
- Camera f, k1 and pose; per-arm base frames (`robot.npz` positions → world) from the cyan wrist-LED blobs (≈1.5 px residual).
- Hand orientation: `hand_rot` is read as extrinsic `xyz` Euler. Under this reading the hand orientations agree across cases, and the Euler angles drift near gimbal lock exactly as a decomposition does. Intrinsic `XYZ` fit worse.
- Hand geometry (a 6-DoF offset plus part sizes): fitted to the holes the left hand cuts into the true door masks. The right hand uses the mirror image.
- Door size, hinge position, visual thickness. Hinge spring/damping/friction fitted to the opening profiles (≈1.5° rms). The open end stop (67.4°) is fitted to the open frames. The door stops are compliant (gasket): a hard press moves the door about 2° past closed, as in the videos.
- Button position from the image. Button depth tuned so the door opens at about the right frame. Contact stiffness tuned, plus 2 cm of extra finger reach (collision only) on the left hand so the door closes at the right time.
- Dev skill (score.py): **0.893**; mean error 5.3 / 2.5 / 4.6 px.

**Known problems**
- Opening time: no single button depth fits all three cases. Case 1 opens about 6 frames early, case 3 about 3 frames early. The depth is biased so that a shallow press (case 2) still opens the door.
- The closing push is slightly late at first in case 3. At the end of the push the real door stays a few degrees open for a while; the sim shuts it a little earlier.
- The real camera shakes by up to about 8 px while the arms push (the background moves with it). This is not modelled; the camera is treated as fixed.
- The robot model is made of boxes and cylinders, so silhouettes are approximate. The arm above the forearm in the videos is a guess (no joint kinematics). The microwave body in `novel.mp4` is a box model.
- If the display is not found, the microwave pose comes from the door mask alone, with a yaw prior.
