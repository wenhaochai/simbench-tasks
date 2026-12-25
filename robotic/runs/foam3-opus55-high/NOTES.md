# Foam-box tipping simulator: notes

**How it works.** `sim.py` builds a MuJoCo scene (`scene.py`) and runs one simulation from the first frame to the last.
* **Robot**: each WidowX AI arm is a 6-joint chain. I fitted the kinematics exactly to the recorded `joints -> hand`
  pairs (axes z, y, -y, -y, -z, x; link offsets in `scene.P`; error < 1e-12 m). The links are capsules, cylinders and boxes.
  The closed gripper is a body box with a finger "beak" in front of it. Each joint has a torque-limited PD servo with
  gravity compensation. The servo follows the recorded joint angle (cubic spline, plus feed-forward velocity and a small
  delay). The arms touch the box only through contact forces. The grippers stay closed, as recorded (opening ≈ 0).
* **Foam box**: one rigid free body, 0.327 x 0.340 x 0.118 m, built from cuboids: the outer block minus the central
  cavity, the two slits along the side walls, a notch in the −y wall where the left beak sits, and a notch at the +y top
  edge where the right beak presses. The only forces on it are gravity, contact (soft robot–foam contact, a stand-in for
  foam compliance) and Coulomb friction (elliptic cones) with the table and the arms.
* **Start state**: the box lies flat on the table. Its x, y and yaw come from a coarse fit of the box outline to
  `mask_foam.png` (IoU, robot pixels ignored). A fine fit follows: the rendered silhouette, cut-outs included, is matched
  to the mask by earth mover's distance, ignoring pixels near the rendered arms. Then the box settles for 0.3 s.
* **Output**: masks come from a numpy z-buffer rasterizer through the fitted camera, so the arms hide the box.
  `--render` uses MuJoCo/OpenGL (EGL when it works, else a software rasterizer). `camera.mp4` pastes the rendered
  robot+box over the first frame with the box and arms painted out. `novel.mp4` is a free side camera.

**What I fitted (all from the dev data, stored as constants).**
* Camera (pinhole, f = 310 px, centre at the middle of the image) and the left-arm base pose relative to the right arm.
  These come from 284 detections of the green LED on the right wrist (its offset on the link was fitted too) plus 16
  hand-annotated fingertip positions, ~1.5 px median residual.
* Box size from the flat first frames and the upright last frames of the three videos, by silhouette distance
  (~0.5 px per frame after the fit).
* Where the notches are: rough limits from where the fingertips rest before the box moves (the box doesn't move, so the
  fingers must sit in empty space) and from the slits seen in the images.
* Search on the three dev videos (random search, then an evolution strategy): exact notch and slit sizes, friction
  (foam–table ≈ 0.49, foam–robot ≈ 0.95), mass ≈ 0.22 kg, servo gains and torque limits, contact stiffness, a small
  left-base correction. Each candidate ran 5 times with the start pose shifted by a few mm / ~1°, and was scored by mean
  skill − 0.3·spread (+ a bonus for ending upright). This favours settings that are robust, not lucky.

**What is wrong with it.**
* The real insert has a more detailed shape and is compressible. Here it is a set of rigid cuboids with notches
  partly inferred, so whether and when the beak catches is sensitive to millimetres. The fitted parameters may partly
  make up for calibration errors.
* Dev results (`score.py`, 1 = perfect, 0 = static box): 0.52 overall (0.56 / 0.67 / 0.31). In videos 1 and 2 the
  box tips and stands up about 1–4 cm from the real spot; video 2 doesn't redo the real fall-back and re-tip. In
  video 3 the box is lifted ~20° and drops back, then gets pushed: the left beak lands on the wall top instead of in the
  notch. The outcome breaks if the box is placed ~1 cm off along the arm–arm axis, so expect worse results on
  other recordings.
* Arm shapes are rough primitives, so the pushes after the tip are only roughly right. The arms can push harder than
  the real ones probably can.
* The camera has no lens distortion model.
