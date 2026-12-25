# Tea-box door simulator: notes

## How it works
- **Camera.** A pinhole camera with radial k1, at height h above the table, with small pitch and roll, looking along +Y. It was calibrated from the box edges in the dev first frames. Focal length is not well determined by the box alone, so f=519 was chosen because it gave the best door-open overlap. The box height (0.30 m) sets the scale.
- **Start state** (`boxfit.py`). The box geometry (width, door rectangle, depth) is fixed. The box pose on the table (x, y, yaw) is fitted to `mask_door.png` of the first frame:
  - Candidate poses come from the 4 corners of the mask quad, plus a few typical poses.
  - Powell then maximises IoU between the rendered door front and the mask.
  - The door starts closed.
- **Physics** (`simcore.py`, MuJoCo, dt 2 ms).
  - The box is a free rigid body (mass, COM height) on a frictional table.
  - The upper door is a tilt-out bin hinged at its bottom front edge, with damping, joint friction, an open stop, and its COM placed behind the hinge so it self-closes when released early.
  - The rope handle is a rigid loop of 4 capsules on a ball joint with stiffness, sticking out of the door slot.
  - The robot is a 5-DoF arm plus two symmetric jaws, all driven by position actuators that follow `robot.npz` (joints, gripper). The arm uses gravity compensation and is limited by force and torque.
  - The robot touches only the box, door and rope through contacts (condim 6, friction). A grasp holds only through jaw contact and friction on the rope. Nothing is attached or scripted, and the gripper recording is used only as the jaw actuator target.
  - The sim settles for 0.5 s, then runs once from the first frame to the last.
- **Masks** (`sim.py`). For each frame, all geoms are rasterised with my own numpy z-buffer. The door mask is the visible part of the door front panel (including its thickness strip), so the robot and the box occlude it correctly.
- **Videos** (`video.py`).
  - `camera.mp4`: the first frame with the robot and door area inpainted. Box and door faces are re-textured from the first frame by projective mapping at their current pose. The robot is drawn as shaded geometry.
  - `novel.mp4`: the shaded scene from an elevated front-right viewpoint.

## What was fitted (on the 3 dev videos)
- Camera intrinsics and extrinsics, and the box/door dimensions, from box edges.
- Robot base position, pan offset, link lengths and joint offsets. These come from robot silhouettes in the dev frames, plus constraints that the jaws reach the rope at grasp and keep a rope length from the slot while pulling.
- Physics parameters, fitted by CMA-ES so the simulated box and door poses match per-frame poses that I tracked from the truth masks. The objective is robust: it averages over small perturbations of the robot base and box pose, so grasps don't depend on millimetre luck. The fitted parameters are: table friction, box mass and COM, door mass, COM, stop, damping and friction, jaw friction and force, gripper scale and offset, and rope stiffness and length.

## What is wrong with it
- **Overfitting.** Robot calibration and physics are fitted on only three short videos. With very different motions the grasp may fail or succeed differently than in reality. Under perturbations, about 80% of grasps still open the door.
- **Grasp detail.** The rope is a rigid loop, not a real rope. Grasps depend on jaw geometry that I guessed, not measured.
- **Box motion.** Box sliding and yaw are only roughly right; the final box pose is off by 1–4 cm or up to ~0.1 rad. The box tilting seen in one video (latch / magnet before the door opens) is not modelled: there is no latch.
- **Door mass.** The fitted door is implausibly light (about 40 g, at the lower bound), with strong hinge damping. Its motion is close to first-order: it follows the pull and recloses slowly. A heavier door with rescaled damping scored much worse, so the light door probably compensates for something that isn't modelled.
- **Final CMA stage.** The last fitting stage minimised the actual mask (EMD) error on the dev videos, averaged over small robot and box pose perturbations. Overfitting to the dev videos is therefore likely.
- **Camera.** Focal length is ambiguous, so depth scale errors move into the robot calibration.
- **Rendering.** The robot shape in the videos is approximate (capsules and boxes), and the inpainted background can smear near the robot's starting position.
