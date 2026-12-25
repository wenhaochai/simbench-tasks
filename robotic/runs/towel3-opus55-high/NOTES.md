# Towel simulator – notes

## How it works
* `sim.py IN OUT [--render]` builds one MuJoCo (4.2) model and runs it once (no retries, no run selection).
* **Towel**: `flexcomp type="direct" dim=2` triangle mesh (~0.025 m spacing, ~550 vertices) with 2-D
  elasticity (Young, Poisson, thickness; membrane+bending), damping, gravity, friction contacts with table,
  fingers and robot links (no self-collision: it made pinch grasps squeeze the cloth out and lowered dev skill). Discrete integrator, CG solver, elliptic cones, impratio 10.
* **Start state** (fitted to the first frame only): the towel mask contour is back-projected onto the table plane,
  `minAreaRect` gives four corners, a Coons-patch grid is laid flat on the table at z = cloth radius.
* **Robots**: two YAM arms. Arm joints are driven kinematically from `robot.npz` (cubic-spline of the joint
  angles, written to qpos/qvel every substep). Fingers are position-servoed slides whose target is
  `half_open(gripper command)`; with limited force (40 N) they squeeze the cloth, so a grasp only exists
  if contact + friction hold the cloth. Recorded gripper values are used only as the actuator command.
  For contact stability the hand has a preloaded axial spring (compliant wrist) and each finger a small
  preloaded axial spring, so fingertips pressing on the table don't tunnel/explode and both fingers touch down.
* **Masks**: own z-buffer rasteriser (numpy) of towel triangles + robot geometry with the fitted camera;
  towel pixels not occluded by robot geometry form the mask (all frames of the single run).
* **Render**: camera view = first frame with towel and robots inpainted as background, towel textured with
  its first-frame appearance (per-vertex UV), simple Lambert shading, robots as flat-shaded primitives.
  Novel view = synthetic table from a second viewpoint, same simulated geometry.

## What was fitted (on the dev data)
* YAM forward kinematics: product-of-exponentials (joint axes/points) fitted to `joints`→`hand`; exact (RMS 1e-16 m).
* Camera (pinhole, f≈365 px) and both arm base poses (x, y, yaw; z = 0) from hand-annotated gripper positions
  in dev frames + towel corners (towel known to lie on the plane); left base refined ~3 cm by matching
  visible fingertips. Base poses are stored in `params.json` and assumed identical for test runs.
* Finger geometry (opening width, length, triangular plates) from closeups in the videos.
* Visual gripper geometry (3 boxes + one camera-cable loop per arm, modelled as a rigid tube along a
  circular arc): fitted by annealing silhouette overlap against (a) the robot's occlusion of the towel in dev
  frames where the towel is still and (b) dark (black-part) pixels around the grippers in all dev frames.
  Used only for images/masks, not for contact. (The left cable shrank to nothing in the fit.)
* Cloth/contact parameters (mass 0.25 kg, E·t, bending, friction, grip force, finger servo gain) tuned by
  dev EMD skill, judged over several numerical perturbations because the outcome is chaotic.
  Dev skill: 0.86 for the shipped run; mean ≈0.83 over perturbed runs (grid spacing, timestep, mass).

## What is wrong / limitations
* Robot geometry is approximate (boxes/cylinders). The real camera cable is flexible and hangs by gravity, but
  here it is rigid (a gravity-driven cable chain did not fit better), and the left arm has none.
* Grasps are marginal: whether the edge gets pinched depends on mm-scale finger/table/cloth geometry,
  so small changes (grid spacing, timestep) change the result (dev skill varies ~±0.05).
* Camera/base calibration error is a few pixels (≈5–8 px at the grippers), i.e. ~1 cm on the table.
* Cloth is coarse (2.5 cm triangles), with a cloth radius of 4.5 mm; fold thickness and small wrinkles are off;
  folded layers can interpenetrate (self-collision off).
* Pressing down with an open gripper and then lifting it (a "hold") can drag the towel a few cm in the sim:
  the pointed fingertip gets pushed into the cloth layer and hooks it. Real towels don't move here.
  Every fix I tried (blunt tips, finger–table margin, stiffer table contact, low-friction tips) made grasps
  or the overall dev score worse.
* The recorded hand reaches up to 1.5 cm below z=0 (left arm), so the table, the base heights or the
  fingertip length are slightly off. The finger springs absorb this.
* Extra compliance (wrist / finger springs) is not in the real robot; it stands in for the real fingers'
  rubber pads and for the controller's softness.
* Lighting in the camera render is baked from the first frame; shadows of moving bodies are missing.
