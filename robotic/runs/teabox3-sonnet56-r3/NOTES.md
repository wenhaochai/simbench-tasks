# Tea-box door simulator

`python sim.py IN OUT [--render]` (files: `sim.py` physics and pose fit, `scene.py` geometry and rasterizer,
`render.py` videos, `calib.json` camera/arm/box, `physics.json` fitted physics).

**How it works**
1. Start state: the box's position and yaw on the table are fitted to `mask_door.png` (silhouette overlap).
2. MuJoCo: the box is a free body standing on four feet (it can slide, turn and tip). The door is a body on a hinge
   with gravity, damping, friction, a weak "catch" torque that holds it shut, and a stop at about 60 degrees (the
   cardboard flaps). The handle cord is a small loop on a sprung hinge.
3. The arm links and gripper jaw are very heavy bodies whose pose and velocity follow the recorded joints. Nothing
   else is prescribed: the robot moves the door only through contact and friction. The recorded gripper value only
   sets the jaw's position. One continuous run per input.
4. Masks and videos come from a small z-buffer rasterizer (no GPU). Box and door are textured from `first.png`;
   the background is `first.png` with the box and parked arm painted out.

**What was fitted (all on the three dev videos)**
- Camera (focal length, height, tilt, roll), arm base, link lengths, joint signs and offsets, and box dimensions:
  least squares on hand-marked pixels, plus the constraint that the fingertips are at the handle during grasps.
  The video runs about 0.8 frames behind the joint log.
- Physics (masses, centre of mass, frictions, catch, hinge, handle shape, contact softness) and small corrections
  to the arm calibration (`d_*` in physics.json): a random search on the door-mask score, including runs with the
  start pose and joint zeros perturbed by a few mm / 0.5 degree.

**What is wrong with it**
- The dev score is a training score (about 30 numbers searched against three videos). Expect worse on new videos.
- The grasp is sensitive: a few mm of error can decide whether a finger catches the cord, and then the whole door
  outcome is wrong. The tipping and turning case (dev 3) is the weakest.
- The arm is a guess from one view: simple boxes and capsules, no real servo compliance (infinitely stiff), and
  robot parts near the base do not collide. Depth along the box width is the least certain dimension.
- The cord is a rigid loop, not a flexible string. Fitted values such as masses and frictions are effective
  values, not measurements.
- Video look: flat-shaded arm; surfaces not seen in the first frame are plain colours; painted-out background
  areas are smeared.

**Dev result** (`score.py`): skill 0.903; mean error 2.3 / 2.0 / 4.8 px on dev 1 / 2 / 3. Known misses: in dev 1
the real door shuts again mid-run and the simulated one stays open; in dev 3 the box tips and turns less than the
real one. Runtime on dev: about 10 s without `--render`, under 60 s with it.
