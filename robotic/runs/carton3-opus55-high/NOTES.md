# Simulator notes

**What it is.** A MuJoCo (4.x) rigid-body simulation of the xArm7, the LEAP hand, the table and the
cardboard box, together with a fitted pinhole camera that renders the box mask. `sim.py IN OUT`:
1. fits the box start pose (x, y, yaw, resting on the table) to `mask_box.png` by matching the
   projected box outline to the mask (`boxinit.py`);
2. steps the physics at 1 ms. The arm joints are set kinematically along a PCHIP interpolation of
   `joints` (velocities set too). The 16 hand joints are torque-limited position servos whose
   targets are the recorded `fingers` (interpolated). Recorded values beyond the joint limits just
   push against the limit or the box with the saturated torque, like the real servos. The box is a
   free body: only gravity, contact and friction with the table and the robot geoms move it;
3. renders the visible box per frame: an exact ray/box intersection per pixel, minus the pixels
   where a robot polygon is in front of it (`masks.py`);
4. with `--render`: `camera.mp4` draws the MuJoCo scene with the fitted camera over the first frame,
   with the robot and box inpainted out. `novel.mp4` is a side view of the same run.

One run from the first frame to the last. No attachment, no scripted motion, no correction.

**What was fitted (offline, on the three dev videos; constants are in `params.py`).**
- Arm kinematics: written from the public xArm7 model. `hand`/`hand_rot` in robot.npz equal my
  forward kinematics with the base frame 0.12 m below the xArm `link_base`. This is checked exactly.
- Camera (position, rotation, f, principal point, radial k1): bundle fit to the silhouettes of white
  arm pixels with capsule arm geometry, hand-clicked flange points, the robot base on the table, and
  the box outlines in the first and last frames. The table height (0.115 m) comes from the robot
  base standing on it.
- Box size 0.175 x 0.109 x 0.109 m, from the same fit.
- LEAP hand: kinematic chain recalled from the public URDF. The palm is screwed to the flange
  (fingers along the flange x axis, palm facing along flange z). Mount offset, a small tilt and an
  overall scale (1.34) were fitted to the dark hand silhouettes over the table. Geometry is boxes
  plus capsule fingertips.
- Physics constants (finger torque limit 0.89 Nm, thumb 0.50 Nm, servo stiffness 3.6 Nm/rad,
  friction hand/box 1.16 and box/table 0.67, box mass 0.097 kg, mount depth 1.8 cm) were chosen by
  random search on the dev score. Each candidate was averaged over 6 small perturbations of the
  start pose and mass, and the finalists were re-scored on 6 fresh perturbations (best: 0.45).
  Contact priorities make MuJoCo use the table/hand friction, not the max of the two geoms.
- A stale constant prefix of `joints`/`fingers` (seen in two dev recordings: identical rows, then a
  jump) is replaced by the first fresh row.

**What is wrong with it / limits.**
- The outcome of the grasp is chaotic. The box sits at the edge between being carried and slipping,
  and millimetre changes flip it. On the three dev videos the box is lifted and turned in the shipped
  run, but it lands at a different place or on a different face than the real one, which is the
  main error. With other physics constants it often slips out early. Dev skill of the shipped run:
  0.37 / 0.70 / 0.29 (total 0.48). Over perturbed start poses it is about 0.4–0.55.
- The hand geometry is approximate: finger link shapes are boxes, the URDF offsets come from memory,
  and the size was fitted. The camera has errors of a few pixels (about 1–2 cm at the hand), so the
  hand-to-box placement at the moment of contact is uncertain by about 1–2 cm.
- The cardboard is a rigid box (no flaps, no deformation). The table and box friction are single
  constants. The robot follows the recorded joints exactly (no tracking error), and hand–table
  contact is ignored.
- The rendering is schematic (capsules and boxes, flat colours). Pixels of the real robot that the
  model does not cover can leave inpainting smudges.
