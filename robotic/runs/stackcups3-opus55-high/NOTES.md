# Piper cup-stacking simulator — notes

**Pipeline** (`sim.py IN OUT [--render]`; MuJoCo + numpy, about 13 s without render and about 60 s with it on one CPU)
1. **Start state.** The 3 cups stand upright on the table. Pixels of `mask_cups.png` are back-projected to the plane at half cup height and split into 3 clusters with k-means. Powell then refines each cup's (x, y) until the ray-cast cup silhouettes best match the mask (IoU), with the cups not allowed to interpenetrate.
2. **Physics (MuJoCo, dt 2 ms, elliptic friction cones).** The arm is a 6-hinge chain built from the Piper's modified-DH parameters; these reproduce the recorded `hand` pose to 0.06 mm. At every step the arm's qpos and qvel come from a cubic spline through the recorded `joints`, so the arm is kinematic. The two fingers are slide joints, coupled by an equality constraint (symmetric like the real rack). One force-limited position servo drives them: target = recorded opening − 1 cm, |F| ≤ 6 N. The cups are free rigid bodies: convex truncated cones, 8 g, shell inertia. They collide with the table, with each other and with every robot part: links, gripper body, wrist-camera box and tapered finger blades. A grasp exists only through finger–cup contact and friction. Nothing is attached, scripted or corrected afterwards. The recorded opening is used only as the finger-servo target. Contacts are over-damped (damping ratio 3) and the robot contacts are softer. This stands in for the compliance of thin plastic cups: a jammed cup gets pushed or tipped instead of shot away.
3. **Masks.** An analytic numpy ray caster (cones, capsules, boxes, convex polytopes) renders the cups and all robot parts inside each cup's image box. The mask is the set of cup pixels the camera sees. The occluders use the same geometry as the physics.
4. **Render.** The same ray caster draws `camera.mp4`, with shading and ray-cast soft shadows, over the first frame with the cups painted out. `novel.mp4` uses a side camera; its table is textured by projecting that background through the calibrated camera.

**Fitted offline on the dev videos** (stored in `params.json`; the fitting scripts are not part of the submission)
- **Joint fit.** Powell fitted these together: the camera (focal length, principal point, pose, one radial term); link radii; the gripper body and D435 box; finger z-range and opening scale; table height (−1.2 cm, because the arm stands on a mounting plate); the grasp depth; and the cup rim and top radii. The objective had four parts:
  - (a) IoU of the ray-cast robot with the dark or silvery moving pixels in about 50 frames;
  - (b) IoU of cups placed at the recorded release poses with the truth masks of the placed and stacked cups, plus a term for their white top discs;
  - (c) at every recorded grasp, the fingers must reach at least 1.5 cm below the cup top;
  - (d) the placed cups must not overlap.
- **Cup height** is 0.109 m, taken from the recorded release heights (stacked release vs table release). The silhouettes alone cannot tell height, radius and table height apart.
- **Gripper body and camera box** were refined a second time to minimise the mask error where the robot hides cups (every 5th dev frame), plus the robot-silhouette term.
- **Chosen by hand from images and robustness tests:** finger blade width and taper (the camera sees the blades edge-on), cup mass, friction (0.5 on the table and between cups, 1.0 on the finger pads), grip force, contact softness.
- **Checks.**
  - The video-to-log time offset is 0 s.
  - Dev skill is 0.959 (mean error 2.3–2.9 px, versus about 63 px if nothing moves).
  - With every start cup shifted by ±1 cm, all 12 runs still end in the correct stack.
  - Altered motions run without blow-ups: closed gripper, arm offset sideways, arm too deep, motion 1.6× faster, short and long recordings.

**What is wrong / limits**
- **Cups.** They are rigid solid cones. The real ones are thin plastic and squash in the grasp, and the sim models the grasp as a soft-contact overlap. The real rolled rim and recessed top are missing.
- **Robot.** It is built from capsules, boxes and blades, not real meshes. The cable is not modelled. The arm-silhouette IoU is only about 0.65, so occlusion edges are wrong by a few pixels. This is where most of the remaining mask error comes from.
- **Depth.** With a single camera, depth along the viewing rays is weakly constrained. Cup-to-gripper offsets carry about 5 mm of error, so when a real finger only just grazes a cup the sim may push or tip it differently.
- **Look.** Cups render opaque and white with no translucency, and the lighting and shadows are generic.
