# Tea-box door simulator: notes

## How it works
- **Object.** The upper door is a rigid flap, 0.27 x 0.20 m, hinged along its bottom edge and opening outward. Its only degree of freedom is the opening angle `th`. The box is fixed (not modelled as sliding or tilting).
- **Forces on the flap.** `th` is integrated (semi-implicit Euler, 2 ms steps) from: gravity on the flap's centre of mass; a closed stop at `th = 0` (the box); an open stop at about 66 deg; hinge damping; and a penalty contact (2000 N/m per metre of penetration) between a hook point and a handle point on the flap. Nothing else moves the door. There is no attachment, no time-based rule, and no use of the recorded gripper value.
- **Hook.** The hook is the gripper tip from the recorded joints, through a 5-joint arm chain (13 fitted numbers: base position, joint offsets, link lengths, tip offset, roll offset).
- **Camera.** Fixed pinhole, f = 600 px, principal point at the image centre, assumed level. Not calibrated.
- **Per run.** The closed-door pose (6 numbers) is fitted to `mask_door.png` by IoU. Then the door angle is integrated from `robot.npz`, and each frame's silhouette is projected. Runtime is about 2-3 s without `--render`, 4-6 s with it.
- **Render.** `camera.mp4` uses `first.png` as background, with the robot painted out above the table (inpainted), a stick-figure arm through the fitted chain, and the simulated door. `novel.mp4` is a schematic view from the other side of the box. Both are approximate.

## What was fitted (dev only)
1. Door size and rough pose: per-video fits of the door rectangle to the first frame (W 0.26-0.30 m, H 0.19-0.23 m; shared W, H used).
2. Arm chain: orange gripper centroids (HSV threshold) give rays through the camera. Median reprojection error about 5 px. The chain was refitted jointly with the door masks.
3. Handle point, contact radius, gravity scale, damping, inertia, open stop: Nelder-Mead on the mean per-frame IoU of the three dev masks.
The dev videos were the only data, so every number above is in-sample.

## Dev result (score.py, in-sample)
- Case 1: error 16.7 px against 42.8 for a static door.
- Case 2: 9.9 px against 26.5.
- Case 3: 20.0 px against 19.6. The door never opens in the simulation for this case.
- Skill 0.495.

## What is wrong
- **Case 3.** The simulated hook never reaches the handle in time. The arm chain is weakly identified in depth from rays alone, so hook depth errors of several cm are likely. A variant with better handle anchoring fixed case 3 but broke cases 1 and 2 on the metric, so I kept the better overall fit.
- **Contact.** Point-sphere contact with no ring or hook geometry and no friction. Timing of engagement is set by the closest approach, which is only a proxy for a real hook.
- **Box.** The box is fixed. The README says it can tilt and slide, and that is not modelled.
- **Occlusion.** The silhouette is the full door. Parts hidden by the arm are not removed, so the mask errs where the gripper covers the door.
- **Sensitivity.** Shifting the arm base by 2 cm, or scaling one link by 5%, lowers the dev IoU of cases 1 and 2 by about 0.02-0.15. Contact timing is sharp, so new motions may flip whether the door opens.
- **Overfitting.** About 21 numbers were fitted to three videos, and the dev skill is in-sample. There was no held-out check, so expect worse results on new videos.
- **Renders.** The arm shape is a fitted chain, not the real arm. Background cleaning leaves a dark smudge at the robot base.
