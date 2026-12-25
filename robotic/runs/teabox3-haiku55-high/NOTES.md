# Door simulator: notes

**Run:** `python sim.py IN OUT [--render]`. Constants are in `params.json`; code is `sim.py` (masks, ~1.5 s) and `render.py` (videos, only with `--render`).

## What it does
1. **Camera.** One fixed pinhole camera (f≈577 px, principal point at the centre), fitted once on the three dev videos. The fit used the orange gripper centroid (about 7 px median error) and the requirement that the robot base sits on the table.
2. **Robot.** The recorded joints drive a 5-joint forward-kinematic chain (planar pitch joints after a yaw). The chain is not simulated; it only gives the hand's image position per frame. Hand point = projected gripper tip + an aperture-dependent offset (fitted).
3. **Door start state.** A rigid rectangle is fitted to the first-frame door mask by IoU (Nelder-Mead). Its plane is the only per-episode fit.
4. **Door dynamics.** The door is a 1-DOF hinge (axis fitted on the dev masks). Forces on it:
   - gravity;
   - hinge damping and friction, and a soft stop;
   - a contact model of the gripper jaws with the white handle loop at the door's top-right corner (fixed pixel, mapped to the door plane). Two finger discs at the hand point pinch the handle along a fitted jaw axis: normal force from penetration, Coulomb-limited tangential friction, applied through the image Jacobian of the handle.
   
   The angle is integrated (dt 2 ms). Nothing moves the door by rule; the robot moves only through the contact.
5. **Masks.** Door panel projected at the simulated angle. While the door is still closed the output is exactly the input first-frame mask.

## What was fitted (on the same three dev cases)
- Camera and FK offsets; door plane prior; hinge axis (3); handle pixel (170,107).
- Contact/dynamics: finger axis, finger radii, friction, damping, gravity scale, stop, and hook offset (ox, oy, ox2, oy2). The hook offset and finger radius were chosen by a grid scan so that all three cases open.

Dev score (official `score.py`): **skill 0.36** (case errors 23.5 / 15.0 / 19.9 px vs 42.8 / 26.5 / 19.6 if nothing moves). This is in-sample. Leave-one-out was not run.

## What is wrong
- **The hinge geometry is poor when open.** A rigid rectangle about one axis reaches IoU ≈0.5–0.6 once the lid is up. Case 3 opens far more in the video than the model does (the model stays near 20–30°, the lid is clearly open in the video).
- **Hook placement is not identified.** The gripper's 3D depth cannot be recovered from one camera, so the hook offset from the orange centroid varies by 20–30 px between episodes; the contact model is sensitive to it. Contact timing is early (around frame 45–50 in the model vs. ~60–65 in the video for case 1).
- **Occlusion** by the arm is not modelled (truth excludes occluded door pixels).
- **Box** is static; the box tilt/slide in the videos is not simulated.
- **Renders** are crude: the arm is drawn as a stick chain with an orange blob at the tip; the door is a flat grey panel. The novel view is an orbit of the same model, not a true second recording.
