# Microwave door simulator: notes

`python sim.py IN OUT [--render]`. Dev skill **0.950** (mean error 3.0 / 1.3 / 1.5 px). The constants were fitted on these same three videos, so expect less on new ones.

## How it works
1. **Oven pose** (yaw, x, y on a known table): fitted so the model's door and window outlines match `mask_door.png` and the dark window in `first.png` (`scene.py`).
2. **Physics** (`physics.py`, MuJoCo, 0.5 ms steps), one run from first to last frame. The door is a hinged body with dry friction and damping. A compressed spring plunger pushes it open. A sprung latch bar holds a ramped tooth on the door. A sprung push button lifts the bar through a lever with some give. Hands, fingers and forearms are kinematic bodies posed only from `robot.npz`. They act on the mechanism by contact and friction alone. The door is never attached, steered or corrected.
3. **Masks**: the door's silhouette minus the pixels where the robot model is nearer to the camera.
4. **Videos** (`render.py`, a NumPy rasteriser): the first frame, with the robot painted out, is the background and the paint for the oven faces it shows. The cavity, door liner, hooks, robot and the second viewpoint are modelled.

## What was fitted, from the dev videos
- Camera (focal length, one distortion term, pose), arm kinematics, oven size, door profile.
- `hand_rot` is read as a **rotation vector**. The README says Euler angles, but no Euler order fits the joint angles (errors of degrees); a rotation vector fits to about 1 mm and 0.1 deg.
- Door: spring stiffness, friction, damping, button position, latch lag, contact friction.
- **Finger contact reaches 18 mm past the calibrated fingertip** (`finger_top`). This makes up for errors in the hand and door geometry. It is an effective value, not a measurement; the masks and camera video draw the fingers at their calibrated length, the second view at the contact length.

## What is wrong with it
- **The button press has little to spare.** In two dev videos the finger goes only a few mm deeper than needed. If the oven depth fitted from the first frame is 5 mm off, the latch does not release and the door stays shut. The latch lag (0.1 s) and button position were chosen to widen this margin at a small cost in dev score. Closing is safer (8 mm or more to spare on dev).
- One friction value sets the open angle in every run; dev video 1 really stops about 0.02 rad short of the simulated angle.
- The mechanism is a plausible stand-in. I never saw the real latch or spring.
- The door's shape is approximate, and the robot's more so: blocky, without cables, its shadows a rough blur. Occluded door edges can be several pixels off.
- In the videos the oven's inside is flat-shaded, with no glass reflections. The second view shows invented sides, table and curtain, and a plain torso.
