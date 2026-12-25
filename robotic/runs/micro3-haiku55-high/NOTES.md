# Microwave door simulator — notes

Run: `python sim.py IN OUT [--render]`. Without `--render` it takes about 2 s; with it about 3–4 s.
Dev skill (`score.py`, in-sample): 0.678 (cases 1–3: 0.67, 0.73, 0.63). The oracle that copies the fitted angles from the truth scores 0.7–0.87 with the same renderer, so the remaining loss is physics timing and closing.

## How it works
- **Door physics (MuJoCo).** The door is a rigid 0.32 x 0.26 panel on a vertical hinge, with a torsion spring that opens it, damping and friction. It is held shut by a latch.
- **Latch and button.** A push-button beside the door is a sliding body with a spring. The latch releases only when the button is pushed more than 2 mm, which requires contact with a hand. The latch re-engages once the door has opened and come back below 0.05 rad. Nothing is scripted.
- **Hands.** Both hands are kinematic spheres (mocap) that follow the recorded hand positions in the robot frame. They touch the door and button by contact only; nothing is attached. The door is pushed shut by the left hand through contact and friction, and the spring then opens it again only after the button.
- **Render.** The door silhouette is the projection of the panel corners at the simulated hinge angle, through a pinhole camera. The camera is fixed from the closed-door quad of dev case 1 (focal length 2000 in door-width units, panel height/width 0.85). With the angle at zero this gives IoU 0.86 against the first-frame mask.
- `camera.mp4`: background is the first frame with the door inpainted out; the door panel is drawn at the simulated angle. The robot is static (from the first frame) in this video. `novel.mp4`: the door and both hands are drawn as 3D objects from a camera orbited 38 degrees around the door.

## What was fitted (on dev cases 1-3)
- Kinematic angle per frame from the truth masks (camera and panel fixed; angle searched per frame). Used only as the target for fitting.
- Geometry in the robot frame: hinge position and yaw, panel width and height, button position, and a fixed contact offset for each hand (left about (0.03, -0.25, 0.14) m, right about (0.23, 0.33, -0.03) m).
- Dynamics: spring stiffness and rest angle, damping, door mass, friction, hand sphere radius.
- Fit 1: Nelder-Mead on angle MSE. Leave-one-out (fit on two cases, test on the third) gave held-out MSE 0.023, the same as in-sample.
- Fit 2: Nelder-Mead directly on the `score.py` skill, starting from fit 1. Dev skill goes from 0.62 to 0.68 (per case 0.67, 0.73, 0.63). This fit is in-sample only; it has not been checked leave-one-out.

## What is wrong / missing
- **The geometry is not fully physical.** The hand positions are only consistent with a 0.32 m door if the contact points are about 0.25–0.33 m from the reported hand positions. The offsets are fitted constants, not measured. The camera's depth is ambiguous, and projected hand positions do not land on the video hands, so hands are not drawn in `camera.mp4`.
- **No occlusion.** The truth excludes door pixels hidden by the hands. The masks do not, which costs score while the left hand covers the door (about frames 165–200).
- **Closing is too fast.** The simulated door drops from about 1 rad to 0 within a few frames, whereas the real door closes over about 2–3 s.
- **Start time.** Opening starts about 3–6 frames early or late per case.
- **Robustness checks** (run with altered robot motions): right hand held still, the door stays shut; left hand held still, the door opens and stays open.
