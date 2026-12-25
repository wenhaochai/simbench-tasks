# Toy-kitchen simulator

## How it works
1. **Start pose** (`init.py`). The pot's position and yaw are fitted to `mask_pot.png` by drawing the pot model.
   A handle pointing at the camera does not change the outline, so then its dark side edge is looked for on the
   band in `first.png`. If none is found the yaw is 90°.
2. **Physics** (`physics.py`, MuJoCo, 1 ms steps). The pot is a free rigid body: wall pieces with a rounded lip, band,
   two handles, bottom, feet. Kitchen: boxes, sink, faucet. Gripper: two sliding fingers, knuckles and housing.
   `robot.npz` only commands servos: six for the gripper pose (limit 48 N per axis, so the arm yields) and two for the
   fingers (12 N). The pot moves only by gravity, contact and friction. A grasp is fingers squeezing the wall, or a
   finger catching it. One run per recording.
3. **Masks**: own z-buffer rasteriser (no GPU), with the pot hidden by the gripper, counter, sink and faucet.
4. **Videos**: `camera.mp4` draws pot, gripper and arm over `first.png`; where the robot and pot stood in that frame,
   pixels come from `plate.png`, one still image (median of dev-video frames with robot and pot masked out).
   `novel.mp4` is drawn entirely from the 3D model.

## What was fitted
- Camera (pose and focal length): tracked gripper positions and straight kitchen edges, 0.5 px median error.
- Kitchen dimensions, pot size, handles and band: from the images.
- About 20 numbers (gripper offset, tilt and finger size, pot radius and mass, frictions, contact softness,
  arm force limit, image lag): random search on the silhouette error of the three dev videos, with perturbed
  start poses so that the result depends less on one lucky contact.

Dev result: skill **0.966** (mean error 3.2 / 1.1 / 0.5 px in videos 1 / 2 / 3).

## What is wrong with it
- **That number is in-sample.** Every contact number was tuned on these three videos. Expect worse on new ones,
  especially where the gripper only grazes the pot.
- **Glancing contacts are fragile.** In video 1 the open gripper nudges the pot before grasping it. With the start
  pose perturbed by up to about 3.5 mm and 11°, video 1 failed in 4 of 20 runs; videos 2 and 3 did not fail (8 each).
- **Several fitted values are effective, not measured.** The gripper offset moved about 1.5 cm in depth from my first
  estimate from the images, the fitted fingers are thinner than they look, and the pot radius is about 3 mm larger
  than the outline alone suggests. They absorb other errors.
- **The robot does not collide with the kitchen**, and the arm links do not collide with anything. A changed motion
  can drive the gripper through the counter.
- With the gripper forced open, a finger inside the pot can hook the lip and drag or briefly lift it. This is real
  contact in the model; a real pot and compliant wrist might slip off differently.
- The band is drawn where the images show it (higher) but collides at its old height, because moving it there
  broke the nudge in video 1.
- The handle detector is one image feature, checked on two pots only.
- The pot is rigid. Rendering is flat-shaded: arm links are invented (only the gripper pose is recorded), and the
  novel view is plainer than the real scene.
