# Towel simulator: notes

## How it works
- `sim.py` builds a particle cloth (22 x 14 grid, 0.2 kg, spring structure + shear) over the towel.
  The start shape is the minimum-area rectangle of `mask_towel.png`, so the start is fitted to frame 1.
- Each 0.1 s frame runs 8 substeps of position-based dynamics (10 constraint iterations):
  gravity; spring constraints; table contact (z >= 0) with friction (position damping);
  collision spheres (2 cm) at each arm's hand, so a pressing arm pushes the cloth away.
- Grasp: when an arm's jaws are closed (the `gripper` command, not its measured success), particles inside a
  2.5 x 2.5 x 8 cm box at the hand are held. Each held particle is pulled back toward its jaw offset, but the
  correction per substep is capped at mu * N * dt^2 / m (mu = 0.9, N = 0.8 N per particle). So the jaws
  carry the cloth only as far as friction allows, and a load above that slips. The jaws do not move the
  cloth by any other rule.
- The silhouette is the union of the projected cloth triangles. The sim never uses the video or the truth masks.
- Calibration: the hand (x, y, z) is mapped to the image with u = U0[arm] - K * y_hand, v = V0, where
  K = 350 px/m, U0 = 470 (right arm) and 200 (left arm), V0 = 120. The arms' bases are not recorded, so this
  is fitted on the dev videos. The scene and the camera are the same in the test, so these constants transfer.
  Towel size is assumed at 0.42 x 0.26 m and cloth stiffness is hand-set. Neither is fitted.

## What I fitted
- The mapping constants (K, U0, V0) by a small grid search on dev. Scores vary by about 1 px across nearby settings.
- Nothing else. Friction, mass, stiffness and the towel size were chosen by hand and not tuned.

## Results (dev, score.py, mean px error; "still" = towel stays put)
- Case 1: about 4.4 px vs 14.4 still. Case 2: 2.4 vs 11.5. Case 3: 2.4 vs 9.9. Skill about 0.74.
- The fold (right arm in case 1, left arm in case 2 and right in case 3) is reproduced in timing and rough outline.

## What is wrong
- The calibration is a 2-D guess (arm base frames are unknown). A real arm base would need its own rotation and
  an height term. The z of the hand is ignored in the image.
- Frame 1 uses a rectangle, not the towel's true outline (about 1 px error at start).
- No bending stiffness, no layer ordering: a folded flap is drawn as a union, so the silhouette of a double layer is
  an over-estimate in some frames.
- Friction and grip numbers are not measured; a towel that slips or sticks differently will not be matched.
- `camera.mp4` shows the first-frame towel texture warped on the simulated cloth over an inpainted table. The robot
  is not drawn. `novel.mp4` is the same rendering flipped 180 degrees, not a true second viewpoint.
- Only the towel's motion is simulated; the arms are taken from `robot.npz` as collision and grip inputs.
