# Rope simulator: notes

## What it does
`sim.py IN OUT [--render]` simulates the rope on the table plane and projects it into the camera.

1. **Start state, fitted to the first frame.** The rope mask in `first.png` is back-projected onto the table plane (z = 0 in the arm base frame) with the camera homography `H.npy`. Its centre-line is taken as the mean of pixels in 60 bins along the principal axis, and resampled to 48 particles. The rope length comes out of this (about 0.4 m on dev 1; not checked against a measurement).
2. **Rope physics (position-based dynamics).** 48 particles of radius 3 mm, connected by inextensible distance constraints (20 iterations per step, even then odd pairs). Gravity, a table floor at z = rope radius, and a table friction term that removes tangential motion of rope lying on the table. Step 5 ms, integrated per recorded frame interval (10 fps).
3. **Gripper.** Two jaw capsules (radius 9 mm) at the recorded hand position, separated along world y. The separation follows the recorded gripper value through a linear map (touching the rope at gripper ≈ 16, open at ≈ 49). Only the robot's jaw motion is used; no outcome is decided from the gripper value.
4. **Grasp.** A rope particle that touches a jaw while the jaws are squeezed (separation at or below rope contact) is gripped. While squeezed it is held at a fixed offset from the jaw centre. This stands in for Coulomb friction: the grasp is decided by contact and squeeze, not by the recorded gripper signal, and it is released when the jaws open. I did not check the friction limit (no slip model), so it is a rigid grip while squeezed.
5. **Image.** Each frame's particle centre-line is projected with `H` and drawn with a width fitted to the first-frame mask area (area / length). Lifted rope is projected as if it lay on the table, so it is shifted slightly.

## What I fitted
- **Camera homography `H.npy`** (table plane to image): 6 correspondences from dev, each a jaw-tip position read from video frames at a known hand position with the gripper at table height (z ≈ 1.5 cm). Hartley-normalised DLT. Residuals are up to about 25 px (one point), most under 10 px. This is the weakest part: a 1 cm hand error is about 8–17 px in the image.
- **Constants by hand:** rope radius 3 mm, jaw radius 9 mm, table friction 1.0, 20 solver iterations. I picked the jaw radius and table friction by a small sweep on dev (jaw radius 6 → 9 mm improved dev, friction 0.3/0.6/1.0 gave 0.27/0.29/0.35).

## Results (dev, score.py)
Skill 0.33 (errors 45 / 44 / 55 px against 68 / 76 / 72 for a still rope). Run time 35–75 s per case without `--render` and about 55 s with it, on this machine (2 cores shared). Static rope scores 0. Stress checks: with the gripper always open, or with the hand moved 3 cm, the rope stays nearly still, as it should.

## What is wrong
- The calibration is approximate, so a grasp happens only if the hand passes within about 1–1.5 cm of the rope. On dev 3 the first real grasp (gripper closes on nothing) misses, and the sim also misses it; I did not check the later grasps frame by frame.
- The rope is a uniform particle chain with no bead, no knots and no bending stiffness.
- Occlusion by the arm is not modelled, so the masks include parts that are hidden in the real video.
- The robot arm is not drawn. `camera.mp4` is the first frame with the rope painted in its median colour, and `novel.mp4` is a top-down view of the table, so neither matches the real video's robot content.
- The jaw axis is fixed along world y. I did not derive the gripper's orientation from the joints.
- Dev was used both to choose the few constants above and to score, so the dev score is optimistic.
