# Pot-to-sink simulator: notes

## How it works
`sim.py IN OUT [--render]` runs one MuJoCo simulation from the first frame to the last frame, then draws the pot mask with a small z-buffer rasteriser of my own.

1. **Camera** (fixed): a pinhole model with one radial distortion term. I fitted it once, offline, to the dev videos:
   - template-tracking the white hand housing in all 150 frames against the recorded gripper positions (rms ≈ 1 px),
   - vanishing points of the kitchen edges. These agree with the tracking fit on f ≈ 390 px and on the camera rotation, and they show the robot frame is aligned with the counter.
   - pot silhouettes in static and carried frames.
   - The video lags the robot log by about 0.04 s.
2. **Start state**: the pot is a thin-walled cylinder (r = 0.548 u, h = 0.478 u; 1 u ≈ 0.1 m). Its position on the stove plane (z = 0.79 u) comes from fitting the projected silhouette to `mask_pot.png` with a contour-distance least-squares fit. The pot starts at rest.
3. **Scene**: the counter/stove plane, and a sink basin cut into it. The opening is back-projected from the image, the floor is at z = 0, and the walls slope (the east wall more). The back wall and a faucet are also modelled. All are static collision geometry.
4. **Pot body**: a free rigid body, 80 g. Collision shape: 32 wall boxes with a rounded (capsule) rim, plus a bottom plate. No handles: with them it scored worse on dev.
5. **Robot**: `robot.npz` only drives the robot.
   - The hand is a dynamic body on x/y/z slide joints. Stiff position servos (force-limited to 120 N, so it stalls instead of crushing through the pot) make it follow the logged gripper point, interpolated with PCHIP and with velocity feed-forward. A mocap body would teleport with zero velocity and give no friction.
   - Two box fingers sit on slide joints along x. They are force-limited position servos (2500 N/m, max 25 N) that follow the logged opening (4 → 0.6 u gap).
   - While the logged opening is not growing, the servo target is 4 mm inside the measured gap, so a closed gripper squeezes. While it grows, the fingers just follow it.
   - The pot moves only through contacts: table, sink, fingers, hand. Friction is 1.2 on the fingers and 0.25 elsewhere (elliptic cones, 0.5 ms steps).
   - Grasp, carry, release and drop all come from contact and friction. The grasp outcome is never checked or forced.
6. **Masks**: each frame rasterises the pot, the fingers and housing (occluders), and the counter/sink geometry. The counter hides the pot once it is inside the basin. Rendering is at 3× supersampling, then downsampled.
7. **`--render`**:
   - `camera.mp4` draws the simulated pot, the gripper and a rough 2-link arm. They go over the first frame, with the pot and robot inpainted out. Static scene parts act only as occluders.
   - `novel.mp4` is the whole simulated scene, flat-shaded, seen from the front right.

## What was fitted (on the 3 dev videos)
- Camera: rotation, translation, f, principal point, k1; plus the lag.
- Pot radius and height, and the stove height.
- Sink: the opening from the image; floor depth and slope from the final resting masks of videos 1 and 2.
- Gripper:
  - offset from the logged point (a point on the housing) to the finger centre, O_F = (0.17, −0.26, −0.40) u (finger length 0.45 u), taken from where carried pots sit relative to the gripper;
  - full finger gap S_MAX = 0.6 u, set so the first contact in video 1 is plausible.
- Friction between the pot and the counter or stove: 0.25 (the stove is glass).
- Dev score: skill 0.969. Mean error per video is 2.1 / 1.6 / 0.8 px, against 50 / 69 / 26 px if nothing moved.

## What is wrong / limitations
- In video 1 the open gripper first lands on the rim and shoves the pot about 0.5 u east. The simulation reproduces this, but about 2 frames late (about 14 px error in those frames). Contact events like this are very sensitive to errors of about 0.1 u in the calibrated positions. When I moved the start pose by ±0.06–0.1 u on dev, 2 of 27 runs went partly wrong (the pot tipped by a finger on the rim), so grasp success or failure in new videos can come out wrong.
- The calibration is imperfect. The gripper geometry and size versus depth of the pot fit only to within about 0.1–0.2 u along the viewing direction, so errors of about 2–5 px remain near the start of the lift.
- The pot is a plain cylinder in the physics: the band and handles are missing (the band is only painted on in the videos). The pot mass (80 g) is a guess. The gripper orientation columns are ignored: the logged orientation is constant, so the hand is always vertical with fingers closing along x.
- The sink is a sloped box, not the real rounded basin. The arm in the videos is decoration only; it is not used for contact.
