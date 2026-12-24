# How it works
`sim.py` is a MuJoCo contact simulation; `render.py` draws it with an own z-buffer rasteriser (no GPU or GL needed); `scene.json` has the calibration.
1. **Start.** The pot's place and turn on the counter are fitted to `mask_pot.png` with the calibrated camera (pixels behind the hand are ignored).
2. **Motion.** The recorded gripper position, orientation and opening drive a hand on stiff springs with two sliding fingers of limited force. The pot is a free rigid body (wall, ring, two handles, base). Pushing, grasping, slipping, carrying and falling come only from contact and friction: the pot is never attached to the hand, and no pot path is stored.
3. **Masks.** Pot pixels that win the depth test against the hand, counter, sink edge and tap.
4. **Video.** `camera.mp4`: the first frame, with robot and pot removed and filled in, plus the rendered robot, pot and soft shadows. `novel.mp4`: the same states from the right and above; the kitchen is 3D geometry with the first frame projected on it, plain colours where that frame saw nothing.

# What was fitted (on the one dev recording)
- Camera: focal length, pose and distortion from six bolts on the hand over 50 frames, with a free time shift per frame (0.24 px rms). The recorded state leads the video by about 1/4 frame.
- Orientation columns are in units of 100 degrees (roll, pitch, yaw); this agrees with the 20 degree tilt of the fingers in the images.
- Kitchen: counter, stove, sink, doors from their edges in the image; scale from the pot while it is held and moves with the hand.
- Pot: 12.5 cm wide, 6 cm high, handles 15.6 cm tip to tip, from two silhouettes.
- Finger offset (only along its line of sight), friction, masses, stiffness, sink floor: random search on the pot path. Parameters were chosen by the mean error over the true start and 5 slightly moved starts, so that the result is not one lucky contact.

Result on dev (`score.py`): skill 0.97, mean error 1.5 px (50.3 px if nothing moved); with the start pose shifted by about 2 mm and 3 degrees (4 random draws): 0.96-0.97. Run time here: 5 s, with `--render` 37 s, one thread.

# What is wrong with it
- The parameters come from one recording, the same one the score above is measured on. The score on another video will be lower. Several of them (mass, stiffness, friction, finger depth) trade off against each other and are not real measurements.
- First contact in dev: a finger presses on a handle until the pot jumps away. The simulated pot stops within about 1 px of the right place, but turns only a few degrees where the real one turned about 75, and it tips up more on the way (frame 8). Its handles are therefore wrong from then on, also while it is carried.
- Grasp or no grasp is a threshold: a few mm in the finger or start pose can change the outcome, and then the rest of the video is wrong.
- The real pot tips more, and about one frame earlier, when it is let go. The state log has time jitter in fast motion (up to about 4 px) that cannot be known from the input.
- The fingers slide in parallel; the real ones swing on a linkage. A changing hand orientation is supported but could not be checked, as it is constant in dev.
- The arm above the hand is only drawn (fitted by eye and silhouette), not simulated. Lighting is simple, the camera is assumed not to have moved between recordings, and the pot is assumed to start on the counter or stove.
