# Teabox simulator

## How it works
1. **Start state** (`init_state.py`): the box stands flat with the door shut; only x, y and yaw are fitted, to the
   edges of the given door mask and of the blue lower drawer in `first.png`.
2. **One MuJoCo run** (`core.py`, 1 ms steps): the recorded joints drive the arm through a fitted kinematic model
   (`kin.py`). The hand follows with a stiff weld (servo compliance); the moving jaw is a force-limited position servo.
   The box is a free body on four feet; the door a hinge with gravity, a weak catch, damping and a stop; the handle a
   short rod on a ball joint (the pinched part of the cord loop). The object is moved only by contact, friction,
   gravity and these internal forces. Nothing is attached or corrected, and the gripper reading only sets the jaw
   servo's target (less a constant offset, so it presses).
3. **Drawing** (`world.py`, `render.py`, `video.py`): an own ray caster draws the states of that run. The camera view
   takes background and wood textures from `first.png`; the novel view is a modelled room from about 36 degrees
   further round and 30 degrees higher.

## What was fitted (physics constants in `model.json`; drawn shapes are in the code)
- Camera (focal length, pose, one distortion term), arm lengths, offsets and scales, gripper, video-to-log delay, box
  size: least squares on hand-labelled points in the three videos.
- About 45 physical values (masses, centre of mass, friction, hinge, catch, cord, jaw servo, mm hand offsets): CMA-ES
  on the projected door corners (door and box tracked in the three videos), under random errors of start pose, delay
  and hand position, plus a test that a released door falls shut as fast as in video 1.
- Cord loops, drawer lettering and gripper outline, for drawing only: traced on the images.

Dev score 0.92. With random millimetre errors added to start pose, hand and timing, about 0.89 on average.

## What is wrong with it
- **Only three videos, all used for fitting.** Expect less on new ones than the figures above.
- **The grasp is the weak point.** Millimetres decide whether the jaws catch the thin cord; if they miss, or stay
  hooked, the whole later door motion is wrong. The rod often hangs behind a jaw rather than squeezed between both.
- Several fitted values sit at their limits and are not measurements: very slippery front feet, centre of mass far
  forward and to one side, door balance, rod length, delay (0.35 frame beyond the calibrated one), and hand offsets of
  8 mm. They make up for errors in geometry and contact. The drawn gripper omits those offsets, so the drawn contact
  can be off by about 1 cm.
- The door starts to open about 0.4 s early, and in video 1 it is let go about half a second late.
- **The simulated box never tips**; the real one tips about 10 degrees for a moment in videos 2 and 3. How far it
  slides is roughly right.
- The box's depth (11 cm) is assumed: the camera cannot see it. The cord loop does not deform.
- Drawing: the arm is plain blocks without cables, markings or shine; the background behind box and robot is filled
  by guesswork; a thin edge of the real box can remain when the box moves; no cast shadows in the camera view.
