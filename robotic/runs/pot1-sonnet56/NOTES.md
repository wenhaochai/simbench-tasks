# Toy-kitchen simulator

`python sim.py IN OUT [--render]` (`scene.py`: camera, geometry, rasteriser; `video.py`: videos).

## How it works
1. **Start.** The pot's x, y, yaw and support (counter or sink) are found by matching a 3-D pot model to `mask_pot.png` through the calibrated camera.
2. **Motion.** MuJoCo. The pot is a free body (hollow wall, floor, two handles); counter, sink basin and walls are fixed boxes; hand and fingers follow the recorded position, orientation and opening. Pushes, drops and resting come from contact physics.
3. **Grasp (a rule, not friction).** If the opening stalls above zero, something is between the fingers. If the pot is near, it is attached to the hand, its rim pulled between the fingers, and carried level until the opening changes. If the fingers close to zero, nothing was held.
4. **Masks.** A z-buffer render of pot, hand, arm and kitchen, so occlusion by the fingers, the arm and the sink edge is included.
5. **Videos.** `camera.mp4`: the first frame with pot and hand painted out, plus the rendered moving objects. `novel.mp4`: the model kitchen textured from that frame.

## What was fitted (all on the single dev video)
- Camera pose and focal length: hand-marked screws on the gripper housing in 12 frames (about 1 px RMS), jointly with the pot silhouettes.
- Pot size, counter height, sink depth: silhouettes. Sink outline and other scenery: by eye.
- Finger length, spacing and width, friction, pot mass: random search to reproduce the shove at frames 7-9, favouring values that survive small changes of the starting pose.

## Dev result
`score.py`: mean error 2.6 px, skill 0.95. **This is in-sample**; expect worse on a new video.

## What is wrong
- One recording only. The push depends on millimetres of contact, the fitted fingers need not match the real ones, and a different near-miss may go wrong. The shove also happens a few frames late, and the pot's yaw afterwards is wrong by about 60 degrees.
- The grasp rule cannot slip, tilt or swing the pot. A held pot passes through obstacles. A failure in which the fingers hold the pot and then lose it gradually is not modelled.
- The orientation convention of the robot data is unknown (it is constant in dev). It is treated as xyz Euler angles relative to the dev value.
- The arm beyond the wrist is invented; it only affects looks and a little occlusion.
- Videos: flat-shaded robot and pot, soft fake shadow, smeared or plain patches where the first frame did not show a surface. The novel view is approximate (simple boxes and tubes).
