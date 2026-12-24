# Toy-kitchen simulator

`python sim.py IN OUT [--render]`. Files: `sim.py`, `camera.json` (calibration), `params.json` (fitted numbers).

## How it works
- **Physics (MuJoCo, 2 ms steps).** The pot is a free body: 20 boxes for the wall, a disc for the bottom, two handle
  tabs. The kitchen is static boxes (counter with a sink hole, stove plate, back wall, post, faucet).
- **Robot.** The hand body follows the recorded position and orientation. Two finger pads slide on joints, driven
  toward the recorded opening with limited force. The pot moves only by gravity, contact and friction; nothing
  attaches, corrects or chooses between runs.
- **Start state.** Pot x, y and yaw (and whether it stands on stove, counter or sink floor) are fitted to the first mask.
- **Images.** Own numpy z-buffer renderer (no GL). `camera.mp4` draws the simulated pot and a simple robot over the
  first frame, with robot and pot painted out using the scene model. `novel.mp4` projects the first frame onto the
  scene model and views it from another place.

## What was fitted, and to what
- Camera (pose, focal lengths): six screws on the gripper face in dev frames against the recorded positions, plus
  straight edges of the kitchen (about 1 px rms).
- About 30 numbers (counter height, sink, pot size and mass, finger geometry and offset, friction, grip force,
  time shift, small camera correction): CMA-ES on `score.py` error over all three dev videos, each with several
  slightly shifted pot start poses so that grasps do not depend on a knife edge.

## Results and what is wrong
- Dev skill 0.964 (mean error 3.1, 1.1, 1.1 px). **This is a fit to these three videos**; expect less on the test
  videos. With random start-pose shifts of a few mm (8 per video) the mean was 0.961 with no lost grasp, but
  earlier parameter sets often lost one, so grasp success on new motions is the main risk.
- Run time on one thread: about 1.5 s CPU without `--render`, about 10 s with it.
- The early push of the pot in dev 1 happens with the wrong timing or distance.
- How the pot lands in the sink is not reproduced (in dev 1 it tips on the way down); the sink is a plain box.
- Fitted friction, mass and grip force are effective values, not measurements; some are weakly determined.
- The orientation reading (degrees/100) is inferred. Only one orientation occurs in dev, so tilted or turned
  grasps are untested.
- The arm above the wrist is decoration with no collision. Rendering is flat-shaded, without shadows; the novel
  view is only textured where the recorded camera could see. Where the pot or robot were painted out, the
  fill can differ in shade from its surroundings.
