# Cup stacking simulator

`python sim.py IN OUT [--render]`

## How it works
- **Start state** (`render.fit_cups`): three upright, mouth-down cups; their table positions are searched so that the projected silhouettes cover `mask_cups.png`.
- **Physics** (`physics.py`, MuJoCo, 2 ms steps): each cup is a free rigid truncated cone with friction and gravity. The hand is a free body held to the recorded pose (forward kinematics of `joints`, AgileX Piper DH) by a stiff weld, so contact can push back. The two fingers are force-limited position servos that follow the recorded opening minus a small constant squeeze. Forearm and wrist are kinematic capsules. A cup is only ever moved by contact, friction and gravity.
- **Images** (`render.py`, `video.py`): own rasteriser (no OpenGL), painter's algorithm. The mask is the cups minus the drawn robot and cable. The video background is the first frame with the cups painted over by carpet.

## What was fitted (on the three dev videos)
- Camera pose and focal length: from the wrist-camera screws and finger tips, about 1.5 px.
- Cup size (about 84 mm mouth, 60 mm top, 90 mm high) and table height: from silhouettes.
- By random search (CMA-ES) on the mask error: friction, mass, squeeze, finger shape, a centimetre-scale gripper offset, a time shift, and small changes to the cup size.
- The drawn robot shape (`shape.json`): against the cup masks and dark pixels. It does not change the collision shapes.

On dev the score is about 0.98 (about 0.975 with the start positions jittered by 1 mm). The parameters were fitted on these same videos, so expect less on new ones.

## What is wrong with it
- Where a released cup ends up can be off by about 1 cm, and the outcome depends on contact details. A grasp or the stack could fail on a new motion.
- The cups are rigid solid cones: no squashing, no rim lip in the contact, no nesting of one cup into another.
- The start-state fit assumes all three cups stand mouth-down on the table.
- The gripper offset and squeeze are effective values, not measured ones.
- The robot is drawn from boxes and cylinders; the cable is a fixed-form curve without physics. Cups look opaque, and the novel view has a flat floor beyond what the camera saw.
