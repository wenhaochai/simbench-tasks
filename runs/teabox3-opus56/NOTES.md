# Tea box simulator

**Run**: `python sim.py IN OUT [--render]`. One forward MuJoCo run (`physics.py`), then masks and videos from its body poses.

**Pipeline**
1. `start.py`: the start pose of the box on the table (x, y, yaw) is fitted to `mask_door.png` and the blue lower door in `first.png`. Nothing else is fitted at run time.
2. `physics.py`: the arm is a 5-joint chain plus gripper, driven along `robot.npz` (0.06 s shift between recorded joints and camera). The box is a free rigid body on a table with friction, so it can slide, turn and tip. The door is on a hinge with an end stop, friction, damping, and its centre of mass inside the box: it falls shut below the tipping angle and stays open beyond it. The strap handle is a chain of 4 capsules with bending stiffness. The gripper holds it only by contact and friction; the moving finger has a spring, so the grip force follows from how far the strap keeps the finger open.
3. The closed door sticks: a torque between door and box that fades as the door opens (`latch`, `lw`). It is an inner force: it acts equally and oppositely on door and box, and depends only on the door angle.
4. `render.py`, `video.py`: own software renderer with a depth buffer (no GPU). Box colours are projected from `first.png`; the empty room is `first.png` with robot and box filled in. No image or video from `dev` is stored.

There is no attachment, no rule for the box or door path, no correction after the run, and no branch on the gripper reading.

**Fitted on the three dev videos** (all in `params.json`)
- Camera, arm link lengths, joint offsets and gains, finger geometry, box size: about 90 hand-marked image points, mostly within 1-4 px. The scale is assumed (upper arm 0.1126 m).
- Physics (friction of table and grip, latch, masses' positions, hinge friction and damping, strap size and stiffness, finger spring, small finger offsets): random and evolutionary search. The target was the door and box pose tracked from the dev videos, with small shifts of the start pose added so that the fit does not depend on luck.

**What is wrong with it**
- Box mass is assumed (1.2 kg); only force ratios can be seen in the videos.
- The real strap is a flat loop that folds and can hook on a finger. Here it is a round chain. When and whether it slips out is the least certain part, and a small change can change the outcome.
- In dev videos 2 and 3 the real box first tips about 10 degrees with the door still shut, then the door comes free. In the simulation the door comes free too early and the box hardly tips.
- In dev video 1 the strap slips out at about the right time, but the simulated door stays open for about half a second before it falls shut; the real one falls at once. The box also ends about 1-2 cm off.
- Finger pads are boxes and capsules, not the printed shape.
- The physics was fitted and checked on the same three videos, so the dev score (0.86; mean errors 7.6, 1.8 and 2.6 px) is optimistic for new ones.
- Rendering: simple robot shapes without cables, approximate reflections, and the wall behind robot and box is guessed. The right side, top and inside of the box have plain colours.
