# Rope on paper with an SO-100: simulator notes

## How it works (`python sim.py IN OUT [--render]`)
- **Engine:** MuJoCo, 2 ms step, elliptic friction cone.
- **Rope:** 25 capsules on ball joints (bending spring and damper), with 4 knot spheres. The bead is a free hexagonal ring threaded on the rope; it slides between the knots by contact only.
- **Robot:** `joints` give the two jaws' poses through a re-derived SO-100 forward kinematics (matches `hand` to <1e-6 m); `gripper` sets the moving jaw's angle. The jaws are bodies whose pose and velocity are set from the recording; they act on the rope only through contact. Nothing attaches the rope or corrects its path, and there is no grasp rule.
- **Start state** (`perceive.py`): centre line of the mask, unprojected to the table, fitted as a chain of fixed length (25 links, as straight as the silhouette allows). The end nearest the dark bead is taken as the bead end.
- **Masks:** own painter's-algorithm rasteriser with the fitted camera (rope and bead, hidden by the drawn robot).
- **Videos:** the same rasteriser. `camera.mp4` draws over a plate made from `first.png` (rope and arm inpainted); `novel.mp4` rebuilds table, paper and back wall in another view.

## What was fitted (on the three dev videos, constant for every run)
- Camera (focal length, one radial term, pose): paper edges and punch holes.
- Camera-to-arm alignment, jaw roll offset, joint zero corrections, video delay (~0.4 frame): the green tape on the jaws and six pinch points.
- By random search on the silhouette error (`params.json`): hand offset (within ~1 cm, the stated accuracy of the arm model), jaw length and offset, gripper-to-angle scale, friction, rope stiffness, mass and size.

## How good
On dev (same videos used for fitting, so optimistic): skill about 0.4; the start is within a few pixels until the first grasp.

## What is wrong
- **Placements drift.** Where the rope hangs and how it lands depends on millimetres at the grasp. After one wrong grasp or miss, later errors stay large.
- **Depth is uncertain.** The camera is low (about 18 degrees), so 1 px vertically is about 3 mm on the table. This affects the start state and the alignment with the jaws.
- The fit is sensitive: small parameter changes can turn a successful grasp into a miss. Test videos will probably score below dev.
- Rope has no twist stiffness model of its own, no self-contact and no memory of its curled shape; knots are spheres.
- The drawn robot is a set of simple blocks; the inpainted area behind its start pose is blurred; the novel view's table texture is tiled.
