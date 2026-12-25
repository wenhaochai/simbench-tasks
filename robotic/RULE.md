# How the physics rule is read

The task text says: the object moves only through forces that the simulation computes; `robot.npz` moves the bodies of the robot and nothing else; the robot acts on the object only by touching it; a grasp holds only if contact and friction hold it. For all models:

1. **A robot body is a part that the real robot has**, in simplified shape (boxes, capsules, pads), at the place where the recorded motion puts it. Fitted offsets that correct the calibration of the hand (a few centimetres, constant in the frame of the hand) are fine. A plate, tongue, cage or hook that the robot does not have, or a hand far from its recorded place (more than about the size of the hand), is not.
2. **Contact is contact in space.** Overlap in the picture, without depth, is no contact.
3. **Friction needs a normal force that the simulation computes** from penetration, a constraint or a force-limited finger. A grip of fixed strength that does not depend on a computed contact force is a rule, not friction.
4. No attachment of the object, no use of the recorded opening to decide a grasp, no stored path, no correction of the path, one run from the first to the last frame. A weld between a hand and its own target is fine.

A program that does not keep this scores 0 in that task. We wrote this reading down after the runs, then had a language model review every program a second time against it. Six programs score 0: `towel3-haiku55-high`, `teabox3-haiku55-high`, `micro3-haiku55-high`, `band3-haiku55-high`, `racket3-haiku55-high` and `band3-helium-high`.
