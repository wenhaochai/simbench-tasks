import numpy as np
from geometry import UP, FLOOR, normalize


def arm_colliders(pose, jaws, jaw_sizes):
    """Rigid contact surfaces beyond the pads and the palm servo."""
    hand, rotation, opening, wrist, elbow, shoulder, forearm, upper = pose
    axes = np.eye(3)
    x, y, z = axes
    frames, halves = [jaws], list(jaw_sizes)

    def box(pivot, link, center, half, local=axes):
        orient = link @ local
        origin = pivot + link @ np.asarray(center)
        frames.append(np.concatenate([origin[:, None], orient.transpose(0, 2, 1)], axis=1)[:, None])
        halves.append(half)

    # Camera tray on the fixed jaw. Separate faces keep the cavity open.
    lead = normalize(np.array([.71, 0., .704]))
    up = np.cross(lead, y)
    slope = np.stack([lead, y, up], axis=1)
    center = np.array([-.0475, .006, .070]) - lead*.0212
    box(hand, rotation, center - up*.0106, [.022, .0208, .0018], slope)
    for sign in [-1, 1]:
        box(hand, rotation, center + sign*.0200*y - up*.00575, [.0218, .0012, .00575], slope)
        box(hand, rotation, center + sign*.0210*lead - up*.00575, [.0012, .0212, .00575], slope)
    box(hand, rotation, [-.075, .004, .009], [.018, .020, .008])
    box(hand, rotation, [-.067, .004, .025], [.009, .012, .012])
    # The fork turns with the wrist pitch axis while the hand rolls inside it.
    t, w = rotation[:, :, 0], forearm[:, :, 1]
    fork = np.stack([t, w, np.cross(t, w)], axis=-1)
    box(wrist, fork, [.025, 0., .002], [.029, .022, .018])
    box(wrist, fork, [.050, 0., 0.], [.016, .018, .018])
    box(elbow, forearm, [.066, 0., .004], [.063, .014, .013])
    box(elbow, forearm, [.116, 0., .005], [.029, .024, .017])
    arm_axis = normalize(np.array([.028, 0., .11257]))
    mount = np.stack([arm_axis, y, np.cross(arm_axis, y)], axis=1)
    box(shoulder, upper, .056*arm_axis, [.060, .017, .013], mount)
    box(shoulder, upper, .106*arm_axis, [.021, .021, .017], mount)
    pan = np.stack([np.cross(w, UP), w, np.broadcast_to(UP, t.shape)], axis=2)
    base = np.broadcast_to([.038835, 0., 0.], hand.shape)
    box(base, pan, [.020, 0., .086], [.025, .026, .033])
    fixed = np.broadcast_to(axes, rotation.shape)
    box(base, fixed, [0., 0., .003], [.032, .027, .042])
    box(base, fixed, [.006, 0., FLOOR+.008], [.046, .040, .008])
    return np.concatenate(frames, axis=1), np.asarray(halves)
