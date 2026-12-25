"""UR5 link frames in the coordinate convention of the robot log."""
import numpy as np

A = (0, -.425, -.39225, 0, 0, 0)
D = (.089159, 0, 0, .10915, .09465, .0823)
ALPHA = (np.pi/2, 0, 0, np.pi/2, -np.pi/2, 0)


def fk(q):
    transforms = [np.eye(4)]
    for angle, a, d, alpha in zip(q, A, D, ALPHA):
        c, s = np.cos(angle), np.sin(angle)
        ca, sa = np.cos(alpha), np.sin(alpha)
        link = np.array([[c, -s*ca, s*sa, a*c],
                         [s, c*ca, -c*sa, a*s],
                         [0, sa, ca, d],
                         [0, 0, 0, 1]])
        transforms.append(transforms[-1] @ link)
    return transforms
