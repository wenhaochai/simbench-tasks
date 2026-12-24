"""Shared calibration. Positions in mm, angles in radians, time in seconds."""
import numpy as np

# Pinhole: pixel coordinates and depth of base origin, pitch, yaw, roll,
# focal length and principal point. Table Z is relative to arm base.
CAM = np.array([330.90, 288.0, 1378.8, .3251, .03155, .01777, 465.81, 323.97, 235.90])
DIM = np.array([145.2, 94.5, 99.8])
FLOOR = -1.22526

HAND = np.array([
    # common mount offset and finger pitch (spacing)
    60.2407, -1.17739, 34.25091, 37.39631,
    # link lengths to center of white pad, then mount orientation
    42.99152, 31.32015, 27.29507, .01099, .09267, -.05687,
    # gains for the four servo signals, distal joint stop in log units
    .47675, .81987, .47625, .81168, 1.64286,
    # small finger-specific translations of the knuckles
    -.64146, -3.22202, -6.56068,
    1.70231, -4.49902, 1.47914,
    -1.23484, 6.04351, 5.81514,
    # thumb mount, lengths, base joint zero, gains and axis angles
    12.17163, -64.73034, 49.39153, 31.168, 37.70551,
    1.01463, .83907, 1.08153, .30858, .09704, .28234,
])
RADII = (15.72496, 15.68091, 13.60701, 15.33268)  # fingers, thumb, links, palm
TIMING = (.85557, 1.68053, .57593)  # arm delay, hand delay, hand smoothing, in frames

# Effective contact parameters (normalized by mass): normal spring and damping,
# Coulomb coefficient, shear spring and damping, rolling and twisting moment
# arms, angular spring and damping. A table contact is modeled as a point.
PAD = np.array([2066.95301, 56.18064, 1.83008, 5584.66176, 75.01308,
                6.24299, 9.78215, 709383.06629, 14164.71785])
TABLE = np.array([155000., 203., .57529, 71000., 84., 0., 0., 0., 0.])
INERTIA = 1.42546   # relative to uniform solid
STEPS = 146         # integration steps per 100 ms frame
