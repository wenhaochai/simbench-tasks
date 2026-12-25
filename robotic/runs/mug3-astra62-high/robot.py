import numpy as np
from scipy.spatial.transform import Rotation
from meshes import Mesh, tube, rect, prism, unit
from physics import FINGER_WIDTH, FINGER_Y, PAD_OFFSET, finger_outline, holder_sections
from kinematics import fk
silver = [0.53, 0.54, 0.51]
lighter = [0.8, 0.8, 0.77]
dark = [0.12, 0.13, 0.13]
blue = [0.63, 0.82, 0.87]
white = [0.96, 0.95, 0.9]
orange = [0.99, 0.53, 0.14]

def barrel(m, center, axis, profile):
    center, axis = (np.asarray(center), np.asarray(axis))
    for (z0, r0, _), (z1, r1, col) in zip(profile, profile[1:]):
        tube(m, center + axis * z0, center + axis * z1, r0, col, r1, 40, False)
    for z, r, col in [profile[0], profile[-1]]:
        c = center + axis * z
        tube(m, c, c + axis * 0.00018, r, col, r, 36)

def motor(m, center, axis, r, length, flange=False):
    profile = [(-0.87 * r, 0.2 * r, blue), (-0.83 * r, 0.57 * r, blue), (-0.74 * r, 0.82 * r, blue), (-0.6 * r, 0.97 * r, blue), (-0.43 * r, r, blue), (-0.4 * r, r * 0.98, dark), (-0.38 * r, r, silver), (length - 0.019, r, silver), (length - 0.017, r * 0.98, dark)]
    if flange:
        profile += [(length - 0.015, r, lighter), (length, r, lighter)]
    if not flange:
        profile += [(length - 0.015, r * 0.96, silver), (length - 0.012, r * 0.86, silver), (length - 0.01, r * 0.61, silver)]
    barrel(m, center, axis, profile)
    axis = np.asarray(axis)
    center = np.asarray(center)
    tube(m, center - axis * r * 0.878, center - axis * r * 0.894, r * 0.072, silver, n=12)

def robot_meshes():
    # One mesh in each relevant DH frame. Use revolved joint covers and
    # distinct spacers so the drive housings remain round in a side view.
    parts = []
    for i in range(7):
        m = Mesh()
        if i == 0:
            barrel(m, [0, 0, 0], [0, 0, 1], [(-0.014, 0.079, dark), (-0.007, 0.079, dark), (0.002, 0.076, lighter), (0.011, 0.074, lighter), (0.013, 0.065, dark)])
            for a in np.arange(8) * np.pi / 4:
                p = np.array([0.068 * np.cos(a), 0.068 * np.sin(a), 0.011])
                tube(m, p, p + [0, 0, 0.002], 0.004, dark, n=8)
        if i == 1:
            # In frame 1 the base vertical points along local y.
            motor(m, [0, 0, 0.129], [0, 0, -1], 0.068, 0.139)
            barrel(m, [0, 0, 0], [0, 1, 0], [(-0.081, 0.064, dark), (-0.076, 0.064, lighter), (-0.073, 0.063, dark), (-0.016, 0.063, silver), (0.019, 0.059, silver), (0.05, 0.04, silver), (0.058, 0.02, silver)])
        if i == 2:
            tube(m, [0.395, 0, 0.132], [0.045, 0, 0.132], 0.045, lighter, 0.041)
            tube(m, [0.061, 0, 0.132], [0.072, 0, 0.132], 0.043, silver)
            tube(m, [0.356, 0, 0.132], [0.365, 0, 0.132], 0.0465, silver)
            motor(m, [0, 0, 0.132], [0, 0, 1], 0.057, 0.043)
        if i == 3:
            tube(m, [0.369, 0, 0.018], [0.032, 0, 0.018], 0.04, lighter, 0.034)
            tube(m, [0.333, 0, 0.018], [0.342, 0, 0.018], 0.041, silver)
            tube(m, [0.053, 0, 0.018], [0.062, 0, 0.018], 0.036, silver)
            motor(m, [0.39225, 0, 0.018], [0, 0, 1], 0.057, 0.11)
            motor(m, [0, 0, 0], [0, 0, 1], 0.044, 0.09)
        if i == 4:
            motor(m, [0, 0, 0], [0, 0, 1], 0.041, 0.067)
        if i == 5:
            barrel(m, [0, 0, 0], [0, 0, 1], [(-0.069, 0.014, blue), (-0.066, 0.031, blue), (-0.06, 0.0385, blue), (-0.05, 0.041, blue), (-0.022, 0.0415, blue), (-0.02, 0.042, blue), (-0.017, 0.041, lighter), (-0.016, 0.04, silver), (0.035, 0.039, silver), (0.039, 0.037, dark), (0.041, 0.038, lighter), (0.065, 0.038, lighter), (0.067, 0.037, dark)])
            tube(m, [0, 0, -0.069], [0, 0, -0.071], 0.003, silver, n=12)
            for a in np.arange(8) * np.pi / 4:
                vec = np.array([np.cos(a), np.sin(a), 0])
                p = np.array([0, 0, 0.054]) + 0.038 * vec
                tube(m, p, p + 0.0005 * vec, 0.0023, dark, n=8)
        if i == 6:
            tube(m, [0, 0, -0.015], [0, 0, 0.013], 0.035, dark)
            rect(m, [0, 0, 0.037], [0.088, 0.024, 0.029], [0.295, 0.285, 0.263])
            rect(m, [0, 0, 0.008], [0.088, 0.0245, 0.001], [0.143, 0.144, 0.125])
            rect(m, [0, 0, 0.003], [0.044, 0.023, 0.0055], dark)
            for y in [-0.0244, 0.0244]:
                for x in [-0.077, -0.057, -0.037, 0.037, 0.057, 0.077]:
                    tube(m, [x, y, 0.047], [x, y * 1.03, 0.047], 0.0022, lighter, n=10)
            for y in [-0.014, 0.014]:
                tube(m, [0.071, y, 0.012], [0.071, y, -0.008], 0.0065, [0.22, 0.35, 0.27])
                tube(m, [0.071, y, -0.006], [0.071, y, -0.017], 0.0033, [0.19, 0.2, 0.18])
        parts.append(m.finish())
    return parts

def jaw_mesh(sign, tilt):
    m = Mesh()
    for shape,width,center in holder_sections(sign):
        prism(m,shape,width,white,center)
    for y in [-.016,.017]:
        for x,z in [(.031,.138),(.03,.1),(.005,.1)]:
            tube(m,[sign*x,y-.0027,z],[sign*x,y+.0027,z],.0024,silver,n=10)
    holder = m.finish()
    m = Mesh()
    p = finger_outline(sign)
    prism(m, p, FINGER_WIDTH, orange, FINGER_Y)
    # Emboss the successive dark grooves separating the orange fin ribs.
    for z in np.arange(0.146, 0.209, 0.006):
        w = np.interp(z, [0.14, 0.16, 0.184, 0.214], [0.035, 0.032, 0.023, 0.006])
        v = np.array([[0.002, z - 0.004], [w - 0.001, z + 0.001], [w - 0.001, z + 0.003], [0.002, z - 0.002]])
        v[:, 0] = v[:, 0] * sign + tilt * (0.16 - v[:, 1]) + PAD_OFFSET
        for y in [FINGER_Y - FINGER_WIDTH / 2 - 0.00025, FINGER_Y + FINGER_WIDTH / 2 + 0.00025]:
            prism(m, v, 0.0003, [0.79, 0.365, 0.095], y)
    return (holder, m.finish())

def cable_mesh(hand, wrist, forearm):
    # Two leads travel from the green connectors to a tie on the forearm.
    # Sweep small tubes around cubic curves with continuous tangents.
    mesh = Mesh()
    t = np.linspace(0, 1, 17)[:, None]
    angles = np.arange(8) * 2 * np.pi / 8
    faces = []
    for row in range(len(t) - 1):
        for i in range(8):
            a, b = (row * 8 + i, row * 8 + (i + 1) % 8)
            faces.extend([[a, b, b + 8], [a, b + 8, a + 8]])
    for side in [-1, 1]:
        y = side * 0.014
        p = hand + wrist @ [0.071, y, -0.013]
        a = hand + wrist @ [0.087, y - 0.007, -0.075]
        tip = forearm[:3, 3] + forearm[:3, :3] @ [0.126, 0.033, 0.025 + y * 0.36]
        b = forearm[:3, 3] + forearm[:3, :3] @ [-0.028, 0.063, 0.031 + y * 0.6]
        center = (1 - t) ** 3 * p + 3 * (1 - t) ** 2 * t * a + 3 * (1 - t) * t * t * b + t ** 3 * tip
        axis = unit(np.gradient(center, axis=0))
        first = unit(np.cross(axis, [0, 1, 0]))
        second = np.cross(axis, first)
        normals = first[:, None, :] * np.cos(angles)[None, :, None] + second[:, None, :] * np.sin(angles)[None, :, None]
        vertices = center[:, None, :] + 0.0017 * normals
        mesh.add(vertices.reshape(-1, 3), normals.reshape(-1, 3), [0.18, 0.19, 0.18], faces)
    return mesh.finish()
