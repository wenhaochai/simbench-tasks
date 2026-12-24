"""Shapes of the arms and drawing of the scene into a z-buffer."""
import numpy as np
from simcore import gripper_shapes, finger_hull, arm_links, block
from startfit import foam_solids
from raster import ZBuffer, hull_faces


def cyl(p0, p1, r, n=12):
    """Cylinder between two points as a convex vertex set."""
    p0, p1 = np.array(p0, float), np.array(p1, float); d = p1 - p0; d /= np.linalg.norm(d); a = np.cross(d, [0, 0, 1.] if abs(d[2]) < .9 else [1., 0, 0]); a /= np.linalg.norm(a); b = np.cross(d, a)
    t = np.arange(n) * 2 * np.pi / n; ring = r * (np.cos(t)[:, None] * a + np.sin(t)[:, None] * b); return np.concatenate([p0 + ring, p1 + ring])


def arm_shapes(P):
    """[(link index, vertices, grey level)]; index as in simcore.arm_links (7 = hand point)."""
    S = [(0, cyl((0, 0, -.02), (0, 0, .055), .055), 26), (1, block((-.045, -.048, 0), (.055, .048, .085)), 24),
         (2, cyl((0, -.044, 0), (0, .044, 0), .036), 30), (2, block((-.264, -.020, -.024), (0, .020, .024)), 22), (2, cyl((-.264, -.036, 0), (-.264, .036, 0), .033), 34),
         (3, block((-.028, -.030, -.005), (.040, .030, .078)), 26), (3, block((.02, -.020, .036), (.19, .020, .082)), 28), (3, block((.170, -.033, .032), (.225, .033, .086)), 30), (3, cyl((.245, -.040, .06), (.245, .040, .06), .032), 34),
         (4, block((-.02, -.040, -.026), (.055, -.030, .026)), 40), (4, block((-.02, .030, -.026), (.055, .040, .026)), 40), (4, cyl((.06775, 0, -.040), (.06775, 0, .040), .034), 30),
         (7, block((-.165, -.036, -.034), (-.115, .036, .040)), 26)]
    G = dict(gripper_shapes(P)); S += [(7, G['body'], 24), (7, G['cam'], 34), (7, G['knobA'], 20), (7, G['knobB'], 20)]
    f = finger_hull(P)
    for s in (-1, 1):      # the two fingers separately (the contact shape is their common hull)
        k = f[:, 1] * s > 0; v = f[k].copy(); w = v.copy(); tip = v[:, 0] > -.03; w[tip, 1] = s * .0015; w[~tip, 1] = s * .006; S.append((7, np.concatenate([v, w]), 26))
    S += [(7, cyl((-.085, -.055, -.01), (-.085, .055, -.01), .008, 8), 22)]
    return S


class Scene:
    def __init__(self, P, cam):
        self.P, self.cam = P, cam; self.foam = foam_solids(P); self.arm = [(k, V, hull_faces(V), g) for k, V, g in arm_shapes(P)]

    def solids(self, pos, rot, joints):
        """All convex solids in world coordinates: (object id, part number, vertices, faces, grey). 0 = foam, 1 = left arm, 2 = right arm."""
        for n, (V, F) in enumerate(self.foam): yield 0, n, V @ rot.T + pos, F, 255
        L = arm_links(self.P, joints)
        for o, s in ((1, 'left'), (2, 'right')):
            for n, (k, V, F, g) in enumerate(self.arm): R, p = L[s][k]; yield o, n, V @ R.T + p, F, g

    def visible_foam(self, pos, rot, joints):
        z = ZBuffer(self.cam)
        for o, n, X, F, g in self.solids(pos, rot, joints):
            for f in F: z.poly(X[list(f)], o, 0)
        return z.obj == 0
