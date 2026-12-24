"""Shape of the visible hand and arm (picture only, no contact)."""
import numpy as np
def loft(rings):
    T = []
    for a, b in zip(rings[:-1], rings[1:]):
        a2, b2 = np.roll(a, -1, 0), np.roll(b, -1, 0)
        T += [np.stack([a, a2, b2], 1), np.stack([a, b2, b], 1)]
    for r in (rings[0], rings[-1]): T.append(np.stack([np.repeat(r.mean(0)[None], len(r), 0), r, np.roll(r, -1, 0)], 1))
    return np.concatenate(T)
def rr(w, d, h, cx=0, cy=0, p=4, n=24):
    """rounded rectangle (superellipse) ring at height h"""
    a = np.arange(n)*2*np.pi/n; c, s = np.cos(a), np.sin(a); q = 2/p
    return np.stack([cx+w*np.sign(c)*abs(c)**q, cy+d*np.sign(s)*abs(s)**q, np.full(n, float(h))], 1)
BODY = loft([rr(.42, .33, -.02), rr(.50, .37, .10), rr(.55, .39, .45), rr(.52, .38, .75), rr(.44, .38, .98)])
A = np.deg2rad(20); ZT = np.array([0, np.sin(A), -np.cos(A)])
F = np.stack([[1, 0, 0], -np.cross(ZT, [1., 0, 0]), -ZT], 1); O = np.array([-.365, .80, 0])
def hand_tris(pt): return BODY @ F.T+pt+O
