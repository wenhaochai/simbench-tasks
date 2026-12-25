"""Rendering: buffers, lighting, silhouettes with occlusion."""
import ctypes, numpy as np, cv2
import core
_p = lambda a: a.ctypes.data_as(ctypes.c_void_p)

class Frame:
    def __init__(s, W, H):
        s.W, s.H = W, H; s.col = np.zeros((H, W, 3), np.float32); s.z = np.full((H, W), 1e9, np.float32); s.id = np.zeros((H, W), np.int32)
    def tris(s, uvz, F, C, ids, near=.03):
        v = np.ascontiguousarray(uvz, np.float32); F = np.ascontiguousarray(F, np.int32); C = np.ascontiguousarray(C, np.float32); ids = np.ascontiguousarray(ids, np.int32)
        core.lib().tris(len(F), _p(F), _p(v), _p(C), _p(ids), s.W, s.H, _p(s.col), _p(s.z), _p(s.id), ctypes.c_float(near))
    def spheres(s, S, C, L, idv, amb=.6):
        S = np.ascontiguousarray(S, np.float32); C = np.ascontiguousarray(C, np.float32); L = np.ascontiguousarray(L, np.float32)
        core.lib().spheres(len(S), _p(S), _p(C), _p(L), idv, s.W, s.H, _p(s.col), _p(s.z), _p(s.id), ctypes.c_float(amb))

def to_px(cam, X, S):
    """World points to pixel coordinates of an S times larger image."""
    u, v, z = cam.project(X); return np.stack([(u + .5) * S - .5, (v + .5) * S - .5, z], -1)

def sphere_px(cam, X, r, S):
    q = to_px(cam, X, S); a = cam.f * S * r / np.maximum(q[:, 2], .01); return np.c_[q, a, a * cam.asp, np.full(len(q), r)]
