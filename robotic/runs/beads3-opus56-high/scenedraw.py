import numpy as np
import ren, robot

def draw_scene(F, cam, S, R, k, X, B, P, colours, light, near=.03, skip=(), extra=None):
    """Robot, bristles and beads into the frame buffers. Bead pixels get id 1, bristles 2, robot >= 10."""
    V, N, C, I = R.mesh(k, skip); L = -light
    if extra is not None:
        V, N, C, I = np.r_[V, extra[0]], np.r_[N, extra[1]], np.r_[C, extra[2]], np.r_[I, extra[3]]
    if colours is not None:
        # soft light from above plus a highlight
        vd = cam.C - V; vd /= np.linalg.norm(vd, axis=1, keepdims=True) + 1e-9; N = N * np.where((N * vd).sum(1) < 0, -1, 1)[:, None]
        d = np.clip(N @ L, 0, 1); up = .5 + .5 * N[:, 2]
        h = L + vd; h /= np.linalg.norm(h, axis=1, keepdims=True) + 1e-9; sp = np.clip((N * h).sum(1), 0, 1) ** 24
        pale = np.clip((C.max(1) - 120) / 80, 0, 1)   # pale parts are nearly evenly lit in the real pictures
        C = np.clip(C * ((.40 + .30 * up + .36 * d) * (1 - pale) + (.70 + .14 * up + .20 * d) * pale)[:, None] + 38 * sp[:, None], 0, 255)
    F.tris(ren.to_px(cam, V, S), np.arange(len(V)).reshape(-1, 3), C, I, near)
    for b, side in enumerate(('right', 'left')):
        M, Fb = robot.bristle_mesh(B[b], P); C = np.zeros_like(M)
        if colours is not None:
            C = colours['bristle'][side](M, B[b], L)
        q = ren.to_px(cam, M, S); q[:, 2] -= P['robot']['mat_bias']   # the mat is thicker than its chain lines
        F.tris(q, Fb, C, np.full(len(Fb), 2), near)
    Lc = cam.R @ light
    F.spheres(ren.sphere_px(cam, X, P['phys']['R0'] * P['mask']['size'], S), np.zeros((len(X), 3)) if colours is None else colours['bead'], Lc, 1, .82)
