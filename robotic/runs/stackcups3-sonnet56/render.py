"""Own rasteriser (painter's algorithm), the start-state fit and the drawing of the videos."""
import numpy as np, cv2
from scipy.spatial.transform import Rotation as R
from scipy.optimize import minimize
from scene import W, H, CAM_RV, CAM_T, CAM_F, hull, finger, visual_gripper, arm_parts, cable

class Camera:
    def __init__(self, Rm, tv, f): self.R, self.t, self.f = Rm, tv, f
    def cam(self, P): return P @ self.R.T + self.t
    def proj(self, P):
        q = self.cam(P); return q[:, :2]/np.maximum(q[:, 2:], .05)*self.f + [W/2, H/2]
    @property
    def centre(self): return -self.R.T @ self.t

REAL = Camera(R.from_rotvec(CAM_RV).as_matrix(), CAM_T, CAM_F)

def look_at(pos, tgt, f):
    pos = np.array(pos, float); z = tgt-pos; z /= np.linalg.norm(z); x = np.cross(z, [0, 0, 1]); x /= np.linalg.norm(x); y = np.cross(z, x)
    Rm = np.array([x, y, z]); return Camera(Rm, -Rm @ pos, f)

_TH = np.linspace(0, 2*np.pi, 40, endpoint=False); _C = np.c_[np.cos(_TH), np.sin(_TH), 0*_TH]

def cup_points(P, pos, mat, shift=0.0):
    pts = np.r_[_C*P['r1']+[0, 0, -P['H']/2], _C*P['r2']+[0, 0, P['H']/2]]
    return pts @ mat.T + pos

def fill(img, pts2, col, aa=cv2.LINE_8):
    cv2.fillConvexPoly(img, np.round(np.clip(pts2, -4000, 4000)*16).astype(np.int32), col, aa, 4)

def cup_faces(P, cam, pos, mat, shade):
    """Visible faces of one cup: (depth, 2D polygon, colour)."""
    pts = cup_points(P, pos, mat); n = len(_C); out = []
    C = cam.centre; uv = cam.proj(pts); z = cam.cam(pts)[:, 2]
    axis = mat[:, 2]; slope = (P['r1']-P['r2'])/P['H']
    light = np.array([.3, -.2, .93]); light /= np.linalg.norm(light)
    for i in range(n):
        j = (i+1) % n; a = _TH[i]+np.pi/n
        nrm = mat @ np.array([np.cos(a), np.sin(a), slope]); nrm /= np.linalg.norm(nrm)
        q = [i, j, j+n, i+n]
        if nrm @ (C-pts[i]) <= 0: continue
        v = shade*(.70+.22*max(0, nrm @ light))
        out.append((z[q].mean(), uv[q], (v, v*1.005, v*1.01)))
    top = pos + axis*P['H']/2; bot = pos - axis*P['H']/2
    if axis @ (C-top) > 0:
        v = min(252, shade*(.95+.08*max(0, axis @ light)))
        out.append((z[n:].mean()-.01, uv[n:], (v, v, v)))
    if -axis @ (C-bot) > 0:  # the open mouth
        out.append((z[:n].mean()-.008, uv[:n], (shade*.8,)*3))
        inner = cam.proj((pts[:n]-bot)*.9+bot)
        out.append((z[:n].mean()-.009, inner, (shade*.55,)*3))
    # the lip around the mouth
    rim = np.r_[_C*(P['r1']+.0015)+[0, 0, -P['H']/2+.004], _C*(P['r1']-.0003)+[0, 0, -P['H']/2+.006]] @ mat.T + pos
    ruv = cam.proj(rim); rz = cam.cam(rim)[:, 2]
    for i in range(n):
        j = (i+1) % n; a = _TH[i]+np.pi/n
        if (mat @ np.array([np.cos(a), np.sin(a), 0])) @ (C-rim[i]) <= 0: continue
        q = [i, j, j+n, i+n]; v = shade*.97
        out.append((rz[q].mean()-.006, ruv[q], (v, v, v)))
    return out

def robot_parts(P, q, state):
    """World-frame convex parts of the robot: (colour, vertices)."""
    out = arm_parts(q)
    pos, mat = state['hand']
    for col, pts in visual_gripper():
        out.append((col, pts @ mat.T + pos))
    for s, o in ((1, state['fingers'][0]), (-1, state['fingers'][1])):
        pts = finger(s, P) + [0, s*o, 0]
        out.append(((30, 30, 32), pts @ mat.T + pos))
    return out

class Part:
    """Convex part with its long faces split, so that depth sorting works."""
    def __init__(self, col, pts):
        self.col = col; self.v, self.tri = hull(pts)
    def faces(self, cam):
        v, t = self.v, self.tri; C = cam.centre
        a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
        n = np.cross(b-a, c-a); ln = np.linalg.norm(n, axis=1); n /= ln[:, None]+1e-12
        front = np.einsum('ij,ij->i', n, C-a) > 0
        uv = cam.proj(v); z = cam.cam(v)[:, 2]
        light = np.array([.4, -.2, .9]); light /= np.linalg.norm(light)
        out = []
        for k in np.flatnonzero(front):
            sh = .75+.55*max(0, float(n[k] @ light))
            out.append((float(z[t[k]].mean()), uv[t[k]], tuple(min(255, ch*sh) for ch in self.col)))
        return out

def parts_faces(cam, parts):
    out = []
    for col, pts in parts:
        out += Part(col, pts).faces(cam)
    return out

def cup_mask(P, q, state, cam=REAL):
    """Visible part of the three cups: cups drawn 1, robot parts drawn 0, far to near."""
    faces = []
    for pos, mat in state['cups']:
        uv = cam.proj(cup_points(P, pos, mat))
        faces.append((float(cam.cam(pos[None])[0, 2]), cv2.convexHull(uv.astype(np.float32))[:, 0], 1))
    faces += [(z, u, 0) for z, u, _ in parts_faces(cam, robot_parts(P, q, state))]
    faces.sort(key=lambda f: -f[0])
    img = np.zeros((H, W), np.uint8)
    for _, u, c in faces:
        fill(img, u, c)
    line = cam.proj(cable(q))
    if cam is REAL:
        cv2.polylines(img, [np.round(np.clip(line, -4000, 4000)).astype(np.int32)], False, 0, 5)
    return img > 0

# ---------------- start state from the first mask ----------------
def ground(uv, z, cam=REAL):
    d = cam.R.T @ np.r_[(np.array(uv)-[W/2, H/2])/cam.f, 1]; C = cam.centre
    return C + d*(z-C[2])/d[2]

def fit_cups(P, mask):
    """Positions of three upright (mouth-down) cups whose silhouettes make the first mask."""
    h = P['H']; z0 = P['z0']; I = np.eye(3)
    ys, xs = np.nonzero(mask)
    def one(p):
        img = np.zeros((H, W), np.uint8)
        uv = REAL.proj(cup_points(P, np.array([p[0], p[1], z0+h/2]), I))
        fill(img, cv2.convexHull(uv.astype(np.float32))[:, 0], 1)
        return img > 0
    cand = []
    for u in range(xs.min(), xs.max()+1, 5):
        for v in range(ys.min(), ys.max()+1, 5):
            if mask[v, u]:
                p = ground((u, v), z0+h/2)[:2]; cand.append((p, one(p)))
    def search(pos, ms, order):
        for i in order:
            others = np.zeros_like(mask)
            for j in range(3):
                if j != i and ms[j] is not None: others |= ms[j]
            best = max(cand, key=lambda c: int((c[1] & mask & ~others).sum()) - int((c[1] & ~mask).sum()*2))
            pos[i], ms[i] = best
        return pos, ms
    pos, ms = [None]*3, [None]*3
    for _ in range(4):
        pos, ms = search(pos, ms, (0, 1, 2))
    def loss(v):
        u = one(v[:2]) | one(v[2:4]) | one(v[4:])
        return int((u ^ mask).sum())
    v = np.concatenate(pos)
    for step in (.008, .004, .002):
        s = minimize(loss, v, method='Nelder-Mead', options={'initial_simplex': np.vstack([v, v+np.eye(6)*step]), 'maxfev': 500, 'xatol': 2e-4})
        v = s.x
    return [np.r_[v[2*i:2*i+2], z0+h/2+.0005, 1, 0, 0, 0] for i in range(3)]
