"""Door simulator for the Moss tea-box scene.

usage: python sim.py IN OUT [--render]

Model (details in NOTES.md):
  * camera: fixed pinhole, fitted once on the dev videos (params.json)
  * robot: the recorded joints drive a forward-kinematic chain; its projected
    gripper point is the hand position in the image (kinematic, not simulated)
  * door: a rigid panel on one hinge (1 degree of freedom). The door plane is
    fitted to the door mask of the first frame. The only forces on the door are
    gravity, hinge friction/damping, and the contact of the gripper jaws with the
    door handle: two finger discs that pinch the handle (normal force) and drag it
    by friction. The door angle comes from integrating these forces.
  * masks: the door panel projected into the camera at the simulated angle.
"""
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PARAMS = json.load(open(os.path.join(HERE, "params.json")))

CAM = np.array(PARAMS["cam"], float)          # f, rvec(3), tvec(3), then FK params
FK = np.array(PARAMS["fk"], float)            # L1, L2, L3, Dt, h0, o2, o3, o4, o5
SIGNS = tuple(PARAMS["signs"])
PRIOR_PLANE = np.array(PARAMS["plane_prior"], float)
HINGE = np.array(PARAMS["hinge"], float)
DYN = PARAMS["dyn"]
HANDLE_PX = tuple(PARAMS["handle_px"])
IMG_CX, IMG_CY = 320.0, 240.0


# ---------------------------------------------------------------- geometry
def cam_proj(X):
    f = CAM[0]
    R, _ = cv2.Rodrigues(CAM[1:4])
    t = CAM[4:7]
    Xc = np.atleast_2d(X) @ R.T + t
    return np.stack([f * Xc[:, 0] / Xc[:, 2] + IMG_CX, f * Xc[:, 1] / Xc[:, 2] + IMG_CY], 1)


def cam_center():
    R, _ = cv2.Rodrigues(CAM[1:4])
    return -R.T @ CAM[4:7]


def fk_chain(q):
    """wrist and tip positions (world) for joints q (N,5) in degrees."""
    L1, L2, L3, Dt, h0, o2, o3, o4, o5 = FK
    qq = np.deg2rad(np.asarray(q, float))
    s = SIGNS
    yaw = s[0] * qq[:, 0]
    phi1 = s[1] * (qq[:, 1] - np.deg2rad(o2))
    phi2 = phi1 + s[2] * (qq[:, 2] - np.deg2rad(o3))
    phi3 = phi2 + s[3] * (qq[:, 3] - np.deg2rad(o4))
    beta = s[4] * (qq[:, 4] - np.deg2rad(o5))

    def U(ph):
        return np.stack([np.sin(ph), np.cos(ph)], 1)

    z0 = np.full(len(q), h0)
    W1 = np.stack([L1 * U(phi1)[:, 0], z0 + L1 * U(phi1)[:, 1]], 1)
    W2 = W1 + L2 * U(phi2)
    W3 = W2 + L3 * U(phi3)
    pe = np.stack([np.cos(phi3), -np.sin(phi3)], 1)
    rad = W3[:, 0] + Dt * np.cos(beta) * pe[:, 0]
    hz = W3[:, 1] + Dt * np.cos(beta) * pe[:, 1]
    yy = Dt * np.sin(beta)
    tip = np.stack([rad * np.cos(yaw) - yy * np.sin(yaw), rad * np.sin(yaw) + yy * np.cos(yaw), hz], 1)
    wrist = np.stack([W3[:, 0] * np.cos(yaw), W3[:, 0] * np.sin(yaw), W3[:, 1]], 1)
    return wrist, tip


def rot_about(X, Q, k, th):
    V = X - Q
    return (V * np.cos(th) + np.cross(k, V) * np.sin(th)
            + np.outer(V @ k, k) * (1 - np.cos(th)) + Q)


def rect_frame(p):
    """door rectangle from plane params (cx,cy,cz,a1,a2,psi,w,h)."""
    cx, cy, cz, a1, a2, psi, w, h = p
    n = np.array([np.sin(a1) * np.cos(a2), np.sin(a1) * np.sin(a2), np.cos(a1)])
    n = n / np.linalg.norm(n)
    up = np.array([0, 0, 1.0])
    e1 = np.cross(up, n)
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.array([1.0, 0, 0])
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    e1r = np.cos(psi) * e1 + np.sin(psi) * e2
    e2r = -np.sin(psi) * e1 + np.cos(psi) * e2
    c = np.array([cx, cy, cz])
    corners = np.array([c + sx * w / 2 * e1r + sy * h / 2 * e2r
                        for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]])
    return corners, n, e1r, e2r, c, w, h


def door_geometry(plane):
    corners, n, e1, e2, c, w, h = rect_frame(plane)
    qx, qy, ang = HINGE
    Q = c + qx * e1 + qy * e2
    k = np.cos(ang) * e1 + np.sin(ang) * e2
    k = k / np.linalg.norm(k)
    # handle: the point of the door plane that projects onto the handle pixel
    C = cam_center()
    R, _ = cv2.Rodrigues(CAM[1:4])
    d = R.T @ np.array([(HANDLE_PX[0] - IMG_CX) / CAM[0], (HANDLE_PX[1] - IMG_CY) / CAM[0], 1.0])
    d = d / np.linalg.norm(d)
    s = np.dot(n, c - C) / np.dot(n, d)
    h0 = C + s * d
    return dict(corners=corners, n=n, e1=e1, e2=e2, c=c, w=w, h=h, Q=Q, k=k, h0=h0, thick=0.06)


def door_points(G, th):
    P = rot_about(G["corners"], G["Q"], G["k"], th)
    return np.concatenate([P, P + G["thick"] * G["n"]])


def rasterize(uv, shape=(480, 640)):
    hull = cv2.convexHull(np.asarray(uv, np.float32)).reshape(-1, 2)
    m = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(m, np.round(hull).astype(np.int32), 1)
    return m > 0


# ---------------------------------------------------------------- start state
def fit_plane(mask0, prior=PRIOR_PLANE):
    """fit the door plane so that its projection matches the first-frame door mask."""
    from scipy.optimize import minimize

    def neg_iou(x):
        corners = rect_frame(x)[0]
        m = rasterize(cam_proj(corners))
        return -((m & mask0).sum() / max((m | mask0).sum(), 1))

    best = None
    for dscale in (1.0, 0.95, 1.05):
        x0 = prior.copy()
        x0[:3] = prior[:3] * dscale
        r = minimize(neg_iou, x0, method="Nelder-Mead",
                     options={"maxfev": 250, "adaptive": True})
        if best is None or r.fun < best.fun:
            best = r
    return best.x


# ---------------------------------------------------------------- dynamics
def hand_path(q, g):
    """hook point in the image: projected gripper point plus an aperture-dependent offset."""
    _, tip = fk_chain(q)
    uv = cam_proj(tip)
    a = np.clip(g / 25.0, 0, 1)
    off = np.stack([DYN["ox"] + DYN["ox2"] * a, DYN["oy"] + DYN["oy2"] * a], 1)
    return uv + off


def simulate_door(G, H, gval, dt=0.002, sub=5):
    """integrate the 1-DOF door. H: hook path (T,2) px, gval: gripper (T,)."""
    P = DYN
    T = len(H)
    th, om = 0.0, 0.0
    out = np.zeros(T)
    com = G["c"] + G["thick"] / 2 * G["n"]
    phi = np.radians(P["phi"])
    ep = np.array([np.cos(phi), np.sin(phi)])
    rsum = P["r_f"] + P["r_h"]
    vH = np.gradient(H, 0.1, axis=0)
    ang_eps = 1e-4

    def handle_px(t):
        return cam_proj(rot_about(G["h0"][None], G["Q"], G["k"], t))[0]

    def com_z(t):
        return rot_about(com[None], G["Q"], G["k"], t)[0][2]

    for f in range(T):
        out[f] = th
        for s in range(sub):
            a = s / sub
            if f + 1 < T:
                Hc = H[f] * (1 - a) + H[f + 1] * a
                gc = gval[f] * (1 - a) + gval[f + 1] * a
                vc = vH[f] * (1 - a) + vH[f + 1] * a
            else:
                Hc, gc, vc = H[f], gval[f], vH[f]
            p = handle_px(th)
            dp = (handle_px(th + ang_eps) - p) / ang_eps
            vp = dp * om
            sep = P["a_c"] + (P["a_o"] - P["a_c"]) * np.clip(gc / 25.0, 0, 1)
            Qc = 0.0
            for sg in (-1.0, 1.0):
                Fc = Hc + sg * 0.5 * sep * ep
                wv = p - Fc
                dist = np.hypot(*wv)
                pen = rsum - dist
                if pen > 0 and dist > 1e-9:
                    nh = wv / dist
                    tg = np.array([-nh[1], nh[0]])
                    N = pen                      # normal stiffness k_n = 1
                    vrel = (vp - vc) @ tg
                    Ft = np.clip(-P["c_t"] * vrel, -P["mu"] * N, P["mu"] * N)
                    Qc += (N * nh + Ft * tg) @ dp
            dcom = (com_z(th + ang_eps) - com_z(th)) / ang_eps
            Qg = -P["G"] * dcom
            Qf = -P["tau_f"] * np.tanh(om / 0.01)
            Qs = -1000.0 * max(th - P["tth_hi"], 0.0)
            acc = Qc + Qg + Qf + Qs - P["b"] * om
            om += acc * dt
            th += om * dt
            if th < 0:
                th, om = 0.0, max(om, 0.0)
    return out


# ---------------------------------------------------------------- outputs
def door_masks(G, thetas):
    return np.array([rasterize(cam_proj(door_points(G, t))) for t in thetas])


def main():
    flags = [a for a in sys.argv[1:] if a.startswith("--")]
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    src, out = args[0], args[1]
    os.makedirs(out, exist_ok=True)
    rob = np.load(os.path.join(src, "robot.npz"))
    q = np.asarray(rob["joints"], float)
    g = np.asarray(rob["gripper"], float)
    m0 = cv2.imread(os.path.join(src, "mask_door.png"), 0) > 0

    plane = fit_plane(m0)
    G = door_geometry(plane)
    H = hand_path(q, g)
    thetas = simulate_door(G, H, g)
    masks = door_masks(G, thetas)
    # before the door has moved, the door is exactly the first-frame mask
    closed = thetas < 1e-9
    masks[closed] = m0
    np.savez_compressed(os.path.join(out, "masks.npz"), door=masks)
    if "--render" in flags:
        sys.path.insert(0, HERE)
        import render
        render.write_videos(src, out, G, thetas, H, q, g, m0)


if __name__ == "__main__":
    main()
