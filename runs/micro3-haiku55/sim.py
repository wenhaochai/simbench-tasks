"""Door simulator: a one-hinge rigid panel driven by a spring latch and hand contacts.
Usage: python sim.py IN OUT [--render]
"""
import sys, os, json, math
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
P = json.load(open(os.path.join(HERE, 'params.json')))
S = P['swing']                       # swing direction sign
GEO = np.array(P['geo'], float)      # hx,hy,hz,phi,W,H, rvec(3), tvec(3), f
DYN = np.array(P['dyn'], float)      # bx,by,bz,brad,rh,K,c,I,thop,kc
OFF = np.array(P['offset'], float)  # hand frame -> scene frame translation (m)


def simulate(hands, geo, dyn, s, dt=0.01, fps=10.0):
    """hands: (T,2,3) hand positions in scene frame. Returns the hinge angle per frame."""
    hx, hy, hz, phi, W, H = geo[:6]
    bx, by, bz, brad, rh, K, c, I, thop, kc = dyn
    H0 = np.array([hx, hy, hz]); beta = np.array([bx, by, bz])
    th = 0.0; w = 0.0; released = False
    out = np.zeros(len(hands)); nsub = max(1, int(round(1.0 / fps / dt)))
    for k in range(len(hands)):
        hk = hands[k]
        if not released and np.min(np.linalg.norm(hk - beta, axis=1)) < brad:
            released = True          # the button releases the latch (contact event)
        for _ in range(nsub):
            if released:
                tau = K * (thop - th) - c * w          # spring opens the door
                ph = phi + s * th
                u = np.array([math.cos(ph), math.sin(ph), 0.]); n = np.array([-math.sin(ph), math.cos(ph), 0.])
                for hp in hk:                          # hand contact: penalty force on the panel
                    d = hp - H0
                    a = d @ u; cc = d @ n; b = d[2]
                    if 0 < a < W and 0 < b < H and abs(cc) < rh:
                        pen = rh - abs(cc); sg = 1.0 if cc > 0 else -1.0
                        tau += s * a * kc * pen * sg
                w += dt * tau / I; th += dt * w
                if th < 0.0:                           # latch closes the door at zero
                    th = 0.0; w = 0.0; released = False
                if th > thop * 1.2:
                    th = thop * 1.2; w = min(w, 0.0)
        out[k] = th
    return out


def quad(geo, th, s):
    hx, hy, hz, phi, W, H = geo[:6]
    H0 = np.array([hx, hy, hz]); ph = phi + s * th
    u = np.array([math.cos(ph), math.sin(ph), 0.])
    return np.array([H0, H0 + [0, 0, H], H0 + W * u + [0, 0, H], H0 + W * u])


def project(Pts, rv, tv, f, cx=320., cy=240.):
    R, _ = cv2.Rodrigues(np.asarray(rv, float))
    Pc = Pts @ R.T + np.asarray(tv, float)
    if (Pc[:, 2] <= 0.05).any():
        return None
    return (Pc[:, :2] / Pc[:, 2:3]) * f + np.array([cx, cy])


def silhouettes(geo, thetas, s, rv=None, tv=None, f=None):
    rv = geo[6:9] if rv is None else rv
    tv = geo[9:12] if tv is None else tv
    f = geo[12] if f is None else f
    out = np.zeros((len(thetas), 480, 640), bool)
    for k, t in enumerate(thetas):
        uv = project(quad(geo, t, s), rv, tv, f)
        if uv is not None:
            m = np.zeros((480, 640), np.uint8)
            cv2.fillPoly(m, [np.round(uv).astype(np.int32)], 1)
            out[k] = m > 0
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    render = '--render' in sys.argv
    IN, OUT = args[0], args[1]
    os.makedirs(OUT, exist_ok=True)
    d = np.load(os.path.join(IN, 'robot.npz'))
    hands = np.stack([d['hand_left'], d['hand_right']], 1) + OFF
    th = simulate(hands, GEO, DYN, S)
    masks = silhouettes(GEO, th, S)
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), door=masks)
    if render:
        first = cv2.imread(os.path.join(IN, 'first.png'))
        write_video(os.path.join(OUT, 'camera.mp4'), first, masks)
        # novel viewpoint: camera rotated about the door's vertical axis
        rv = np.array(GEO[6:9]); tv = np.array(GEO[9:12])
        nov = silhouettes(GEO, th, S, rv=rv + np.array([0, 0.25, 0]), tv=tv + np.array([0.0, 0.0, 0.0]), f=GEO[12] * 0.8)
        write_video(os.path.join(OUT, 'novel.mp4'), np.full((480, 640, 3), 200, np.uint8), nov)


def write_video(path, bg, masks):
    import imageio_ffmpeg
    w = imageio_ffmpeg.get_ffmpeg_exe()
    import subprocess
    p = subprocess.Popen([w, '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '640x480', '-r', '10', '-i', '-',
                          '-c:v', 'libx264', '-pix_fmt', 'yuv420p', path], stdin=subprocess.PIPE,
                         stderr=subprocess.DEVNULL)
    base = cv2.cvtColor(np.asarray(bg, np.uint8), cv2.COLOR_BGR2RGB)
    for m in masks:
        fr = base.copy()
        fr[m] = (0.4 * fr[m] + [0, 0, 150]).astype(np.uint8)
        p.stdin.write(fr.tobytes())
    p.stdin.close(); p.wait()


if __name__ == '__main__':
    main()
