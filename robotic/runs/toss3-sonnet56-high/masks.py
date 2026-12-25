"""Visible silhouette of the red cube, given the simulated states."""
import numpy as np
import raycast as rc
import scene as S
from robot_model import Arm


def cube_solid(edge, color=(180, 8, 8)):
    return rc.box((0, 0, 0), (edge / 2,) * 3, color, 'cube')


def visible_masks(sim, cam=None, arm=None, frames=None, crops=False):
    cam = cam or rc.Camera.recorded()
    arm = arm or Arm()
    P, path = sim['P'], sim['path']
    nsub = path['nsub']
    pos, Rm = sim['red']
    n = len(pos)
    cube = cube_solid(P['cube'])
    black = sim['black']
    black_cube = cube_solid(P['black'])
    out = {} if crops else np.zeros((n, cam.H, cam.W), bool)
    offset = (P['gx'], P['gy'], P['gz'])
    frames = list(range(n) if frames is None else frames)
    chain, hand = S.chain(path['q'][np.array(frames) * nsub], S.ROLL0 + P['roll'])
    for i, k in enumerate(frames):
        h = rc.hit(cam, cube, Rm[k], pos[k])
        if h is None:
            continue
        sy, sx, z, _ = h
        vis = np.isfinite(z)
        occluders = arm.posed_from(chain, hand, i, sim['jaw'][k], offset=offset)
        if black is not None:
            occluders.append((black_cube, black[1][k], black[0][k]))
        # screen boxes of all occluders at once, to ray-cast only where they overlap the cube
        sizes = [len(s.V) for s, _, _ in occluders]
        pts = np.concatenate([s.V @ Ro.T + to for s, Ro, to in occluders])
        uv = cam.project(pts)
        start = np.r_[0, np.cumsum(sizes)[:-1]]
        lo = np.minimum.reduceat(uv, start, 0) - 1
        hi = np.maximum.reduceat(uv, start, 0) + 2
        near = (lo[:, 0] < sx.stop) & (hi[:, 0] > sx.start) & (lo[:, 1] < sy.stop) & (hi[:, 1] > sy.start)
        for j in np.nonzero(near)[0]:
            s, Ro, to = occluders[j]
            x0, x1 = max(int(lo[j, 0]), sx.start), min(int(hi[j, 0]), sx.stop)
            y0, y1 = max(int(lo[j, 1]), sy.start), min(int(hi[j, 1]), sy.stop)
            if x0 >= x1 or y0 >= y1:
                continue
            o = rc.hit(cam, s, Ro, to, rect=(x0, y0, x1, y1))
            if o is None:
                continue
            oy, ox, oz, _ = o
            a = (slice(y0 - sy.start, y1 - sy.start), slice(x0 - sx.start, x1 - sx.start))
            vis[a] &= ~(oz < z[a] - 1e-4)
        if crops:
            out[k] = (sy, sx, vis)
        else:
            out[k, sy, sx] = vis
    return out
