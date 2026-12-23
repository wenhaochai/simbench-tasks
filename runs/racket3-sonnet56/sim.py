"""python sim.py IN OUT [--render]"""
import os, sys
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[v] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ['LP_NUM_THREADS'] = '1'
try:
    import mujoco
except Exception:                       # no usable OpenGL library: physics still works, render.py paints in software
    os.environ['MUJOCO_GL'] = 'disable'
    for k in [k for k in sys.modules if k.startswith('mujoco')]:
        del sys.modules[k]
    import mujoco
import numpy as np, cv2
cv2.setNumThreads(1)
mujoco.set_mju_user_warning(lambda msg: print('mujoco:', msg))   # no log file in the (read-only) run folder
import scene as S, physics

def ball_masks(m, qpos):
    """visible part of the ball: a pixel is ball if the first thing its camera ray meets is the ball"""
    d = mujoco.MjData(m)
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'ball')
    qa = m.joint('ballj').qposadr[0]
    group = np.array([1, 0, 0, 0, 0, 0], np.uint8)      # group 1 (the see-through net) is skipped
    hit = np.zeros(1, np.int32)
    out = np.zeros((len(qpos), 480, 640), bool)
    for i, q in enumerate(qpos):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        c = q[qa:qa + 3]
        if not np.isfinite(c).all() or (S.CAM_R @ (c - S.CAM_C))[2] < 0.05:
            continue
        u, v = S.project(c)
        r = int(S.CAM_F * S.BALL_R / (S.CAM_R @ (c - S.CAM_C))[2] * 1.4) + 3
        x0, x1, y0, y1 = max(0, int(u) - r), min(640, int(u) + r), max(0, int(v) - r), min(480, int(v) + r)
        if x0 >= x1 or y0 >= y1:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        rays = S.ray(np.stack([xs, ys], -1).reshape(-1, 2))
        oc = c - S.CAM_C
        b = rays @ oc
        for j in np.nonzero(b * b - oc @ oc + S.BALL_R ** 2 > 0)[0]:
            mujoco.mj_ray(m, d, S.CAM_C, rays[j], group, 1, -1, hit)
            if hit[0] == bid:
                out[i, ys.flat[j], xs.flat[j]] = True
    return out

def main():
    args = [a for a in sys.argv[1:] if a != '--render']
    src, dst = args
    os.makedirs(dst, exist_ok=True)
    img = cv2.imread(os.path.join(src, 'first.png'))
    mask = cv2.imread(os.path.join(src, 'mask_ball.png'), 0) > 127
    rob = dict(np.load(os.path.join(src, 'robot.npz')))
    rack = S.fit_racket(img)
    ball = S.fit_ball(mask)
    m, qpos = physics.simulate(rob, rack, ball)
    masks = ball_masks(m, qpos)
    np.savez_compressed(os.path.join(dst, 'masks.npz'), ball=masks)
    if '--render' in sys.argv:
        import render
        render.render(dst, img, mask, rob, m, qpos, masks)

if __name__ == '__main__':
    main()
