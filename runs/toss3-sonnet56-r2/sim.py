"""python sim.py IN OUT [--render]"""
import sys, os, json
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import model as M, physics, render, start

cv2.setNumThreads(1)


def cube_mask(cam, states, i, arm_frame, black_on):
    """Visible pixels of the red cube in frame i of the simulation."""
    st, jaw, gp, gR = states[i]
    out = np.zeros((cam.h, cam.w), bool)
    red = start.cube_solid(*st[0], (0, 0, 0))
    c = cam.cast(red)
    if c is None:
        return out
    sl, hit, t, _ = c
    z = np.full(out.shape, np.inf)
    z[sl][hit] = t[hit]
    occ = M.gripper_solids(gR, gp, jaw) + M.arm_solids(arm_frame)
    if black_on:
        occ.append(start.cube_solid(*st[1], (0, 0, 0), M.BLACK))
    zo = cam.depth(occ)
    return (z < zo) & np.isfinite(z)


def run(inp, params):
    rob = np.load(f'{inp}/robot.npz')
    first = cv2.imread(f'{inp}/first.png')
    mask = cv2.imread(f'{inp}/mask_cube.png', 0) > 127
    cam = render.Camera()
    cube, _ = start.fit_cube(cam, mask)
    bm = start.black_mask(first)
    black = None
    if bm is not None:
        black, iou = start.fit_cube(cam, bm, M.BLACK)
        if iou < .4:
            black, bm = None, None
    arm = M.Arm(rob['joints'], rob['hand'])
    states = physics.simulate(arm, rob['gripper'], rob['t'], params, cube, black)
    return rob, first, mask, bm, cam, arm, states, black


def main():
    inp, out = sys.argv[1], sys.argv[2]
    params = json.load(open(f'{HERE}/params.json'))
    os.makedirs(out, exist_ok=True)
    rob, first, mask, bm, cam, arm, states, black = run(inp, params)
    n = len(rob['t'])
    masks = np.stack([cube_mask(cam, states, i, arm.frames[i], black is not None) for i in range(n)])
    np.savez_compressed(f'{out}/masks.npz', cube=masks)
    if '--render' in sys.argv:
        import video
        video.write(out, first, mask, bm, arm, states, black is not None)


if __name__ == '__main__':
    main()
