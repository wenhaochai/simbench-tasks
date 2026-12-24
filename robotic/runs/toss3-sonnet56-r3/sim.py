"""python sim.py IN OUT [--render]"""
import os, sys
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v] = '1'
sys.dont_write_bytecode = True
import numpy as np, cv2
import scene as S, physics, render
cv2.setNumThreads(1)

RED, BLACK, DARK_RED, BLUE = (8, 8, 205), (16, 14, 14), (10, 10, 170), (120, 45, 10)

def parts():
    p = dict(cube=render.Part(S.CUBE * S.SIZE, RED, 1), black=render.Part(S.CUBE * S.BLACK_SIZE, BLACK, 2))
    p['fixed'] = [render.Part(v, DARK_RED, 3) for v in S.fixed_parts()] + [render.Part(S.yoke(), BLUE, 3)]
    p['moving'] = [render.Part(v, RED, 3) for v in S.moving_parts()]
    return p

def scene_at(P, sim, k):
    G = sim['grip'][k]
    c, s = np.cos(sim['jaw'][k]), np.sin(sim['jaw'][k])
    Mm = G @ S.mat([[c, -s, 0], [s, c, 0], [0, 0, 1]], [S.PIVOT[0], S.PIVOT[1], 0])
    out = [(P['cube'], sim['red'][k])]
    if sim['black']: out.append((P['black'], sim['black'][k]))
    out += [(q, G) for q in P['fixed']] + [(q, Mm) for q in P['moving']]
    return out

def simulate(inp):
    img = cv2.imread(os.path.join(inp, 'first.png'))
    mask = cv2.imread(os.path.join(inp, 'mask_cube.png'), 0) > 127
    rob = np.load(os.path.join(inp, 'robot.npz'))
    cube = S.fit_cube(mask)
    bm = S.find_black(img)
    black = S.fit_cube(bm, partial=True, size=S.BLACK_SIZE) if bm is not None else None
    sim = physics.run(rob['t'], rob['joints'], rob['gripper'], cube, black)
    return sim, rob, img, mask, bm

def main():
    inp, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    sim, rob, img, mask, bm = simulate(inp)
    P = parts()
    n = len(rob['t'])
    masks = np.zeros((n, S.H, S.W), bool)
    for k in range(n):
        masks[k] = render.red_mask(scene_at(P, sim, k))
    np.savez_compressed(os.path.join(out, 'masks.npz'), cube=masks)
    if '--render' in sys.argv:
        import video
        video.write(out, sim, rob, img, mask, bm, P, scene_at)

if __name__ == '__main__':
    main()
