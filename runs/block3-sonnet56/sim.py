"""python sim.py IN OUT [--render]"""
import os, sys
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[v] = '1'
sys.dont_write_bytecode = True
import numpy as np, cv2
cv2.setNumThreads(1)
import core

def main(inp, out, render_videos):
    os.makedirs(out, exist_ok=True)
    rob = np.load(os.path.join(inp, 'robot.npz'))
    t, state = rob['t'].astype(float), rob['state'].astype(float)
    mask = cv2.imread(os.path.join(inp, 'mask_block.png'), cv2.IMREAD_GRAYSCALE) > 127
    P = core.PAR
    start = core.fit_start(mask, P)
    frames = core.simulate(t, state, start, P)
    np.savez_compressed(os.path.join(out, 'masks.npz'), block=np.array([core.block_mask(f, P) for f in frames], bool))
    if render_videos:
        import render
        rgb = cv2.cvtColor(cv2.imread(os.path.join(inp, 'first.png')), cv2.COLOR_BGR2RGB)
        render.videos(out, frames, rgb, mask, P)

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], '--render' in sys.argv[3:])
