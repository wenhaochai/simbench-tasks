"""python sim.py IN OUT [--render]"""
import os
for k in('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(k,'1')
import sys;sys.dont_write_bytecode=True
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,HERE)
import numpy as np,cv2
cv2.setNumThreads(1)
import physics as P
def main():
    a=[q for q in sys.argv[1:] if not q.startswith('--')];I,O=a[0],a[1];os.makedirs(O,exist_ok=True)
    first=cv2.imread(f'{I}/first.png');mask=cv2.imread(f'{I}/mask_band.png',0);rob=dict(np.load(f'{I}/robot.npz'))
    X=P.simulate(mask,first,rob)
    np.savez_compressed(f'{O}/masks.npz',band=P.masks(X,rob))
    if '--render' in sys.argv:
        import render as R
        R.camera(f'{O}/camera.mp4',X,rob,R.background(first,mask,rob));R.novel(f'{O}/novel.mp4',X,rob)
if __name__=='__main__': main()
