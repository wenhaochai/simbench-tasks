"""python sim.py IN OUT [--render]   (see NOTES.md)"""
import os,sys
os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('OMP_NUM_THREADS','1')
sys.dont_write_bytecode=True
import numpy as np, cv2
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import physics, view, start
def main(IN,OUT,render=False):
    cv2.setNumThreads(1); os.makedirs(OUT,exist_ok=True); P=physics.PAR
    r=np.load(f'{IN}/robot.npz'); t=np.asarray(r['t'],float); state=np.asarray(r['state'],float)
    img=cv2.imread(f'{IN}/first.png'); mask=cv2.imread(f'{IN}/mask_block.png',0)>127
    HV=physics.hex_vertices(P['w'],P['h']); q0=start.block_start(img,mask,P,HV)
    motion=physics.Motion(t,state,P); rows=physics.simulate(motion,t,q0,P)
    np.savez_compressed(f'{OUT}/masks.npz',block=np.array([view.block_mask(x,P,HV) for x in rows]))
    if render:
        import render as R
        R.movies(rows,img,mask,P,HV,OUT)
    return q0,rows
if __name__=='__main__': main(sys.argv[1],sys.argv[2],'--render' in sys.argv[3:])
