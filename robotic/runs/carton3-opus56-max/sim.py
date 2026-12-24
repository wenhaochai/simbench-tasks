"""python sim.py IN OUT [--render]   -- see NOTES.md"""
import os,sys,json,time,zipfile
T0=time.time()
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('MUJOCO_GL','disable'); HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); sys.dont_write_bytecode=True
import numpy as np, cv2
cv2.setNumThreads(1)
import simcore, camera, startfit
def geoms(r,k,skip=()):
    return [(int(r['type'][i]),r['gx'][k,i],r['gm'][k,i].reshape(3,3),r['size'][i],r['name'][i]) for i in range(len(r['name'])) if i not in skip]
def main():
    a=[x for x in sys.argv[1:] if not x.startswith('--')]; IN,OUT=a[0],a[1]; os.makedirs(OUT,exist_ok=True)
    P=json.load(open(f'{HERE}/params.json')); rob={k:v for k,v in np.load(f'{IN}/robot.npz').items()}; cam=camera.Cam(*P['cam'])
    mask=cv2.imread(f'{IN}/mask_box.png',0); _,iou,x,dims,Rb,_=startfit.fit(cam,mask,P['box'],P['zt']); print('start fit: IoU %.3f x %.3f y %.3f yaw %.1f deg'%(iou,x[0],x[1],np.degrees(x[2])))
    r=simcore.simulate(P,rob,x[:2],x[2],Rb=Rb); n=len(r['box']); ib=r['name'].index('box'); half=np.array(P['box'])/2; M=np.zeros((n,cam.h,cam.w),bool)
    for k in range(n):
        O=[g[:4] for g in geoms(r,k)[ib+1:]]; O.append(simcore.wrist(r['fl'][k])); M[k]=camera.box_mask(cam,r['gx'][k,ib],r['gm'][k,ib].reshape(3,3),half,O)
    with zipfile.ZipFile(f'{OUT}/masks.npz','w',zipfile.ZIP_DEFLATED,compresslevel=1) as z, z.open('box.npy','w',force_zip64=True) as f: np.lib.format.write_array(f,M)  # same as np.savez_compressed, faster
    if '--render' in sys.argv:
        import render; render.run(P,rob,r,cam,cv2.imread(f'{IN}/first.png'),mask,OUT,end=T0+450)
if __name__=='__main__': main()
