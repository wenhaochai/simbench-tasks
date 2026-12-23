"""camera.mp4: simulated peas, scoop and arm drawn over a still of the scene made from the first frame.
novel.mp4: the same simulation drawn entirely from meshes, seen from the side."""
import os,subprocess
import numpy as np,cv2,imageio_ffmpeg
from scene import *
import sim

def writer(path):
    return subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','640x480','-r','10','-i','-',
        '-threads','1','-c:v','libx264','-preset','veryfast','-crf','20','-pix_fmt','yuv420p',path],stdin=subprocess.PIPE)

def bgr(c): return np.array(c,float)[::-1]

def prism(a,b,r,col,n=10):
    a,b=np.asarray(a,float),np.asarray(b,float);d=b-a;d/=np.linalg.norm(d)+1e-12
    u=np.cross(d,[0.3,0.2,0.9]);u/=np.linalg.norm(u);v=np.cross(d,u)
    ang=np.linspace(0,2*np.pi,n,endpoint=False);ring=r*(np.cos(ang)[:,None]*u+np.sin(ang)[:,None]*v)
    T=[];C=[]
    for i in range(n):
        j=(i+1)%n;nr=ring[i]+ring[j];nr/=np.linalg.norm(nr)
        sh=0.6+0.5*max(0,nr@[0.4,-0.3,0.85])
        T+=[[a+ring[i],a+ring[j],b+ring[j]],[a+ring[i],b+ring[j],b+ring[i]],[a,a+ring[j],a+ring[i]],[b,b+ring[i],b+ring[j]]]
        C+=[np.array(col)*sh]*4
    return T,C

def arm(pts,V):
    """Links of the arm (dark, white wrist bracket) from the joint positions; the bracket joins hand and scoop."""
    T=[];C=[]
    base=[pts[0,0],pts[0,1],pts[0,2]*0+[0,0,0.10]]
    chain=[np.array([0,0,0.0]),np.array([0,0,0.10]),pts[2],pts[3],pts[4],pts[5],pts[6]]
    for k,(a,b) in enumerate(zip(chain[:-1],chain[1:])):
        if np.linalg.norm(b-a)<0.01: continue
        t,c=prism(a,b,[0.045,0.035,0.028,0.026,0.022,0.018][k],bgr((38,38,40)));T+=t;C+=c
    t,c=prism(pts[6],V[1],0.010,bgr((215,212,205)),6);T+=t;C+=c
    return T,C

def scoop(cam,V):
    """Four thin walls, shaded by orientation; the inside is darker than the outside."""
    T=sim.scoop_tris(V);C=[]
    cen=V.mean(0)
    for t in T:
        n=np.cross(t[1]-t[0],t[2]-t[0]);n/=np.linalg.norm(n)
        if n@(t.mean(0)-cen)<0: n=-n
        outside=n@(cam.pos-t.mean(0))>0
        sh=(0.75+0.5*max(0,(n if outside else -n)@[0.4,-0.3,0.85])) if outside else 0.55
        C.append(bgr((52,60,62))*sh)
    return T,np.array(C)

def rim_lines(img,cam,V):
    U=cam.tf(V);uv=(U[:,:2]/U[:,2:]*cam.f+[320,240]).astype(int)
    for a,b in [(0,1),(1,2),(2,3),(3,0)]:
        cv2.line(img,tuple(uv[a]),tuple(uv[b]),(86,88,80),2,cv2.LINE_AA)

def pea_colours(x0,first=None):
    rng=np.random.default_rng(3);n=len(x0)
    base=np.array([98,152,205.])   # BGR of split yellow peas
    return np.clip(base*rng.uniform(0.82,1.15,(n,1))+rng.normal(0,7,(n,3)),0,255)

def still(first,V0,par):
    """The first frame with the scoop and the peas in the box painted out."""
    bg=first.copy()
    z,rgb,idb=sim.buffers()
    pts=V0
    T=sim.scoop_tris(V0);sim.tris(sim.REAL,T,np.zeros((4,3)),np.ones(4),z,rgb,idb)
    hole=cv2.dilate((idb==1).astype(np.uint8),np.ones((7,7),np.uint8))
    bg=cv2.inpaint(bg,hole,5,cv2.INPAINT_TELEA)
    # repaint the inside of the box (hidden by peas while they are there)
    z,rgb,idb=sim.buffers()
    wall,base,outer,rim=sim.container_mesh(BOX)
    sim.tris(sim.REAL,wall,np.tile([150,156,162],(len(wall),1)),np.ones(len(wall)),z,rgb,idb)
    sim.tris(sim.REAL,base,np.tile([160,166,172],(len(base),1)),np.ones(len(base)),z,rgb,idb)
    z2,rgb2,id2=sim.buffers()
    sim.tris(sim.REAL,np.r_[outer,rim],np.zeros((len(outer)+len(rim),3)),np.ones(len(outer)+len(rim)),z2,rgb2,id2)
    inside=(idb==1)&~((id2==1)&(z2<z-0.002))
    bg[inside]=rgb[inside]
    return bg

def videos(out,first,X,pts,V,par):
    col=pea_colours(X[0]);r=par['d']/2*par['draw']
    bg=still(first,V[0],par)
    # near walls of the containers hide what is behind them: depth only, the photo stays
    zs,rgbs,ids=sim.buffers();sim.occluders(sim.REAL,zs,rgbs,ids,par)
    # table-height depth of the box floor must not hide peas
    cam2=look((0.80,-0.33,0.46),(0.34,0.09,0.03),560)
    zt=par['zt'];table=np.array([[[0.02,-0.35,zt],[0.75,-0.35,zt],[0.75,0.55,zt]],[[0.02,-0.35,zt],[0.75,0.55,zt],[0.02,0.55,zt]]])
    z2,rgb2,id2=sim.buffers(np.full((480,640,3),(40,38,36),np.uint8))
    sim.tris(cam2,table,np.array([[128,158,190],[126,156,188]]),[5,5],z2,rgb2,id2)
    sim.occluders(cam2,z2,rgb2,id2,par)
    w1=writer(os.path.join(out,'camera.mp4'));w2=writer(os.path.join(out,'novel.mp4'))
    for i in range(len(X)):
        a_t,a_c=arm(pts[i],V[i])
        for k,(cam,w) in enumerate(((sim.REAL,w1),(cam2,w2))):
            if k==0: z,rgb,idb=zs.copy(),bg.copy(),ids.copy()
            else:
                z,rgb,idb=z2.copy(),rgb2.copy(),id2.copy()
            T,C=scoop(cam,V[i]);sim.tris(cam,T,C,np.full(4,3),z,rgb,idb)
            sim.tris(cam,a_t,a_c,np.full(len(a_t),4),z,rgb,idb)
            sim.balls(cam,X[i],col,r,z,rgb,idb)
            # outline of the scoop rim where it is not hidden
            lines=rgb.copy();rim_lines(lines,cam,V[i])
            m=(idb==3);m=cv2.dilate(m.astype(np.uint8),np.ones((3,3),np.uint8))>0
            rgb[m]=lines[m]
            w.stdin.write(np.ascontiguousarray(rgb).tobytes())
    for w in (w1,w2): w.stdin.close();w.wait()

def look(pos,tgt,f):
    pos=np.array(pos,float);d=np.array(tgt,float)-pos;d/=np.linalg.norm(d)
    r=np.cross(d,[0,0,1]);r/=np.linalg.norm(r)
    return sim.Camera(pos,np.array([r,np.cross(d,r),d]),f)
