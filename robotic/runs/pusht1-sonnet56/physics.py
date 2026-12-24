"""Quasi-static planar pushing: T block (two rectangles) on a table, pushed by a round stick.
Ellipsoidal limit surface for table friction, Coulomb friction between stick and block."""
import math
import numpy as np

def rects(g):
    """Block in its own frame (origin = centre of the bar, stem towards +y): (x0,x1,y0,y1)."""
    Lb,wb,ls,ws=g[:4]
    return [(-Lb/2,Lb/2,-wb/2,wb/2),(-ws/2,ws/2,wb/2,wb/2+ls)]

def com_y(g):
    Lb,wb,ls,ws=g[:4]
    return ws*ls*(wb/2+ls/2)/(Lb*wb+ws*ls)

def _contact(R,px,py,r):
    """Deepest contact of a disc with the union of rectangles: (depth, contact x,y, inward normal)."""
    best=None
    for x0,x1,y0,y1 in R:
        qx=min(max(px,x0),x1); qy=min(max(py,y0),y1)
        dx,dy=qx-px,qy-py; d=math.hypot(dx,dy)
        if d>1e-12:
            dep=r-d; n=(dx/d,dy/d)
        else:  # centre inside: leave through the nearest face
            faces=[(px-x0,(1,0),x0,py),(x1-px,(-1,0),x1,py),(py-y0,(0,1),px,y0),(y1-py,(0,-1),px,y1)]
            # the face between stem and bar is not a real face
            faces=[f for f in faces if not any(a<f[2]-f[1][0]*1e-6<b and c_<f[3]-f[1][1]*1e-6<d_ for a,b,c_,d_ in R)] or faces
            m,n,qx,qy=min(faces,key=lambda f:f[0]); dep=r+m
        if dep>0 and (best is None or dep>best[0]): best=(dep,qx,qy,n[0],n[1])
    return best

def simulate(pose0,tip,p,g,dt=0.1,step=0.001):
    """pose0=(x,y,theta) of the block frame; tip (N,2) measured stick positions.
    p: dict c (limit-surface radius, m), mu, r (stick radius), ox, oy (tip offset), com (CoM shift), lag (s)."""
    R=rects(g); gy=com_y(g)+p['com']; gx=p.get('comx',0.0)
    c2=p['c']**2; mu=p['mu']; r=p['r']
    N=len(tip); t=np.arange(N)*dt; ts=t-p['lag']
    tx=np.interp(ts,t,tip[:,0])+p['ox']; ty=np.interp(ts,t,tip[:,1])+p['oy']
    x,y,th=map(float,pose0)
    cs,sn=math.cos(th),math.sin(th)
    X=x+cs*gx-sn*gy; Y=y+sn*gx+cs*gy          # world position of the CoM
    out=np.empty((N,3)); out[0]=pose0
    tx=tx.tolist(); ty=ty.tolist()
    for k in range(1,N):
        ax,ay,bx,by=tx[k-1],ty[k-1],tx[k],ty[k]
        n=max(1,int(math.ceil(math.hypot(bx-ax,by-ay)/step)))
        px,py=ax,ay
        for s in range(1,n+1):
            qx=ax+(bx-ax)*s/n; qy=ay+(by-ay)*s/n
            mx,my=qx-px,qy-py; px,py=qx,qy
            for it in range(4):
                cs,sn=math.cos(th),math.sin(th)
                dx,dy=qx-X,qy-Y
                if dx*dx+dy*dy>0.04: break
                lx=cs*dx+sn*dy+gx; ly=-sn*dx+cs*dy+gy
                hit=_contact(R,lx,ly,r)
                if hit is None or hit[0]<2e-6: break
                dep,hx,hy,nx,ny=hit
                rx,ry=hx-gx,hy-gy                    # contact point from the CoM (body frame)
                # contact point motion = M f
                a=1+ry*ry/c2; b=-rx*ry/c2; d=1+rx*rx/c2
                tgx,tgy=-ny,nx
                mt=(cs*mx+sn*my)*tgx+(-sn*mx+cs*my)*tgy if it==0 else 0.0
                ux=dep*nx+mt*tgx; uy=dep*ny+mt*tgy
                det=a*d-b*b
                fx=(d*ux-b*uy)/det; fy=(-b*ux+a*uy)/det
                fn=fx*nx+fy*ny; ft=fx*tgx+fy*tgy
                if fn<=0 or abs(ft)>mu*fn:           # sliding: force on the edge of the friction cone
                    sg=1.0 if ft>0 else -1.0
                    ex=nx+sg*mu*tgx; ey=ny+sg*mu*tgy
                    k_=dep/(nx*(a*ex+b*ey)+ny*(b*ex+d*ey))
                    fx=k_*ex; fy=k_*ey
                X+=cs*fx-sn*fy; Y+=sn*fx+cs*fy
                th+=(rx*fy-ry*fx)/c2
        cs,sn=math.cos(th),math.sin(th)
        out[k]=(X-(cs*gx-sn*gy),Y-(sn*gx+cs*gy),th)
    return out
