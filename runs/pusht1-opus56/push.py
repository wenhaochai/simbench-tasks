"""Planar rigid-body dynamics: T on a table (dry friction, ellipsoidal limit surface) pushed by a round stick that follows the measured path."""
import math,numpy as np
from geom import rects,centroid
def boxes(s):
    g=centroid(s);return [(a,b,c-g[1],d-g[1]) for a,b,c,d in rects(s)]
def gyr2(s):
    L,w,v,H,h=s;g=centroid(s)[1];A=L*w;l=H-w;B=v*l
    return (A*((L*L+w*w)/12+(w/2+g)**2)+B*((l*l+v*v)/12+(w+l/2+g)**2))/(A+B)
def contacts(bx,x,y,r):
    """circle (x,y,r) in the body frame against the T: list of (depth, nx, ny, px, py), n points from stick into block"""
    out=[]
    (a0,b0,c0,d0),(a1,b1,c1,d1)=bx
    if x<a0-r or x>b0+r or y<c1-r or y>d0+r:return out
    # solid polygon edges, counter-clockwise
    P=((a0,d0),(a0,c0),(a1,c0),(a1,c1),(b1,c1),(b1,c0),(b0,c0),(b0,d0))
    inside=(a0<x<b0 and c0<y<d0) or (a1<x<b1 and c1<y<=c0)
    if inside:
        best=None
        for i in range(8):
            p=P[i];q=P[(i+1)%8];ex=q[0]-p[0];ey=q[1]-p[1];l2=ex*ex+ey*ey
            t=min(1,max(0,((x-p[0])*ex+(y-p[1])*ey)/l2));cx=p[0]+t*ex;cy=p[1]+t*ey;d=math.hypot(x-cx,y-cy)
            if best is None or d<best[0]:l=math.sqrt(l2);best=(d,-ey/l,ex/l,cx,cy)   # inward normal of a ccw edge
        d,nx,ny,cx,cy=best;return [(r+d,nx,ny,cx,cy)]
    for i in range(8):
        p=P[i];q=P[(i+1)%8];ex=q[0]-p[0];ey=q[1]-p[1]
        if ex*(y-p[1])-ey*(x-p[0])>0:continue   # on the inner side of this edge
        t=((x-p[0])*ex+(y-p[1])*ey)/(ex*ex+ey*ey);t=min(1,max(0,t));cx=p[0]+t*ex;cy=p[1]+t*ey;dx=cx-x;dy=cy-y;d=math.hypot(dx,dy)
        if d<r and d>1e-9:
            n=(r-d,dx/d,dy/d,cx,cy)
            if not any(abs(n[1]*m[1]+n[2]*m[2])>.9 for m in out):out.append(n)
    return out
DEF=dict(mu=.3,a=3.,c=1.,r=.013,dx=0.,dy=0.,lag=0.,cx=0.,cy=0.,kv=0.)
def simulate(s,p0,t,tip,par,sub=25,i0=0,i1=None):
    """par: mu stick-block friction, a = table friction*g, c = torsion factor (x gyration radius), r stick radius,
    dx,dy tip offset, lag (s), kv friction growth with speed (per 0.1 m/s), cx,cy pressure centre offset in the body. Returns poses at frames i0..i1-1."""
    k={**DEF,**par};bx=boxes(s);i1=len(t) if i1 is None else i1
    r2=gyr2(s);iI=1/r2;c2=(k['c']**2)*r2;mu=k['mu'];R=k['r'];xc,yc=k['cx'],k['cy']
    n=(i1-1-i0)*sub+1
    tt=np.interp(np.linspace(i0,i1-1,n),np.arange(len(t)),t)-k['lag']
    X=(np.interp(tt,t,tip[:,0])+k['dx']).tolist();Y=(np.interp(tt,t,tip[:,1])+k['dy']).tolist();tt=np.interp(np.linspace(i0,i1-1,n),np.arange(len(t)),t).tolist()
    x,y,th=map(float,p0);vx=vy=w=0.;out=[(x,y,th)];reach=.2
    for j in range(1,n):
        h=tt[j]-tt[j-1];cs=[];px,py=X[j],Y[j]
        co=math.cos(th);si=math.sin(th)
        if abs(px-x)<reach and abs(py-y)<reach:
            ux=px-x;uy=py-y
            for d,nx,ny,qx,qy in contacts(bx,co*ux+si*uy,-si*ux+co*uy,R):
                Nx=co*nx-si*ny;Ny=si*nx+co*ny;rx=co*qx-si*qy;ry=si*qx+co*qy
                rn=rx*Ny-ry*Nx;rt=rx*Nx+ry*Ny   # tangent = (-Ny,Nx)
                cs.append([Nx,Ny,rn,rt,1/(1+rn*rn*iI),1/(1+rt*rt*iI),0.,0.,d])
        if cs or vx or vy or w:
            # stick velocity is implied by positions: correct the depth found after the stick has moved
            pvx=(px-X[j-1])/h;pvy=(py-Y[j-1])/h
            fx=fy=ft=0.;F=k['a']*h*(1+k['kv']*math.sqrt(vx*vx+vy*vy+c2*w*w)/.1)
            ox=co*xc-si*yc;oy=si*xc+co*yc   # pressure centre
            m0=1/(max(1.,k['c']**2)+(oy*oy+ox*ox)*iI)   # step in the metric of the ellipsoid: f || (v, c2*w)
            for it in range(12 if cs else 1):
                for q in cs:
                    Nx,Ny,rn,rt,mn,mt,ln,lt,d=q
                    vn=vx*Nx+vy*Ny+w*rn
                    l=max(0.,ln+mn*(max(0.,d-2e-5)/h*.5-vn));dl=l-ln;q[6]=l
                    vx+=dl*Nx;vy+=dl*Ny;w+=dl*rn*iI
                    vt=-(vx-pvx)*Ny+(vy-pvy)*Nx+w*rt
                    b=mu*l;l2=min(b,max(-b,lt-mt*vt));dl=l2-lt;q[7]=l2
                    vx-=dl*Ny;vy+=dl*Nx;w+=dl*rt*iI
                # table friction: impulse at the pressure centre, projected on the ellipsoid
                gx=fx-m0*(vx-w*oy);gy=fy-m0*(vy+w*ox);gt=ft-m0*c2*w
                m=math.sqrt(gx*gx+gy*gy+gt*gt/c2)
                if m>F:z=F/m;gx*=z;gy*=z;gt*=z
                ex=gx-fx;ey=gy-fy;et=gt-ft;fx,fy,ft=gx,gy,gt
                vx+=ex;vy+=ey;w+=(et+ox*ey-oy*ex)*iI
            if not cs and abs(vx)+abs(vy)+abs(w)*.05<1e-5:vx=vy=w=0.
            x+=vx*h;y+=vy*h;th+=w*h
        if j%sub==0:out.append((x,y,th))
    return np.array(out)
