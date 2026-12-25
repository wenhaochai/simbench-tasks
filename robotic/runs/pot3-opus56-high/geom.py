"""Shapes (units 0.1 m, kitchen frame / body frames) shared by the mask renderer and the video renderer."""
import numpy as np
from raster import *
SINK=(4.08,6.37,2.20,4.29,.34)  # x0,x1,y0,y1,corner radius of the opening
TOP=(-.25,6.95,1.38,5.27); STOVE=(.64,2.80,1.98,4.80)
def rrect(x0,x1,y0,y1,r,n=8):
    o=[]
    for (cx,cy),a0 in zip(((x1-r,y1-r),(x0+r,y1-r),(x0+r,y0+r),(x1-r,y0+r)),(0,90,180,270)):
        a=np.radians(a0+np.linspace(0,90,n)); o.append(np.c_[cx+r*np.cos(a),cy+r*np.sin(a)])
    return np.concatenate(o)
def pot_mesh(P,t=.03):
    q=P['pot']; R,H,Rb,cr=q['R'],q['H'],q['Rb'],q['cr']; rb,z1,z2=q['band']; Lh,w1,w2=q['handle']; h1,h2=q['hz']; m=Mesh()
    out=[(0.001,0),(Rb-cr,0),(Rb-.3*cr,.3*cr),(Rb,cr)]; V,F=lathe(out+[(np.interp(z1,[cr,H],[Rb,R]),z1)]); m.add(V,F,'pot')
    V,F=lathe([(rb,z1),(rb,z2)]); m.add(V,F,'band')
    V,F=lathe([(np.interp(z1,[cr,H],[Rb,R]),z1),(rb,z1)]); m.add(V,F,'band'); V,F=lathe([(rb,z2),(R,z2)]); m.add(V,F,'band')
    V,F=lathe([(np.interp(z2,[cr,H],[Rb,R]),z2),(R,H-.008),(R-.008,H),(R-t+.008,H),(R-t,H-.008)]); m.add(V,F,'rim')
    V,F=lathe([(R-t,H-.008),(Rb-t,cr),(Rb-cr,t),(.001,t)]); m.add(V,F,'inner')
    for sg in (1,-1):
        # handle: trapezoid tab whose inner edge follows the band
        a=np.linspace(-1,1,7)*np.arcsin(w1/rb); o=np.c_[rb*.995*np.cos(a),rb*.995*np.sin(a)]; e=np.c_[np.full(7,rb+Lh),np.linspace(-1,1,7)*w2]
        top=np.r_[np.c_[o,np.full(7,h2)],np.c_[e,np.full(7,h2)]]; bot=top-[0,0,h2-h1]; k=np.arange(6); q=np.r_[np.c_[k,k+1,k+8],np.c_[k,k+8,k+7]]
        rim=np.r_[np.arange(7),np.arange(13,6,-1)]; rn=np.roll(rim,-1); side=np.r_[np.c_[rim,rn,rn+14],np.c_[rim,rn+14,rim+14]]; hv=np.r_[top,bot]*[sg,sg,1]
        m.add(hv,q,'handle'); m.add(hv,q+14,'handle'); m.add(hv,side,'handle')
    return m.done()
def finger_mesh(P,g,sg,D):
    """finger body in tool frame, g = half gap [0.1 m], sg = side"""
    w,t,tip=D['pad_w']*10,D['pad_t']*10,D['tip']*10; z0=1.130; m=Mesh()
    v=[[x,sg*(g+y),z] for x in (-w,w) for y in (0,t) for z in (z0+tip-.52,z0+tip)]; m.add(*hexa(v),'finger')
    return m.done()
def occluder_static(P):
    zc=P['z']['counter']; x0,x1,y0,y1,r=SINK; X0,X1,Y0,Y1=TOP; m=Mesh()
    q=lambda a,b,c,d:m.add([[a,c,zc],[b,c,zc],[b,d,zc],[a,d,zc]],[[0,1,2],[0,2,3]],'counter')
    q(X0,x0,Y0,Y1); q(x1,X1,Y0,Y1); q(x0,x1,Y0,y0); q(x0,x1,y1,Y1)
    o=rrect(*SINK).reshape(4,-1,2)                       # rounded corners of the opening
    for arc,c in zip(o,((x1,y1),(x0,y1),(x0,y0),(x1,y0))):
        n=len(arc); V=np.c_[np.r_[arc,[c]],np.full(n+1,zc)]; k=np.arange(n-1); m.add(V,np.c_[k,k+1,np.full(n-1,n)],'counter')
    m.add([[X0-1,Y0,zc],[X1+1,Y0,zc],[X1+1,Y0,-7],[X0-1,Y0,-7]],[[0,1,2],[0,2,3]],'front'); return m.done()
