"""Shapes of the arm for drawing (the parts that never touch the box): lists of (body, material, V, F) in the link frames, metres."""
import numpy as np
from scipy.spatial import ConvexHull
from geom import box_mesh, hull_mesh, prism

def bx(x0,x1,y0,y1,z0,z1): return box_mesh(((x0+x1)/2,(y0+y1)/2,(z0+z1)/2),(x1-x0,y1-y0,z1-z0),step=.2)
def disc(c, r, ax, h, n=16):
    """flat cylinder, centre c, radius r, thickness h along axis ax"""
    a=np.linspace(0,2*np.pi,n,endpoint=False); P=np.zeros((2*n,3)); o=[i for i in range(3) if i!=ax]
    P[:,o[0]]=np.tile(r*np.cos(a),2); P[:,o[1]]=np.tile(r*np.sin(a),2); P[:n,ax]=-h/2; P[n:,ax]=h/2; return hull_mesh(P+np.array(c,float))
def plate(y0, y1, z1, hw, r):
    """side plate of a U bracket: ends just past the joint (origin), width 2 hw, up to z1"""
    p=np.array([(-hw,.0045),(-.0075,-.0030),(.0075,-.0030),(hw,.0045),(hw,z1),(-hw,z1)]); return prism(p,y0,y1,1)
YN,YF=.0197,-.0164      # outer faces of the horns (calibrated)

def servo(out, b, z0, z1, dz=0):
    """servo body with label between z0 and z1 of body b, shaft along y"""
    out.append((b,'black',*bx(-.0080,.0125,-.0140,.0175,z0,z1)))
    out.append((b,'label',*bx(-.0025,.0060,.0174,.0181,z0+.013,z0+.026)))
    out.append((b,'bracket',*bx(-.0100,.0140,-.0160,.0195,z0-.0045,z0+.003)))
    for s in(-1,1):
        out.append((b,'bracket',*bx(s*.0100-.0005,s*.0100+.0045,.0176,.0192,z0-.002,z0+.012)))
        out.append((b,'steel',*disc((s*.0100+.002,.0200,z0+.008),.0016,1,.002,8)))
def joint(out, b, L=.0235):
    """U bracket that turns around the joint of body b, with the two horn discs"""
    for y0,y1 in((YN-.002,YN-.0005),(YF+.0005,YF+.002)): out.append((b,'bracket',*plate(y0,y1,L,0.0118,.0085)))
    out.append((b,'bracket',*bx(-.0125,.0125,YF+.0005,YN-.0005,L-.002,L)))
    out.append((b,'steel',*disc((0,YN-.0024,0),.0098,1,.0016,24))); out.append((b,'steel',*disc((0,YF+.0024,0),.0098,1,.0016,24)))
    for x,z in((-.0055,.0025),(.0055,.0025),(0,.0085),(0,.0)): 
        out.append((b,'steel',*disc((x,YN+.0008,z),.0020 if z else .0014,1,.0025,10)))
def beam(out, b, z0, z1):
    """middle part of a link: two brackets back to back with cross shaped holes"""
    zc=(z0+z1)/2
    out.append((b,'bracket',*bx(-.0115,.0115,YN-.0025,YN-.0008,z0,z1))); out.append((b,'bracket',*bx(-.0115,.0115,YF+.0008,YF+.0025,z0,z1)))
    out.append((b,'bracket',*bx(.0100,.0115,YF+.001,.0035,z0,z1)))
    for c in(z0+.0008,z1-.0008): out.append((b,'bracket',*bx(-.0115,.0115,YF+.001,YN-.001,c-.0008,c+.0008)))
    out.append((b,'hole',*disc((0,YN-.0006,zc),.0034,1,.0004,14))); out.append((b,'hole',*disc((.0117,-.0060,zc),.0034,0,.0004,14)))
    for u,w in((-.008,0),(.008,0),(0,-.008),(0,.008)):
        m='steel' if w==0 else 'hole'; r=.0019 if w==0 else .0011
        out.append((b,m,*disc((u,YN-.0002,zc+w),r,1,.002 if w==0 else .0012,8))); out.append((b,m,*disc((.0120,-.0060+u,zc+w),r,0,.0018 if w==0 else .0010,8)))

def loft(S):
    """convex body through rectangles (x0,x1,y0,y1,z), corners cut"""
    P=[]
    for x0,x1,y0,y1,z in S:
        c=.004; P+=[(x,y,z) for x,y in((x0+c,y0),(x1-c,y0),(x1,y0+c),(x1,y1-c),(x1-c,y1),(x0+c,y1),(x0,y1-c),(x0,y0+c))]
    return hull_mesh(np.array(P))
def rbox(x0,x1,y0,y1,z0,z1,c): return hull_mesh(np.r_[[(x,y,z) for x in(x0+c,x1-c) for y in(y0,y1) for z in(z0,z1)],[(x,y,z) for x in(x0,x1) for y in(y0+c,y1-c) for z in(z0,z1)]])

def grip_parts(cal, g):
    """gripper body (turns with the roll joint) and moving finger; g: sizes in mm, fitted to the orange silhouette. The finger tips are the contact hulls"""
    from model import F_POLY,M_POLY,hull_pts
    g={k:v/1000 for k,v in g.items()}; out=[]; b='hand'; P=cal.h['P']
    out.append((b,'servo2',*hull_mesh(np.array([(x,y,z) for x in(P[0]-.0090,P[0]+g['sx1']) for y,z0 in((g['y0']+.002,.007),(g['y1']-.002,g['pz0']+.004)) for z in(z0,g['sz1'])]))))
    out.append((b,'orange',*hull_mesh(np.array([(x,y,z) for x in(-g['px0'],g['px1']) for y,z0 in((g['y0'],.002),(g['y1'],g['pz0'])) for z in(z0,z0+.006)]))))      # slanted back plate
    out.append((b,'orange',*loft([(g['bx0'],g['px1'],g['y0'],g['y1'],g['pz0']+.001),(g['bx0'],g['mx1'],g['y0']+.0005,g['y1']-.0005,g['mz']),(g['bx0'],.038,g['ny0'],g['ny1'],g['nz'])])))
    out.append((b,'orange',*bx(-g['px0'],g['bx0']+.002,g['y1']-g['ct'],g['y1'],g['pz0'],g['cz']))); out.append((b,'orange',*bx(-g['px0'],g['bx0']+.002,g['y0'],g['y0']+g['ct'],g['pz0'],g['cz'])))
    f=hull_pts(F_POLY); top=f[f[:,2]<f[:,2].min()+.001]; out.append((b,'orange',*hull_mesh(np.r_[top,[(x,y,g['nz']) for x in(g['bx0']+.003,.038) for y in(g['ny0'],g['ny1'])]]))); out.append((b,'orange',*hull_mesh(f)))
    b='jaw'; f=hull_pts(M_POLY); top=f[f[:,2]<f[:,2].min()+.001]; r=g['jr']
    a=np.linspace(np.pi/2,3*np.pi/2,8); pol=np.r_[np.stack([P[2]+r*np.cos(a),P[0]+r*np.sin(a)],1),[(g['jz'],P[0]-r),(g['jz'],P[0]+g['jx'])]][:,::-1]
    out.append((b,'orange',*prism(pol,g['y1']+.0003,g['y1']+g['jt'],1))); out.append((b,'orange',*prism(pol,g['y0']-g['jt'],g['y0']-.0003,1)))
    out.append((b,'orange',*hull_mesh(np.r_[top,[(x,y,g['jz']+z) for x in(P[0]-r,P[0]+g['jx']) for y in(g['y0']-g['jt'],g['y1']+g['jt']) for z in(-.004,0)]]))); out.append((b,'orange',*hull_mesh(f)))
    for x,z in((-.005,-.005),(.005,-.005),(-.005,.005),(.005,.005)): out.append((b,'steel',*disc((P[0]+x,g['y1']+g['jt'],P[2]+z),.0022,1,.002,10)))
    return out
GRIP=dict(sx0=11.29,sx1=9.12,sz0=8.51,sz1=52.07,y0=-15.91,y1=18.27,px0=26.29,px1=30.04,pz0=19.56,pz1=21.54,bx0=-4.26,mx1=29.88,mz=33.91,ny0=-8.14,ny1=18.47,nz=47.53,ct=5.15,cz=29.19,jr=6.92,jx=9.5,jz=52.23,jt=3.72)

def arm_parts(cal):
    p=cal.p; h=p['h']; T=h-.0655; out=[]                       # T: height of the table in the robot frame
    b='base'                                                    # foot, does not move
    out.append((b,'black',*bx(-.0100,.0105,-.0100,.0100,T+.003,T+.026))); 
    for y0,y1 in((.0165,.0180),(-.0180,-.0165)): out.append((b,'bracket',*bx(-.012,.012,y0,y1,T,T+.027)))
    out.append((b,'bracket',*bx(-.016,.016,-.018,.018,T,T+.002)))
    b='pan'; zb=h-.0375
    out.append((b,'steel',*disc((0,0,zb-.0055),.0098,2,.002,20)))
    servo(out,b,zb,h+.0095)
    b='upper'; joint(out,b); beam(out,b,.0245,p['L1']-.0405); servo(out,b,p['L1']-.0355,p['L1']+.0095)
    b='fore'; joint(out,b); beam(out,b,.0245,p['L2']-.0405); servo(out,b,p['L2']-.0355,p['L2']+.0095)
    b='wrist'                                                    # bracket to the roll servo points along -x here
    J=[]; joint(J,b,.0225); out+=[(b_,m,np.stack([-V[:,2],V[:,1],V[:,0]],1),F) for b_,m,V,F in J]
    hx,hy=cal.h['hx'],cal.h['hy']
    out.append((b,'servo2',*bx(hx-.0105,hx+.0125,hy-.0180,hy+.0095,-.0270,.0160)))
    out.append((b,'bracket',*bx(-.0245,-.0225,-.0160,.0195,-.0125,.0125)))
    # gripper body (turns with the roll joint) and moving finger; the finger tips are the hulls used for the contact
    from model import F_POLY,M_POLY,hull_pts
    out+=grip_parts(cal,GRIP); return out
