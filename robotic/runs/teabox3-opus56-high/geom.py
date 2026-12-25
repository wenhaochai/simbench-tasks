"""Geometry for drawing: triangle meshes attached to the MuJoCo bodies."""
import numpy as np
from scipy.spatial import ConvexHull
from model import *

def box_mesh(c, s, step=.03):
    """axis aligned box, faces subdivided"""
    c=np.array(c,float); h=np.array(s,float)/2; V=[];F=[]
    for ax in range(3):
        a,b=(ax+1)%3,(ax+2)%3
        for sg in(-1,1):
            na=max(1,int(np.ceil(2*h[a]/step))); nb=max(1,int(np.ceil(2*h[b]/step))); A=np.linspace(-h[a],h[a],na+1); B=np.linspace(-h[b],h[b],nb+1)
            o=sum(len(v) for v in V); g=np.zeros(((na+1)*(nb+1),3)); g[:,ax]=sg*h[ax]; g[:,a]=np.repeat(A,nb+1); g[:,b]=np.tile(B,na+1); V.append(g+c)
            i=(np.arange(na)[:,None]*(nb+1)+np.arange(nb)[None]).ravel()+o; q=np.stack([i,i+nb+1,i+nb+2,i+1],1)
            if sg<0: q=q[:,::-1]
            F+= [q[:,[0,1,2]],q[:,[0,2,3]]]
    return np.concatenate(V),np.concatenate(F)
def hull_mesh(P):
    P=np.asarray(P,float); H=ConvexHull(P); F=H.simplices.copy(); n=H.equations[:,:3]
    cr=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]); f=(cr*n).sum(1)<0; F[f]=F[f][:,::-1]; return P,F
def prism(poly, t0, t1, axis=0):
    """convex-ish fan prism of a 2D polygon (n,2) in the plane normal to axis"""
    poly=np.asarray(poly,float); n=len(poly); V=np.zeros((2*n,3)); o=[i for i in range(3) if i!=axis]
    V[:n,o]=poly; V[n:,o]=poly; V[:n,axis]=t0; V[n:,axis]=t1; F=[(0,i,i+1) for i in range(1,n-1)]+[(n,n+i+1,n+i) for i in range(1,n-1)]
    for i in range(n): j=(i+1)%n; F+=[(i,n+i,n+j),(i,n+j,j)]
    return V,np.array(F)

def scene_meshes(cal, ph=PHYS):
    """list of (name, body, V, F). Names starting with 'door' are the upper door panel."""
    d=cal.dim; W,H,t=d['W'],d['H'],d['t']; DB=ph['depth']; out=[]
    def add(name,body,m): out.append((name,body,m[0],m[1]))
    add('top','box',box_mesh((W/2,H-t/2,-DB/2),(W,t,DB))); add('bottom','box',box_mesh((W/2,t/2,-DB/2),(W,t,DB)))
    add('sideN','box',box_mesh((t/2,H/2,-DB/2),(t,H-2*t,DB))); add('sideF','box',box_mesh((W-t/2,H/2,-DB/2),(t,H-2*t,DB)))
    add('divider','box',box_mesh((W/2,(d['vd1']+d['vd2'])/2,-DB/2),(W-2*t,d['vd2']-d['vd1'],DB)))
    add('blue','box',box_mesh((W/2,(d['tb']+d['vd1'])/2,d['blue_n']-.002),(W-2*t-.001,d['vd1']-d['tb'],.004)))
    add('back','box',box_mesh((W/2,H/2,-DB+.001),(W-2*t,H-2*t,.002)))
    td,fn=d['td'],d['fn']; u0,u1=t+d['ga'],W-t-d['gb']; b=fn-td            # b: back side of the door panel
    add('door','door',box_mesh(((u0+u1)/2,(d['l0']+d['l1'])/2,fn-td/2),(u1-u0,d['l1']-d['l0'],td)))
    rr=d['l1']-.006; a=np.linspace(0,np.pi/2,16); pol=np.r_[[(.002,b)],np.stack([.002+rr*np.cos(a),b-rr*np.sin(a)],1)]
    for k,u in enumerate(np.linspace(u0+.001,u1-.0025,4)): add(f'card{k}','door',prism(pol,u,u+.0015,0))   # cardboard dividers
    add('drawerfloor','door',box_mesh((W/2,.002,b-rr/2),(u1-u0,.0015,rr)))
    add('fF','hand',hull_mesh(hull_pts(F_POLY))); add('fM','jaw',hull_mesh(hull_pts(M_POLY)))
    return out
