"""Builds the scene for one case and runs the particle simulation from the first frame to the last."""
import numpy as np,os
from scipy.interpolate import PchipInterpolator,CubicSpline
from scene import *
from dem import Sim
from surface import surface,height
_h=os.path.dirname(os.path.abspath(__file__))
P0=dict(r=.0027,rho=1195,kn=100.,zeta=.4,dt=2e-4,K=20,mu=.5,mur=.075,mu_s=.15,mur_s=.1,mu_t=.3,mur_t=.1,mu_b=.4,mur_b=.1,
        level=.039,slope=(0.,0.),tap=0.,vs=.008,calm=100,seed=0,pack='pack.npz',lam=5.,dl=0.)
def path(t,joints,grip,dt_block,per_frame,tap=0.):
    """hand poses on a fine time grid; frame k is at block k*per_frame"""
    n=len(t);tt=t[0]+np.arange((n-1)*per_frame+1)*(t[-1]-t[0])/((n-1)*per_frame)+LAG
    q=PchipInterpolator(t,joints,axis=0)(np.clip(tt,t[0],t[-1]));g=np.interp(tt,t,grip)
    M,p=hand(q,g);return np.concatenate([M.reshape(-1,9),p],1)
def first_scoop(joints,grip):
    M,p=hand(joints[:1],grip[:1]);return [q@M[0].T+p[0] for q in scoop_polys()]
class World:
    def __init__(w,tray_pose,p={},T=.1,first=None,scoop=None):
        w.p=p=dict(P0,**p);w.per=max(1,round(T/p['K']/p['dt']));p['dt']=T/w.per/p['K']   # whole blocks per frame
        r=p['r'];w.m=m=p['rho']*4/3*np.pi*r**3;I=.4*m*r*r;w.tray=tray_pose
        d=np.load(os.path.join(_h,p['pack']));x=d['x'].astype(float);q=d['q'].astype(float)
        s=r/.0027;x=x*s
        # cut the settled pack along the pea surface seen in the first frame (flat if that is not available)
        lv=p['dl']+(height(surface(first,scoop,p['level'],p['lam']),x[:,:2]) if first is not None else p['level']+p['slope'][0]*x[:,0]+p['slope'][1]*x[:,1])
        k0=(BOX['zr']-x[:,2])/(BOX['zr']-BOX['zb'])
        k=(x[:,2]+r*.6<lv)&(abs(x[:,0])<BOX['a']-BOX['ta']*k0-r)&(abs(x[:,1])<BOX['b']-BOX['tb']*k0-r)
        x=x[k];q=q[k];x=place(x,BOX_POSE);w.n=len(x)
        if p['seed']:x=x+np.random.default_rng(p['seed']).normal(0,3e-5,x.shape)   # other microscopic start state
        kn=p['kn'];z=p['zeta'];c=lambda me:2*z*np.sqrt(kn/me)
        mat=lambda me,mu,mr:[kn,c(me),.5*c(me),mu,mr]
        s=w.s=Sim(w.n,[r],[[0,0,0]],m,I,p['dt'],mat(m/2,p['mu'],p['mur']),[mat(m,p['mu_t'],p['mur_t']),mat(m,p['mu_b'],p['mur_b']),mat(m,p['mu_s'],p['mur_s']),mat(m,p['mu_b'],p['mur_b'])])
        for f in container(TRAY,tray_pose)[2]:s.wall(f,0,0,.0)
        for f in container(BOX,BOX_POSE,3)[2]:s.wall(f,0,1,.0)
        for f in scoop_polys():s.wall(f,1,2,SCOOP_T/2)
        s.wall([[-.2,-.5,TABLE],[1.,-.5,TABLE],[1.,1.,TABLE],[-.2,1.,TABLE]],0,3,0)
        s.init(x,q);s.opts(p["vs"],p["vs"]/r,p["calm"],p['K']*p['dt']*1.15,.0008);s.sleep(1)
    def grams(w,x):
        l=local(x,w.tray[:3]);return 1000*w.m*((abs(l[:,0])<TRAY['a'])&(abs(l[:,1])<TRAY['b'])&(x[:,2]>TRAY['zb']-.004)&(x[:,2]<TRAY['zr'])).sum()
def simulate(w,t,joints,grip,on_frame):
    p=w.p;bl=p['K']*p['dt'];per=w.per
    M=path(t,joints,grip,bl,per,p['tap'])
    w.s.run(np.repeat(M[:1],int(.3/bl),0),p['K'])   # settle the start state under gravity, robot at rest
    x,q,z=w.s.get();on_frame(0,x,q,M[0])
    for k in range(1,len(t)):
        w.s.run(M[(k-1)*per:k*per+1],p['K']);x,q,z=w.s.get();on_frame(k,x,q,M[k*per])
