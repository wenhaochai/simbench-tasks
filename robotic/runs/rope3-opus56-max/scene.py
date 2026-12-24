"""Calibrated camera, arm kinematics (public SO-100 model) and world frame.
World: origin under the arm base, z up, z=0 is the counter top; metres."""
import json,os
import numpy as np
C=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'calib.json')))
Rcw,tcw,Rwb,twb=(np.array(C[k]) for k in ('Rcw','tcw','Rwb','twb')); EYE=-Rcw.T@tcw
def project(P):
    """world points (n,3) -> pixels (n,2), depth (n,)"""
    X=np.asarray(P)@Rcw.T+tcw; z=np.maximum(X[:,2],1e-3); x,y=X[:,0]/z,X[:,1]/z; r2=np.minimum(x*x+y*y,1.2); g=1+C['k1']*r2+C['k2']*r2*r2
    return np.stack([C['f']*x*g+C['cx'],C['f']*y*g+C['cy']],1),X[:,2]
def rays(uv):
    """pixels (n,2) -> world directions with unit depth"""
    d=(np.asarray(uv,float)-[C['cx'],C['cy']])/C['f']; u=d.copy()
    for _ in range(12):
        r2=(u*u).sum(1); u=d/(1+C['k1']*r2+C['k2']*r2*r2)[:,None]
    return np.c_[u,np.ones(len(u))]@Rcw
def on_plane(uv,z):
    r=rays(uv); t=(np.asarray(z)-EYE[2])/r[:,2]; return EYE+r*t[:,None]
def quat2mat(q):
    q=np.asarray(q,float); q=q/np.linalg.norm(q); w,x,y,z=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],[2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],[2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
CHAIN=[('Rotation_Pitch',[0,-0.0452,0.0165],[0.707105,0.707108,0,0],1),('Upper_Arm',[0,0.1025,0.0306],[0.707109,0.707105,0,0],0),
 ('Lower_Arm',[0,0.11257,0.028],[0.707109,-0.707105,0,0],0),('Wrist',[0,0.0052,0.1349],[0.707109,-0.707105,0,0],0),
 ('Fixed_Jaw',[0,-0.0601,0],[0.707109,0,0.707105,0],1),('Moving_Jaw',[-0.0202,-0.0244,0],[0,0,1,0],2)]
def joint_angles(rob):
    """recorded motion -> model joint angles in rad, one row per frame"""
    q=np.deg2rad(rob['joints']*np.array([-1,-1,1,1,1.]))+np.array(C['off']); return np.c_[q,C['grip'][0]+C['grip'][1]*rob['gripper']]
