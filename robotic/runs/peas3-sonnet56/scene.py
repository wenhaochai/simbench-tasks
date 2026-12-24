"""Fitted constants (from the dev videos) and the arm's forward kinematics."""
import numpy as np
from scipy.spatial.transform import Rotation as R
# Kinematic chain fitted to robot.npz joints -> hand (exact to 1e-15 m): base offset, then 6 (axis, offset).
LINKS=np.array([[ 0.      , 0.      , 0.84493 ],
  [ 0.02    ,-0.026232,-0.74093 ],
  [-0.264   , 0.009039,-0.      ],
  [ 0.245   , 0.018092, 0.06    ],
  [ 0.074   ,-0.000899,-0.015189],
  [ 0.043554,-0.      , 0.015189],
  [ 0.126446, 0.      , 0.      ]])
AXES=np.array([[ 0., 0., 1.],
  [ 0., 1., 0.],
  [-0.,-1.,-0.],
  [-0.,-1.,-0.],
  [-0.,-0.,-1.],
  [ 1., 0., 0.]])
CAM_ROT=np.array([ 1.947941, 1.933448,-0.477154])   # world->camera rotation vector
CAM_POS=np.array([0.714503,0.234202,0.478016])
FOCAL=473.292
SCOOP=np.array([[ 0.030859,-0.055758,-0.035143],
  [-0.018955, 0.007387,-0.033947],
  [ 0.035187, 0.073269,-0.030988],
  [ 0.155965, 0.009226,-0.024455],
  [ 0.035   , 0.008   ,-0.065   ]])  # hand frame: rim A,M,B,T and keel K
BOX=dict(cx=0.3829,cy=-0.0060,yaw=-0.0706,L=0.2205,W=0.1479,h=0.1076,inset=0.0105)
TRAY=dict(cx=0.3676,cy=0.2333,yaw=-0.0191,L=0.1905,W=0.1284,h=0.0510,inset=0.0069)

def fk(q):
    """joints (n,6) -> joint positions (n,7,3), hand rotations (n,3,3); the hand is the last position."""
    n=len(q);Rm=np.broadcast_to(np.eye(3),(n,3,3));x=np.broadcast_to(LINKS[0],(n,3)).copy();pts=[x]
    for k in range(6):
        Rm=Rm@R.from_rotvec(np.outer(q[:,k],AXES[k])).as_matrix()
        x=x+Rm@LINKS[k+1];pts.append(x)
    return np.stack(pts,1),Rm
