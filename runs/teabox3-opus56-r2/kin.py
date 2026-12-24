import numpy as np
D=np.pi/180
def rx(a):c,s=np.cos(a),np.sin(a);return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def ry(a):c,s=np.cos(a),np.sin(a);return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def rz(a):c,s=np.cos(a),np.sin(a);return np.array([[c,-s,0],[s,c,0],[0,0,1]])
# x forward (to box) , z up, elevation = ry(-el)
N=['f','camx','camy','camz','yaw','pitch','roll','a1','a2','a3','a4','a5','r0','L2','dS','dE','dW','jx','jy','jz','g0','g1','ax','ay','az','fx','fy','fz','wz','k1']
L1=.1126
def cam(p):
    # camera looks along its z; x right, y down
    R0=np.array([[-1,0,0],[0,0,-1],[0,-1,0.]]) # world->cam: image right = -x world; down=-z; depth=-y
    R=rz(p['roll'])@rx(p['pitch'])@ry(p['yaw'])@R0
    return R,np.array([p['camx'],p['camy'],p['camz']])
def proj(p,X):
    R,c=cam(p);Y=(np.atleast_2d(X)-c)@R.T
    x=Y[:,:2]/Y[:,2:];r2=(x**2).sum(1,keepdims=True)
    return x*(1+p['k1']*r2)*p['f']+[320,240]
def frames(p,q,g):
    q=np.asarray(q)*D
    B=rz(q[0]*p.get('s1',1)+p['a1'])
    e1=q[1]*(1+p.get('sag2',0))+p['a2'];e2=e1-q[2]*(1+p.get('sag3',0))+p['a3'];e3=e2-q[3]+p['a4']
    S=B@[p['r0'],0,0];R1=B@ry(-e1);E=S+R1@[L1,0,0];R2=B@ry(-e2);W=E+R2@[p['L2'],0,0]
    R3=B@ry(-e3);R4=R3@rx(q[4]*p.get('s5',1)+p['a5'])
    J=W+R3@[0,0,p['wz']]+R4@[p['jx'],p['jy'],p['jz']];RJ=R4@ry(-(p['g0']+p['g1']*g*D))
    return dict(B=(B,B*0@[0,0,0.]),L1=(R1,S),L2=(R2,E),H=(R3,W),G=(R4,W+R3@[0,0,p['wz']]),J=(RJ,J))
def pts(p,q,g):
    F=frames(p,q,g);o=lambda k,v:F[k][1]+F[k][0]@np.array(v)
    return dict(S=o('L1',[0,p['dS'],0]),E=o('L2',[0,p['dE'],0]),W=o('H',[0,p['dW'],0]),J=F['J'][1],A=o('J',[p['ax'],p['ay'],p['az']]),F=o('G',[p['fx'],p['fy'],p['fz']]))
