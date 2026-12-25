"""Robot: kinematics and convex parts (used for collision and rendering)."""
import numpy as np
# AgileX Piper, modified DH (verified against the recorded hand pose: <0.1 mm)
A=np.array([0,0,.28503,-.02198,0,0]); AL=np.array([0,-1,0,1,-1,1])*np.pi/2
D=np.array([.123,0,0,.25075,0,.091]); OFF=np.radians([0,-172.22,-102.78,0,0,0])
def dh(a,al,th,d):
    ca,sa,ct,st=np.cos(al),np.sin(al),np.cos(th),np.sin(th)
    return np.array([[ct,-st,0,a],[st*ca,ct*ca,-sa,-sa*d],[st*sa,ct*sa,ca,ca*d],[0,0,0,1.]])
def frames(q):
    """poses of the base and the 6 link frames for joint angles q"""
    th=q+OFF; T=np.eye(4); out=[T.copy()]
    for i in range(6): T=T@dh(A[i],AL[i],th[i],D[i]); out.append(T.copy())
    return out
ang=np.linspace(0,2*np.pi,20,endpoint=False)
def cyl(p0,p1,r,r1=None):
    p0=np.array(p0,float); p1=np.array(p1,float); r1=r if r1 is None else r1
    a=p1-p0; a/=np.linalg.norm(a)
    u=np.cross(a,[1,0,0] if abs(a[0])<0.9 else [0,1,0]); u/=np.linalg.norm(u); v=np.cross(a,u)
    c=np.cos(ang)[:,None]*u+np.sin(ang)[:,None]*v
    return np.concatenate([p0+r*c,p1+r1*c])
def box(x0,x1,y0,y1,z0,z1):
    return np.array([[x,y,z] for x in (x0,x1) for y in (y0,y1) for z in (z0,z1)],float)
CAMY=-0.0378
CAMQ=[-0.36544, 0.00277, 0.02548, -0.00497, 0.02144, 0.04301, 0.00474, 0.01093, -0.00976, 0.01243, 0.03348, 0.01307, -0.00247, 0.03024]
def ring(x,y0,z0,z1,hy,rad):
    out=[]
    for cy,cz,a0 in ((hy-rad,z1-rad,0),(-hy+rad,z1-rad,90),(-hy+rad,z0+rad,180),(hy-rad,z0+rad,270)):
        for a in np.radians(np.linspace(a0,a0+90,4)): out.append([x,y0+cy+rad*np.cos(a),cz+rad*np.sin(a)])
    return np.array(out)
def camparts():
    th,xa,xb,za,zb,hy,yc,rad,pza,pzb,phy,prad,za2,zb2=CAMQ
    c,s=np.cos(th),np.sin(th); Rm=np.array([[c,0,s],[0,1,0],[-s,0,c]]); o=np.array([-0.080,-0.0378,0.0062])
    body=np.concatenate([ring(xa,yc,za,zb,hy,rad),ring(xb,yc,za2,zb2,hy-0.001,rad)])
    plate=np.concatenate([ring(-0.002,0,pza,pzb,phy,prad),ring(0.002,0,pza,pzb,phy,prad)])
    screws=[np.concatenate([cyl([x,sy*0.0222,0],[x+0.0015,sy*0.0222,0],0.0056) for x in (-0.0035,)]) for sy in (-1,1)]
    return body@Rm.T+o, plate@Rm.T+o, [v@Rm.T+o for v in screws]
# robot shape, fitted to the robot silhouettes in the dev videos (m, DH link frames)
PARAMS={'base': [0.045, 0.0, 0.095], 'sh': [0.045, -0.035, 0.045], 'j2': [0.042, -0.06, 0.06], 'ua': [0.0, 0.285, 0.0, 0.028, 0.0, 0.033], 'j3': [0.042, -0.05, 0.05], 'fa1': [0.036, -0.01, 0.0, 0.0, -0.022, -0.1, 0.0], 'fa2': [0.0268, -0.019, -0.08, -0.0024, -0.028, -0.2635, 0.0], 'j4': [0.0212, -0.16, -0.021, -0.0046, -0.012], 'j5': [0.0293, -0.035, 0.0117, 0.0045, 0.0045], 'w6': [0.0275, -0.0765, 0.0112, 0.0022, -0.006], 'lab': [-0.045, -0.025], 'gb': [-0.033, 0.003, -0.0375, 0.023, -0.0037, 0.0495], 'gb2': [0.010, 0.0245, -0.0533, 0.0365, 0.042, 0.0632], 'rail': [-0.0045, 0.0113, -0.085, 0.054, 0.0388, 0.058], 'wing': [-0.004, 0.009, 0.0812, 0.0205, 0.0412, 0.0585], 'brk': [-0.0779, -0.017, -0.0225, 0.0065, -0.0085, 0.0307], 'fing': [0.065, 0.0244, 0.0896, 0.015, 0.1102, 0.009, 0.133, 0.0025, 0.0122, 0.001], 'fcar': [0.0598, 0.069, 0.0196, 0.0119]}
FC=-0.008; FX=-0.0095
BLACK=(28,28,28); SILVER=(175,178,180); WHITE=(205,208,208); DARK=(36,36,36)
def parts(P,grip):
    """list of (frame, verts(N,3), rgb, name); grip=gripper opening. Each item is convex."""
    o=[]
    def add(n,f,v,c=BLACK): o.append((f,v,c,n))
    r,z0,z1=P['base']; add('base',0,cyl([0,0,z0],[0,0,z1],r))
    r,z0,z1=P['sh']; add('sh',1,cyl([0,0,z0],[0,0,z1],r))
    r,z0,z1=P['j2']; add('j2',2,cyl([0,0,z0],[0,0,z1],r))
    x0,x1,yc,wy,zc,wz=P['ua']; add('ua',2,box(x0,x1,yc-wy,yc+wy,zc-wz,zc+wz))
    r,z0,z1=P['j3']; add('j3',3,cyl([0,0,z0],[0,0,z1],r))
    r,*a=P['fa1']; add('fa1',3,cyl(a[:3],a[3:],r))
    r,*a=P['fa2']; add('fa2',3,cyl(a[:3],a[3:],r))
    r,z0,z1,cx,cy=P['j4']; add('j4',4,cyl([cx,cy,z0],[cx,cy,z1],r))
    r,z0,z1,cx,cy=P['j5']; add('j5',5,cyl([cx,cy,z0],[cx,cy,z1],r))
    r,z0,z1,cx,cy=P['w6']; add('w6',6,cyl([cx,cy,z0],[cx,cy,z1],r))
    z0,z1=P['lab']; add('lab',6,cyl([cx,cy,z0],[cx,cy,z1],r+0.0006),WHITE)
    add('gb',6,box(*P['gb'])); add('gb2',6,box(*P['gb2']))
    add('rail',6,box(*P['rail']))
    x0,x1,yw,dy,z0,z1=P['wing']
    for k,s in enumerate((-1,1)):
        yo=FC+s*yw; yi=FC+s*(yw-dy); add('wing%d'%k,6,box(x0,x1,min(yo,yi),max(yo,yi),z0,z1))
    body,plate,screws=camparts()
    add('camb',6,body,SILVER); add('plate',6,plate,DARK)
    for k,v in enumerate(screws): add('screw%d'%k,6,v,(160,162,165))
    add('brk',6,box(*P['brk']))
    z0,w0,z1,w1,z2,w2,z3,w3,hx0,hx1=P['fing']
    zc0,zc1,cw,cx=P['fcar']
    for k,s in enumerate((-1,1)):
        side='fingA' if s<0 else 'fingB'
        Y=lambda d: FC+s*(grip/2+d)
        prof=[(z0,w0,hx0),(z1,w1,(hx0+hx1)/2),(z2,w2,(hx0+2*hx1)/3),(z3,w3,hx1)]
        for j,((za,wa,ha),(zb,wb,hb)) in enumerate(zip(prof[:-1],prof[1:])):
            add(side+str(j),6,np.array([[FX+sx*ha,Y(d),za] for sx in (-1,1) for d in (0,wa)]+[[FX+sx*hb,Y(d),zb] for sx in (-1,1) for d in (0,wb)]))
        add(side+'c',6,box(FX-cx,FX+cx,min(Y(0.004),Y(0.004+cw)),max(Y(0.004),Y(0.004+cw)),zc0,zc1))
    return o


# ---- cables (drawn and occluding, not part of the collision model) ----
USB=[-0.07148, -0.09633, 0.01886, 0.08323, -0.09872, -0.05101, 0.07575, 0.02277, 0.20842, 0.17559, 0.03969, 0.07313, 0.05535, -0.04603, 0.08637]
RIBBON=np.array([[0.00614, -0.03863, -0.04268], [-0.01055, -0.05282, -0.0555], [0.01038, -0.06819, -0.04787], [0.02692, -0.08551, -0.0245], [0.02175, -0.07679, -0.00403], [0.0026, -0.05141, -0.01647], [-0.00088, -0.03788, -0.00166]])


def _spline(P, n=6):
    Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    s = np.linspace(0, 1, n, endpoint=False)[:, None]
    out = [0.5 * (2 * p1 + (p2 - p0) * s + (2 * p0 - 5 * p1 + 4 * p2 - p3) * s ** 2 + (3 * p1 - p0 - 3 * p2 + p3) * s ** 3)
           for p0, p1, p2, p3 in (Q[i:i + 4] for i in range(len(P) - 1))]
    return np.vstack(out + [P[-1:]])


def cables(F):
    """world polylines (points, radius) of the camera cable and the wrist ribbon for link poses F"""
    T = F[6]
    q = np.array(USB)
    p0 = T[:3, :3] @ q[:3] + T[:3, 3]
    p1 = p0 + T[:3, :3] @ q[3:6] + q[12:15]
    p3 = q[6:9]
    p2 = p3 + q[9:12]
    s = np.linspace(0, 1, 48)[:, None]
    usb = (1 - s) ** 3 * p0 + 3 * (1 - s) ** 2 * s * p1 + 3 * (1 - s) * s ** 2 * p2 + s ** 3 * p3
    plug_end = p0 + (usb[2] - p0) / np.linalg.norm(usb[2] - p0) * 0.028
    rib = _spline(RIBBON) @ T[:3, :3].T + T[:3, 3]
    socket = T[:3, :3] @ (q[:3] + [0, 0.017, 0]) + T[:3, 3]          # inside the camera's side face
    return [(usb, 0.0029), (np.array([socket, p0, plug_end]), 0.0052), (rib, 0.0028)]


def tube(pts, r, n=6):
    """convex segments of a polyline"""
    return [cyl_n(a, b, r, n) for a, b in zip(pts[:-1], pts[1:]) if np.linalg.norm(b - a) > 1e-5]


def cyl_n(p0, p1, r, n):
    a = p1 - p0
    d = a / np.linalg.norm(a)
    u = np.cross(d, [1, 0, 0] if abs(d[0]) < 0.9 else [0, 1, 0])
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c = r * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v)
    return np.concatenate([p0 - 0.3 * r * d + c, p1 + 0.3 * r * d + c])
