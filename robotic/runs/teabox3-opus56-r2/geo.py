from kin import *
def clip(P,a,b,keep):
    # keep side of line a-b where point keep lies
    n=np.array([-(b-a)[1],(b-a)[0]]);n=n*np.sign(n@(keep-a));d=(P-a)@n;o=[]
    for i in range(len(P)):
        j=(i+1)%len(P)
        if d[i]>=0:o.append(P[i])
        if d[i]*d[j]<0:o.append(P[i]+(P[j]-P[i])*d[i]/(d[i]-d[j]))
    return np.array(o).reshape(-1,2)
def hull(P):
    import cv2
    return cv2.convexHull(P.astype(np.float32))[:,0].astype(float)
def world(s,p,v):
    # s: x,y,yaw,tilt,open
    return np.array([s[0],s[1],p['ztab']])+np.asarray(v)@(rz(s[2])@ry(s[3])).T
def doorpts(p,o):
    yn,yf=-p['W']/2+p['mN'],p['W']/2-p['mF']
    v=np.array([[x,y,z] for x in(-p['ins'],-p['ins']-p['th']) for y in(yn,yf) for z in (p['zDb'],p['zDt'])])
    h=np.array([-p['hx'],0,p['zDb']+p['hz']]);return h+(v-h)@ry(o).T
def polys(p,s):
    w=-p['W']/2
    X=np.vstack([doorpts(p,s[4]),[[0,w+p['mN'],0],[0,w+p['mN'],p['H']],[0,w+p['mN'],p['zS']],[0,-w,p['zS']],
      [-.002,w+p['mB'],p['zBt']],[-.002,-w-p['mB'],p['zBt']],[-.002,-w-p['mB'],p['zBb']],[-.002,w+p['mB'],p['zBb']]]])
    U=proj(p,world(s,p,X));D=hull(U[:8]);c=U[:8].mean(0)
    k=np.array([400.,100]);D=clip(D,U[8],U[9],k)
    if len(D)>2:D=clip(D,U[10],U[11],U[9])
    return D,U[12:]
def dist(P,C):
    # distance of points C to boundary of polygon P
    a=P;b=np.roll(P,-1,0);ab=b-a;t=np.clip(((C[:,None]-a)*ab).sum(2)/np.maximum((ab**2).sum(1),1e-9),0,1)
    q=a+t[...,None]*ab;return np.sqrt(((C[:,None]-q)**2).sum(2).min(1)+1e-12)
