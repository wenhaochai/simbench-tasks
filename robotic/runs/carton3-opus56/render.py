"""Pictures only: draws the already simulated states. The look of table, curtain and box comes from the given first frame."""
import os,cv2,numpy as np,mujoco,imageio.v2 as iio
from scipy.spatial.transform import Rotation as R
import scene
W,H=640,480
BLUE=(74,128,222)
def png(a): return cv2.imencode('.png',cv2.cvtColor(a,cv2.COLOR_RGB2BGR))[1].tobytes()
def clean_plate(img,mbox,mrob,cam,P):
    """first frame without robot and box"""
    p=img.copy(); a=cv2.dilate(mrob.astype('u1'),np.ones((21,21),'u1')); a[190:277,262:300]=1; a[215:277,280:415]=1; a[277:302,290:372]=1
    hv=cv2.cvtColor(img,cv2.COLOR_RGB2HSV); wh=((hv[...,2]>95)&(hv[...,1]<70)).astype('u1'); wh[:55]=0; wh[277:]=0; wh[:,:255]=0; wh[:,415:]=0; a|=cv2.dilate(wh,np.ones((11,11),'u1'))
    edge=277+(np.arange(W)-208)*(285-277)/252; above=np.arange(H)[:,None]<edge[None]
    # curtain: its folds hang straight down, so continue the row above the robot downwards with the fall-off seen beside it
    top=a.copy(); top[~above]=0; y0=max(8,int(np.argwhere(top.any(1))[0,0])-6); f=img.astype(np.float32)
    row=f[y0-6:y0+1].mean(0); side=np.r_[np.arange(150,250),np.arange(425,460)]; fall=(f[:,side].mean((1,2))+2)/(f[y0-6:y0+1][:,side].mean()+2); fall=cv2.GaussianBlur(fall[:,None],(1,0),0,sigmaY=6) if False else np.convolve(np.pad(fall,6,'edge'),np.ones(13)/13,'valid')
    fall[262:]=fall[255]; fill=row[None]*fall[:,None,None]; al=cv2.GaussianBlur(top.astype(np.float32),(0,0),5)[...,None]; al=np.maximum(al,top[...,None]); al[~above]=0
    p=(p*(1-al)+fill*al).clip(0,255).astype('u1')
    # back part of the table behind the foot of the robot: same rows further right
    low=a.copy(); low[above]=0; ys,xs=np.nonzero(low)
    if len(xs): 
        f=img.astype(np.float32); xl,xr=xs.min()-2,xs.max()+2; cl=f[:,xl-14:xl].mean(1); cr=f[:,xr:xr+14].mean(1); t=((np.arange(W)-xl)/(xr-xl)).clip(0,1)[None,:,None]
        off=np.round(edge[xr]-edge).astype(int); yy=np.arange(H)[:,None]; il=np.clip(yy-np.round(edge-edge[xl]).astype(int)[None],0,H-1); ir=np.clip(yy+off[None],0,H-1)
        fl=cl[il]*(1-t)+cr[ir]*t; q=low>0; p[q]=fl[q].clip(0,255).astype('u1')
    # box: smooth white table, then the hidden part of the tape
    m=cv2.dilate((mbox>127).astype('u1'),np.ones((9,9),'u1')); hsv=cv2.cvtColor(img,cv2.COLOR_RGB2HSV); blue=(hsv[...,0]>98)&(hsv[...,0]<125)&(hsv[...,1]>70)&(hsv[...,2]>120); blue[:300]=False
    white=(~blue)&(m==0)&(hsv[...,2]>150)&(hsv[...,1]<60); white[:290]=False; white=cv2.erode(white.astype('u1'),np.ones((5,5)))
    k=(0,0); wf=white.astype(np.float32); num=cv2.GaussianBlur(p.astype(np.float32)*wf[...,None],k,22); den=cv2.GaussianBlur(wf,k,22)[...,None]+1e-4
    fill=(num/den); m2=m>0; p[m2]=fill[m2].clip(0,255).astype('u1')
    mask=np.zeros((H,W),np.float32)
    for q in P['tape']: cv2.fillPoly(mask,[np.round(np.array(q)*16).astype(np.int32)],1.,lineType=cv2.LINE_AA,shift=4)
    al=(mask*cv2.GaussianBlur(m.astype(np.float32),(0,0),1))[...,None]; ref=np.array(BLUE); 
    if blue[m==0].sum()>300: ref=np.median(img[blue&(m==0)],0)
    return (p*(1-al)+ref*al).clip(0,255).astype('u1')
def box_asset(img,start_pts,cam,P,n=128):
    """box mesh with an atlas of its faces; faces seen in the first frame carry the photo"""
    c=scene.np.array([[a,b,d] for a in(-1,1) for b in(-1,1) for d in(-1,1)])*np.array(P['dims'])/2
    faces=[(4,6,7,5),(2,0,1,3),(6,2,3,7),(0,4,5,1),(1,5,7,3),(2,6,4,0)]  # +x -x +y -y top bottom : corner order bl br tr tl from outside
    base=np.array([164,132,104.]); at=np.zeros((2*n,3*n,3),np.float32); V=[];T=[];F=[]
    rng=np.random.default_rng(0); vis={}
    for i,f in enumerate(faces):
        w3=start_pts[list(f)]; nrm=np.cross(w3[1]-w3[0],w3[3]-w3[0])
        if (cam.c-w3.mean(0))@nrm>0.15*np.linalg.norm(nrm)*np.linalg.norm(cam.c-w3.mean(0)):
            uv=cam.proj(w3); ce=uv.mean(0); uv=ce+(uv-ce)*.965
            M=cv2.getPerspectiveTransform(np.float32([[0,n],[n,n],[n,0],[0,0]]),np.float32(uv)); vis[i]=cv2.warpPerspective(img,M,(n,n),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    if vis: base=np.median(np.concatenate([a.reshape(-1,3) for a in vis.values()]),0)*1.05
    for i,f in enumerate(faces):
        t=vis.get(i)
        if t is None:
            t=np.ones((n,n,3),np.float32)*base+cv2.GaussianBlur(rng.normal(0,14,(n,n,1)).astype(np.float32),(0,0),2)[...,None]
            if i==5: cv2.line(t,(0,n//2),(n,n//2),(base*.6).tolist(),1)
            if i in(0,1): cv2.polylines(t,[np.array([[n//4,n],[n//4+8,n-34],[3*n//4-8,n-34],[3*n//4,n]])],False,(base*.45).tolist(),2)
        else: t=t*(np.array(base)/np.median(t.reshape(-1,3),0)).mean()
        r,cc=divmod(i,3); at[r*n:(r+1)*n,cc*n:(cc+1)*n]=t; e=1.5
        for j,(u,v) in enumerate([(e,n-e),(n-e,n-e),(n-e,e),(e,e)]): V.append(c[f[j]]);T.append(((cc*n+u)/(3*n),(r*n+v)/(2*n)))
        F+=[(4*i,4*i+1,4*i+2),(4*i,4*i+2,4*i+3)]
    s=lambda a:' '.join('%.6f'%x for x in np.ravel(a))
    a=f'<texture name="tbox" type="2d" file="box.png"/><material name="mbox" texture="tbox" specular=".05"/><mesh name="box" vertex="{s(V)}" texcoord="{s(T)}" face="{" ".join(str(x) for x in np.ravel(F))}"/>'
    return a,'<geom name="box" type="mesh" mesh="box" material="mbox" contype="0" conaffinity="0"/>',png(at.clip(0,255).astype('u1'))
def quad(name,pts,file,rep='',extra=''):
    s=lambda a:' '.join('%.6f'%x for x in np.ravel(a)); n=np.cross(np.subtract(pts[1],pts[0]),np.subtract(pts[3],pts[0])); n=n/np.linalg.norm(n)*.002
    V=np.r_[pts,np.array(pts)-n]
    return f'<texture name="t{name}" type="2d" file="{file}"/><material name="m{name}" texture="t{name}" specular="0" {extra}/><mesh name="{name}" vertex="{s(V)}" texcoord="0 0 1 0 1 1 0 1 0 0 1 0 1 1 0 1" face="0 1 2 0 2 3 4 6 5 4 7 6 0 5 1 0 4 5 1 6 2 1 5 6 2 7 3 2 6 7 3 4 0 3 7 4"/>'
def model(P,assets,world,boxgeom,files,look):
    x=scene.build(P,visual=True,assets=assets,world=world,boxgeom=boxgeom)
    m=mujoco.MjModel.from_xml_string(x,files); return m,mujoco.MjData(m)
class Draw:
    def __init__(s,m,d): 
        s.m,s.d=m,d; g=lambda p,n:np.array([m.joint(f'{p}{i}').qposadr[0] for i in n]); s.a=g('q',range(7)); s.j=g('j',[f'{f}{j}' for f in range(4) for j in range(4)]); s.b=m.jnt_qposadr[m.body('box').jntadr[0]]; s.r=mujoco.Renderer(m,H,W)
    def set(s,arm,f,box): s.d.qpos[s.a]=arm; s.d.qpos[s.j]=f; s.d.qpos[s.b:s.b+7]=box; mujoco.mj_forward(s.m,s.d)
    def seg(s): 
        s.r.enable_segmentation_rendering(); g=s.r.render()[:,:,0].copy(); s.r.disable_segmentation_rendering(); return g
LIGHT='<light directional="true" pos=".5 -.3 2.5" dir="-.12 .10 -1" diffuse=".42 .42 .42" specular=".25 .25 .25" castshadow="true"/><light directional="true" pos="1.5 0 1.5" dir="-1 .15 -.5" diffuse=".25 .25 .25" specular="0 0 0" castshadow="false"/>'
def main(I,O,P,cam,A,Q,B):
    img=cv2.cvtColor(cv2.imread(os.path.join(I,'first.png')),cv2.COLOR_BGR2RGB); mbox=cv2.imread(os.path.join(I,'mask_box.png'),0)
    c=np.array([[a,b,d] for a in(-1,1) for b in(-1,1) for d in(-1,1)])*np.array(P['dims'])/2
    sp=R.from_quat(B[0][[4,5,6,3]]).apply(c)+B[0][:3]; ba,bg,bp=box_asset(img,sp,cam,P); files={'box.png':bp}; zt=P['table_z']
    # ---- recorded camera: robot and box drawn over the clean plate, with their shadow on the table
    tw=cam.xml()+LIGHT+f'<geom name="tab" type="box" size="1.5 1.5 .01" pos=".3 0 {zt-.0101}" rgba=".8 .8 .8 1" contype="0" conaffinity="0"/>'
    m,d=model(P,ba,tw,bg,files,None); D=Draw(m,d); box=m.body('box').id; tab=m.geom('tab').id
    D.set(A[0],Q[0],B[0]); D.r.update_scene(d,camera='cam'); g=D.seg(); mrob=(g>=0)&(g!=tab)&(np.r_[m.geom_bodyid,0][g]!=box); plate=clean_plate(img,mbox,mrob,cam,P)
    D.set(A[0],Q[0],np.r_[50,0,0,1,0,0,0]); hid=m.mat_rgba[:,3].copy(); m.mat_rgba[:,3]=0; D.r.update_scene(d,camera='cam'); empty=D.r.render().astype(np.float32); m.mat_rgba[:,3]=hid
    wr=lambda n:iio.get_writer(os.path.join(O,n),fps=10,codec='libx264',quality=8,macro_block_size=1,pixelformat='yuv420p')
    w=wr('camera.mp4')
    for i in range(len(B)):
        D.set(A[i],Q[i],B[i]); D.r.update_scene(d,camera='cam'); f=D.r.render().astype(np.float32); g=D.seg()
        fg=((g>=0)&(g!=tab)).astype(np.float32); sh=np.where(fg>0,np.nan,(f.mean(2)+1)/(empty.mean(2)+1)); ok=~np.isnan(sh); s0=np.where(ok,sh,1); k=6
        num=cv2.GaussianBlur(np.where(ok,s0,0).astype(np.float32),(0,0),k); den=cv2.GaussianBlur(ok.astype(np.float32),(0,0),k); s1=np.clip(num/np.maximum(den,.02),.3,1)
        s1[den<.02]=1; s1=1-(1-s1)*.55; bgp=plate*np.where(g==tab,s1,1)[...,None]; al=cv2.GaussianBlur(fg,(3,3),.6)[...,None]
        w.append_data((bgp*(1-al)+f*al).clip(0,255).astype('u1'))
    w.close(); D.r.close()
    # ---- new viewpoint: photo projected on table and curtain
    n=1024; x0,x1,y0,y1=-.05,1.05,-1.0,.62
    gx,gy=np.meshgrid(np.linspace(x0,x1,n),np.linspace(y0,y1,n),indexing='ij'); uv=cam.proj(np.c_[gx.ravel(),gy.ravel(),np.full(n*n,zt)]).astype(np.float32).reshape(n,n,2)
    tex=cv2.remap(plate,uv[...,0],uv[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT); 
    e=lambda a,b,q:(q-a[1])*(b[0]-a[0])/(b[1]-a[1])+a[0]
    inside=(uv[...,1]<476)&(uv[...,0]>3); L=e((208,277),(98,480),uv[...,1]); Rr=e((461,285),(558,480),uv[...,1]); white=(uv[...,0]>L)&(uv[...,0]<Rr)&(uv[...,1]>276); wood=(uv[...,0]<=L-8)&(uv[...,1]>270)
    wc=np.median(tex[white&inside],0); oc=np.median(plate[285:340,20:120].reshape(-1,3),0); junk=wood&((uv[...,1]>285+0*uv[...,0])&(uv[...,0]<95))
    tex[white&~inside]=wc; tex[junk|(wood&~inside)]=oc; fe=(uv[...,1]>455)&white; 
    tex[~white&~wood]=(14,14,16); tb=cv2.GaussianBlur(tex,(0,0),5); q=(cv2.dilate((~inside).astype('u1'),np.ones((15,15)))>0)&(white|wood); q&=cv2.erode((white|wood).astype('u1'),np.ones((9,9)))>0; tex[q]=tb[q]
    pts=[(x0,y0,zt),(x0,y1,zt),(x1,y1,zt),(x1,y0,zt)]
    cur=plate[0:262,40:462]; cur=np.hstack([cur[:,::-1],cur,cur[:,::-1],cur]); files['cur.png']=png(cv2.resize(cur,(2048,512))[::-1].copy())
    pc=[(-.75,-3.2,-.1),(-.75,3.2,-.1),(-.75,3.2,1.9),(-.75,-3.2,1.9)]
    as2=ba+quad('ground',[pts[0],pts[3],pts[2],pts[1]],'ground.png')+quad('cur',pc,'cur.png')
    # uv of the ground quad: u along x, v along y
    files['ground.png']=png(np.transpose(tex,(1,0,2)).copy())
    g='contype="0" conaffinity="0"'
    v2=np.array(P['novel_pos']); tg=np.array(P['novel_at']); z=v2-tg; z/=np.linalg.norm(z); xa=np.cross([0,0,1],z); xa/=np.linalg.norm(xa); ya=np.cross(z,xa)
    # gantry rail, controller box
    w2=LIGHT+f'<camera name="nov" pos="{scene.v(v2)}" xyaxes="{scene.v(np.r_[xa,ya])}" fovy="46"/><geom type="mesh" mesh="ground" material="mground" {g}/><geom type="mesh" mesh="cur" material="mcur" {g}/><geom type="plane" size="6 6 .1" pos="0 0 -.75" rgba=".10 .10 .11 1" {g}/><geom type="box" size=".72 .03 .03" pos=".35 .72 {zt-.02}" material="msilver" {g}/><geom type="box" size=".02 .02 .55" pos="-.28 .68 .6" material="msilver" {g}/><geom type="box" size=".12 .10 .06" pos=".05 .92 {zt+.05}" rgba=".5 .5 .52 1" {g}/><geom type="cylinder" size=".02 .012" pos=".12 .92 {zt+.12}" rgba=".8 .1 .08 1" {g}/><geom type="box" size=".5 .36 .012" pos=".45 -.03 {zt-.03}" rgba=".8 .8 .8 1" {g}/>'
    m,d=model(P,as2,w2,bg,files,None); D=Draw(m,d); w=wr('novel.mp4')
    for i in range(len(B)): D.set(A[i],Q[i],B[i]); D.r.update_scene(d,camera='nov'); w.append_data(D.r.render())
    w.close(); D.r.close()
