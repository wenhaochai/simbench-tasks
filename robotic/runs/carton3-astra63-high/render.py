from pathlib import Path
import ctypes
import numpy as np
import cv2
import geometry as g
from scene import CAM,look,HALF

LIB=ctypes.CDLL(str(Path(__file__).with_name('raster.so')))
Ptr=ctypes.c_void_p
LIB.render.argtypes=[ctypes.c_int,ctypes.c_int,Ptr,ctypes.c_int,Ptr,ctypes.c_int,Ptr,Ptr,Ptr,Ptr,ctypes.c_bool]
LIB.render.restype=None
NOVEL=look([1080.,1140.,985.],[350.,0.,242.],764.)

def base_image(first,mask):
    # Reconstruct the static background below the moving objects, using
    # curtain samples from the left and table samples on both sides.
    y,x=np.mgrid[:480,:640];edge=268.2+.032*x
    alpha=np.minimum(np.clip((x-213)/22,0.,1.),np.clip((441-x)/24,0.,1.))
    source=224-np.abs((x-225)%190-95)
    c=first[np.minimum(y,253),source]
    c=np.where((y>162)[...,None],np.minimum(c,[19,11,9]),c)
    table=np.clip(y-edge+.5,0.,1.)[...,None]
    l,r=first[:,212:241].mean(1),first[:,426:450].mean(1)
    ratio=np.clip((x-224)/217,0.,1.)[...,None]
    texture=l[:,None]*(1-ratio)+r[:,None]*ratio
    texture[:290]=texture[290:294].mean(0)
    texture=cv2.GaussianBlur(texture,(7,37),9.)
    fill=cv2.dilate(mask.astype(np.uint8),np.ones((41,65),np.uint8))>0
    alpha=np.maximum(alpha*np.minimum(1,np.maximum(0,(470-y)/32)),cv2.GaussianBlur(fill.astype('f'),(41,41),9.))
    img=first+alpha[...,None]*((1-table)*c+table*texture-first)
    img=img.clip(0,255).astype('uint8')
    tape(img,np.eye(3))
    return img

TAPE=[[[279,424],[289,373],[301,374],[291,426]],[[277,432],[284,426],[380,434],[377,443],[284,437]],[[365,369],[373,374],[378,437],[364,436]],[[293,368],[359,370],[358,377],[291,375]]]

def tape(im,H):
    for i,quad in enumerate(TAPE):
        p=cv2.perspectiveTransform(np.array([quad],np.float32),H)[0]
        u=np.rint(p).astype('i')
        cv2.fillConvexPoly(im,u,(222,140-4*i,99-3*i),cv2.LINE_AA)
        cv2.polylines(im,[u],True,(189,107,68),1,cv2.LINE_AA)

def novel_bg(table):
    y,x=np.mgrid[:480,:640]
    rng=np.random.default_rng(17)
    # pleated dark backdrop, folds at varying spacing
    wave=np.sin(.095*x+.00007*x*y+1.7*np.sin(.04*x))
    z=(.5+.5*wave)**3*(np.cos(x*.016)**2+.25)*np.exp(-y/143.)
    im=(np.array([11,6,5])+z[...,None]*[74,41,32]).astype('uint8')
    def worldxy(pts,h=table):return np.c_[pts,np.full(len(pts),h)]
    def poly(pts,col):
        uv=NOVEL.project(pts)
        cv2.fillConvexPoly(im,np.round(uv).astype('i'),col,cv2.LINE_AA)
    def rect(x,y,w,d,height,color):
        corners=[[x,y],[x+w,y],[x+w,y+d],[x,y+d]]
        P=worldxy(corners);Q=worldxy(corners,table-height)
        for a,b,t in [(1,2,.6),(2,3,.7)]:poly([P[a],P[b],Q[b],Q[a]],np.multiply(color,t).tolist())
        poly(P,color)
        return P
    for x0,y0 in [(-65,335),(1030,335),(967,-452),(-50,-1070)]:
        rect(x0,y0,43,43,790,(103,103,103))
    wood=rect(-95,-1155,1185,760,40,(127,156,190))
    grain=rng.standard_normal((520,800)).astype('f')
    grain=cv2.GaussianBlur(grain,(39,3),8,1)*25
    grain+=cv2.resize(rng.standard_normal((72,6)).astype('f'),(800,520),interpolation=cv2.INTER_CUBIC)*5
    H=cv2.getPerspectiveTransform(np.float32([[0,0],[800,0],[800,520],[0,520]]),NOVEL.project(wood).astype('f'))
    im=(im+cv2.warpPerspective(grain,H,(640,480))[...,None]).clip(0,255).astype('uint8')
    # Cables on the neighboring bench
    for dx in [-20,0]:
        cord=worldxy([[k+dx,-734+np.sin(k/104.+dx*.013)*76] for k in np.arange(-90,1080,15)])
        cv2.polylines(im,[np.round(NOVEL.project(cord)).astype('i')],False,(22,18,18),2,cv2.LINE_AA)
    P=rect(-92,-381,1190,762,32,(219,218,217))
    H=cv2.getPerspectiveTransform(CAM.project(P).astype('f'),NOVEL.project(P).astype('f'))
    m=np.zeros(im.shape[:2],np.uint8);cv2.fillConvexPoly(m,np.round(NOVEL.project(P)).astype('i'),255)
    gradient=np.stack([226-.015*y,222-.022*y,218-.019*y],-1)
    im[m>0]=gradient[m>0]
    tape(im,H)
    poly(worldxy([[236,-317],[592,-317],[592,-342],[236,-342]]),(222,136,90))
    return im


def table_shadow(mesh,cam,bg):
    # Approximate soft shadows from broad overhead luminaires. Blur by
    # distance above the receiving plane. The light directions differ.
    v,f=mesh
    z=v[-96:,2].max()  # top of the final bevelled tabletop mesh
    dynamic=v[:-96-len(g.workbench()[0])]
    shadow=np.zeros((240,320),np.float32)
    for k,(direct,alpha) in enumerate([((.21,.37),.185),((-.24,-.34),.12)]):
        for pts,sigma in [(dynamic[:,:3],18.),(v[f[f[:,6]==1,0],:3],8.)]:
            if len(pts)==0:continue
            h=pts[:,2]-z
            if sigma==18.:
                # hand, wrist and lower arm
                use=(h>20)&(h<340)&(pts[:,0]>150)
                pts=pts[use];h=h[use]
            if not len(h):continue
            if sigma==8.:
                sigma+=np.clip(h.min(),0,230)*.13
            a=pts.copy();a[:,:2]-=h[:,None]*direct;a[:,2]=z
            uv=cam.project(a)*.5
            layer=np.zeros_like(shadow)
            cv2.fillConvexPoly(layer,cv2.convexHull(uv.astype('f')).astype('i'),alpha,cv2.LINE_AA)
            layer=cv2.GaussianBlur(layer,(0,0),sigma*.52)
            shadow+=layer*(.55 if sigma==18. else .92)
    return (bg*(1-cv2.resize(shadow,(640,480)))[...,None]).clip(0,255).astype('uint8')

def camera_buffer(cam,scale):
    return np.r_[cam.p,cam.R.ravel(),cam.f*scale,(cam.c+.5)*scale-.5].astype('f')

noise=np.repeat(np.random.default_rng(54).normal(0,1.7,(480,640,1)),3,axis=2).astype('int16')

def raster(mesh,cam=CAM,bg=None,scale=1):
    v,f=mesh
    params=camera_buffer(cam,scale);w,h=640*scale,480*scale
    ids=np.zeros((h,w),'uint8');depth=np.empty((h,w),'f');im=None if bg is None else cv2.resize(table_shadow(mesh,cam,bg),(w,h))
    LIB.render(w,h,params.ctypes.data,len(v),v.ctypes.data,len(f),f.ctypes.data,depth.ctypes.data,ids.ctypes.data,None if im is None else im.ctypes.data,bg is None)
    if im is not None:
        im=cv2.resize(im,(640,480),interpolation=cv2.INTER_AREA)
        im=cv2.GaussianBlur(im,(5,5),.53)
        im=cv2.add(im,noise,dtype=cv2.CV_8U)
    return ids==1,im

def assemble(q,hand,parts,box,p,detail=True):
    m=g.Mesh()
    joints=g.arm(q)
    for link,(pos,R) in zip(g.arm_links(p['table']),[(np.zeros(3),g.I)]+joints[:-1]+[hand]):
        m.join(link,pos,R)
    m.join(g.hand_mesh(parts,p,detail),*hand)
    m.join(g.carton(detail),*box)
    if detail:m.join(g.workbench())
    if detail:m.join(g.table_mesh(p['table']))
    return m.done()
