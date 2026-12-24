"""Background and compositing. No video data: the uncluttered table regions
in the input still are retained. Procedural plaid fills disocclusions."""
import numpy as np
import cv2
from model import CAM,rot,unit
from geometry import Mesh,frame,WHITE,DARK,PEARL,GREY,STEEL
from view import raster


def table_color(x,y):
    # Distances in mm. A slightly wavy plaid with alternating broad bands,
    # fine lines and ochre thread near the crossings.
    x=x.astype('f');y=y.astype('f')
    u=335-y+(.035*(x-710))+1.7*np.sin((x-580)/46)
    v=950-x+.019*(335-y-230)+1.8*np.sin((y-80)/43)
    def band(z,w):return np.clip(.5+.35*(w-np.abs(z)),0,1)
    def repeat(z,w):return (z+w*.5)%w-w*.5
    base=np.array([157,149,141],np.float32)
    pla=np.empty(x.shape+(3,),np.float32);pla[:]=base
    def color(w,delta):pla[:]+=w[...,None]*np.array(delta,np.float32)
    cx=repeat(u-356,94.5);cy=repeat(v-296,116)
    color(band(cx-21,10),[22,33,46]);color(band(cy+26,14),[20,26,33])
    color(band(cx,19),[-7,-7,-7]);color(band(cy,23),[-6,-7,-7])
    for z in [cx,cy]:
        color(band(z,6),[-13,-2,7]);color(band(z,2.9),[-13,1,13]);color(band(np.abs(z)-4.2,.6),[9,8,7])
        color(band(z+9,1.9),[-12,-15,-12]);color(band(z-9,1.7),[-16,-18,-17]);color(band(z-6.5,.8),[17,20,21])
        color(band(z+18,1.2),[7,8,7]);color(band(z+30,3),[-3,-4,-5])
    occ=.99-.17*((x-658)/296)**2-.10*((y-38)/272)**2
    occ=occ-.025*np.sin((x+y)/39)+.022*np.sin(.061*y-.03*x)
    occ*=1-.10*band(y-288,13)-.08*band(y+239,12)
    return pla*np.maximum(.3,occ)[...,None]


def pixels(camera,scale=1):
    y,x=np.indices((camera.height*scale,camera.width*scale),np.float32)
    return (np.stack([x,y],-1)+.5)/scale-.5


def heal(image,mask,s):
    uv=pixels(CAM)
    ground=CAM.at(uv,0).astype('f');x,y=(ground[:,:,:2]*1000).transpose(2,0,1)
    # Project the removed geometry just below and above its surfaces to
    # remove photographic silhouettes and baked shadows as well.
    xy=CAM.at(uv,.016).astype('f');d=(xy-s[3:6])@s[6:15].reshape(3,3).T
    dx,dy=d[:,:,0],d[:,:,1];dist=np.hypot(dx,dy)
    cover=(dist<.132)|((dy>.082)&(dy<.302)&(abs(dx)<.048+.045*np.clip((.168-dy)/.062,0,1)))
    # The fine shadow under the original ring, and any fingertips near the borders
    a,b=uv[:,:,0],uv[:,:,1]
    cover|=(a<98)&(b<339)
    cover|=(a>565)&(b<269)
    q=np.argwhere(mask).mean(0)[::-1]
    cover|=(((a-q[0]-6)/49)**2+((b-q[1]-16)/61)**2)<1
    # Keep the corner props occluding the tabletop.
    cover&=~(((a-145)/41)**2+((b-63)/58)**2<1)
    cover&=~(((a-295)/26)**2+((b-90)/21)**2<1)
    cover&=~(((a-213)/39)**2+((b-68)/36)**2<1)
    cover&=~(((a-355)/28)**2+((b-61)/41)**2<1)
    cover&=~(((a-414)/32)**2+((b-74)/31)**2<1)
    # The slight perspective skew and exposure vary across the field.
    pla=table_color(x,y)
    edge=287+.015*(x-670)
    table=np.minimum(np.clip((edge-y)*.12+.42,0,1),np.clip((y+247+.022*(x-670))*.14+.5,0,1))
    table*=np.clip((936-x)*.2,0,1)
    dark=np.array([37,33,35])+6*np.sin(.019*x)[...,None]
    back=table[...,None]*pla+(1-table[...,None])*dark
    back=cv2.GaussianBlur(back.astype('f'),(7,7),1.16)
    # A smooth seam around the missing region, biased outwards so it
    # doesn't leave the old rim, specular highlights or ball in the cloth.
    spread=cv2.dilate(cover.astype('uint8'),np.ones((10,10),'uint8'))
    blend=cv2.GaussianBlur(spread.astype('f'),(37,37),7)[...,None]
    return image*(1-blend)+back*blend,ground


def Qpos(image):
    y,x=np.indices((480,640));h,s,v=cv2.split(cv2.cvtColor(image,cv2.COLOR_BGR2HSV))
    q=(x>457)&(y>300)&((h<11)|(h>168))&(s>110)&(v>82)
    return (np.argwhere(q).mean(0)[::-1] if q.sum()>90 else np.array([540,394]))


def props(image):
    # The little sorting toys, pretend food and cookies are fixed decor.
    m=Mesh(7);red=[52,48,178];yellow=[33,177,235];green=[64,128,71];blue=[158,112,42]
    lst=[]
    def center(x,y,z,r,shadow=True):
        p=CAM.at(np.array([x,y]),z*.001)*1e3;p[2]=0
        if shadow:lst.append((p[:2],r,z))
        return p
    def triangle(x,y,angle,color):
        p=center(x,y,11,26)
        # rounded top and bevels, with deep socket wells
        A=rot([0,0,angle]);v=np.arange(3)*2*np.pi/3;t=np.c_[np.cos(v),np.sin(v),np.zeros(3)]@A.T
        tv=np.concatenate([t,t[:1]])
        xy=np.vstack([np.linspace(a*.92+b*.08,a*.08+b*.92,9,endpoint=True) for a,b in zip(tv,tv[1:])])
        P=p[None,None,:]+np.array([0,26,30,31,31,30,0])[:,None,None]*xy[None]+np.array([0,0,1,3,9,11,11])[:,None,None]*[0,0,1]
        norm=unit(np.cross(np.roll(P,-1,1)-np.roll(P,1,1),np.gradient(P,axis=0)))
        m.surf(P,norm,color,12)
        for h in p+t*12.5:
            m.tube(h+[0,0,10.6],h+[0,0,11.3],6.4,(np.array(color)*.56).tolist(),8,cap=.06)
            m.tube(h+[0,0,11],h+[0,0,11.5],5.65,(np.array(color)*.17).tolist(),2,cap=.04)
    triangle(74,418,-.18,yellow);triangle(138,470,np.pi,red);triangle(474,448,-1.58,green);triangle(411,77,.18,blue)
    p=center(215,64,28,32);m.orb(p+[0,0,16],(33,16,16),red,10,.15,rot([0,0,.73]),n=16,m=24)
    for x,y,col,r in [(239,470,[69,168,169],23),(194,472,[48,51,73],24),(294,91,[91,162,208],21)]:
        p=center(x,y,8,r)
        m.tube(p+[0,0,1],p+[0,0,7],r,col,8,div=34,cap=.06)
        for j in range(24):
            t=j*np.pi/12;m.orb(p+[(r-1)*np.cos(t),(r-1)*np.sin(t),4],(2.3,2.3,4.1),col,7,n=5,m=8)
        for a in [6,11,r-5]:
            t=np.linspace(0,np.pi*2,33);m.curved(p+np.c_[a*np.cos(t),a*np.sin(t),t*0+8],1.3,col,6)
        m.orb(p+[0,0,8],(4,4,2),np.array(col)*.69,6)
    p=center(354,54,46,24)
    for j,col in enumerate([red,blue,yellow,green]):m.tube(p+[0,0,1+11*j],p+[0,0,10+11*j],23,col,15,div=28,cap=.065)
    m.tube(p+[0,0,44],p+[0,0,45],6,[34,61,39],2,cap=.1)
    p=center(*Qpos(image),29,20);m.tube(p+[0,0,2],p+[0,0,27],19,red,15,div=32,cap=.14)
    t=np.linspace(0,2*np.pi,37);m.curved(p+np.c_[9*np.cos(t),9*np.sin(t),.0*t+30],2.3,WHITE,14)
    m.tube(p+[-5,5,30],p+[-11,11,30],2.2,WHITE,9)
    for j,(x,y) in enumerate([(145,77),(494,66)]):
        p=center(x,y,35,39);col=[[81,125,163],[34,109,189]][j]
        m.tube(p+[0,0,4],p+[0,0,34],27,col,11,div=30,cap=.1,r1=35)
        for t in np.arange(25)*2*np.pi/25:
            k=np.array([np.cos(t),np.sin(t),0]);m.tube(p+k*26+[0,0,5],p+k*34+[0,0,33],2.7,col,11,div=6)
        m.orb(p+[0,0,40],(35,35,17),[45,156,219],14)
        m.orb(p+[0,0,55],(26,26,13),[136,199,237],20)
        m.orb(p+[-4,-11,67],(12,11,11),red,24)
        if not j:
            for k in [0,1]:m.orb(p+[-13+13*k,6,62],(6,29,6),yellow,11,.41,rot([0,0,.34]))
            m.orb(p+[8,3,73],(10,4,9),[39,137,169],18,.55)
        else:
            m.orb(p+[2,-5,67],(24,25,5),[209,194,172],13)
            m.orb(p+[4,-3,81],(18,16,18),red,18);m.orb(p+[9,8,87],(6,12,7),[64,139,128],11)
    return (m.done(),lst)


def robot_base():
    m=Mesh(7)
    m.orb([105,0,86],(93,121,218),PEARL,40,.34,n=26,m=48)
    m.orb([110,0,282],(89,215,80),DARK,21,.46,n=24,m=40)
    m.orb([162,0,264],(50,164,95),WHITE,49,.50,n=22,m=36)
    for sign in [-1,1]:
        m.orb([115,215*sign,325],(58,57,58),GREY,24)
        m.orb([165,140*sign,272],(38,41,87),WHITE,28,.54)
        m.tube([116,212*sign,307],[106,225*sign,319],46,PEARL,28)
        for j in range(3):m.tube([202,sign*61,245-12*j],[202,sign*118,245-12*j],4,GREY,12)
    m.orb([201,0,282],(17,56,24),DARK,22,.45)
    m.orb([215,0,281],(4,30,4),[230,174,69],21,.49)
    m.tube([115,0,330],[138,0,411],48,PEARL,22)
    m.orb([200,0,425],(80,107,43),WHITE,35,.56)
    m.orb([266,0,426],(23,102,36),DARK,36,.49)
    m.tube([150,0,414],[333,0,434],22,GREY,18)
    m.orb([322,22,439],(31,56,24),DARK,35,.37)
    m.orb([325,22,416],(16,17,9),[23,18,14],48)
    return m.done()


def novel_table(camera,image):
    uv=pixels(camera);r=camera.ray(uv).astype('f');d=-camera.eye[2]/np.minimum(-.0001,r[:,:,2]);pt=camera.eye+r*d[:,:,None];x,y=(pt[:,:,:2].astype('f')*1000).transpose(2,0,1)
    tex=table_color(x,y)
    mask=(x>380)&(x<934)&(y<296)&(y>-243)
    # muted studio wall and floor outside the table
    u,v=uv.transpose(2,0,1);b=.36+.50*(u/640)+.28*np.exp(-(v-50)**2/9700)
    wall=np.array([70,62,58],np.float32)*b[...,None]
    wall+=np.clip((v-104)/156,0,1)[...,None]*[12,14,18]
    wall*=(1-.13*np.exp(-((u-110)/16)**2))[...,None]
    z=np.where(mask,(1/d),0).astype('f')
    bg=np.where(mask[...,None],tex,wall).astype('f');fixed=Mesh(7)
    a,items=props(image);fixed.add(a,scale=.001);fixed.add(robot_base(),scale=.001)
    fixed.orb([.654,.026,-.025],[.278,.268,.024],[62,67,75],12,.08,n=20,m=44)
    for cx,rad,height in items:
        dr=((x-(cx[0]-.21*height))**2+(y-(cx[1]-.1*height))**2)/rad**2
        bg*=(1-.46*np.exp(-.59*dr))[...,None]
    # fixed geometry, cached in this view
    o,z,col=raster(fixed.done(),camera,np.zeros(32)+100,True,1,z)
    bg[o!=0]=col[o!=0]
    return bg,z,mask,pt


def shadow(cam,mesh,shape,s,novel):
    # Render the dynamic meshes once from an oblique lighting direction
    # onto the table. Opacity and penumbra depend on object and height.
    w,h=cam.width,cam.height
    v,idx=mesh;v=v.copy();pts=v[:,:3]
    pts[:,:2]-=pts[:,2:]*[.33,.12];pts[:,2]=.0003+(pts[:,2]*.003)
    labels,_,_=raster((v,idx),cam,s,False)
    def blur(img,std):
        if std>6:
            out=cv2.resize(img,(w//3,h//3),interpolation=cv2.INTER_AREA)
            return cv2.resize(cv2.GaussianBlur(out,(0,0),std/3),(w,h))
        return cv2.GaussianBlur(img,(0,0),std)
    ball=(labels==1).astype('f');rim=((labels==2)|(labels==3)).astype('f')
    net=(labels==4).astype('f');hands=((labels==5)|(labels==6)|(labels==8)).astype('f')
    shade=blur(hands,19)*.31+blur(hands,39)*.11
    ht=np.clip(s[5],.0,.2)
    penumbra=1.3+149*ht
    shade+=blur(rim,penumbra)*(.58-ht*.85)+.21*blur(net,3+ht*130)
    shade+=.67*blur(ball,3+96*np.clip(s[2],0,.2))
    # very short range contact occlusion, especially below the rim and grip
    shade+=.13*blur(rim,12+25*ht)
    return shade.clip(0,.73)


class Background:
    def __init__(self,cam,image,mask,state,novel=False):
        self.cam=cam;self.novel=novel;self.prev=None
        if novel:
            self.bg,self.z,self.table,self.ground=novel_table(cam,image)
        else:
            self.bg,self.ground=heal(image,mask,state)
            self.z=None; self.table=np.ones(self.bg.shape[:2],bool)
        self.uv=pixels(cam);x,y=self.uv.transpose(2,0,1)
        self.vig=(1-.045*((x-320)/323)**2-.045*((y-235)/233)**2)[...,None]
        self.novel=novel
        self.rng=np.random.default_rng(148)
        self.fog=np.exp(-((x-291)/224)**2-((y+12)/68)**2)[...,None]*np.array([38,41,45],np.float32)
        if self.z is not None:self.z=cv2.resize(self.z,(1280,960),interpolation=cv2.INTER_NEAREST)

    def render(self,state,mesh):
        cam=self.cam
        sh=shadow(cam,mesh,self.bg.shape,state,self.novel)
        bg=self.bg*(1-sh[...,None]*self.table[...,None])
        labels,z,img=raster(mesh,cam,state,True,2,self.z)
        occ=labels>0
        img[~occ]=0
        surface=cv2.resize(img,(640,480),interpolation=cv2.INTER_AREA)
        alpha=cv2.resize(occ.astype('f'),(640,480),interpolation=cv2.INTER_AREA)
        scale=.64 if self.novel else .84
        col=surface*self.vig+bg*(1-alpha[...,None])
        if not self.novel:
            col+=self.fog*alpha[...,None]
            # a little warm spill from the bright back wall
            col+=np.float32([-2,1,4])*alpha[...,None]
        col+=cv2.GaussianBlur(np.maximum(0,col-202),(0,0),5.5)*.21
        lights=cv2.resize((labels==8).astype('f'),(640,480),interpolation=cv2.INTER_AREA)
        col+=cv2.GaussianBlur(lights,(0,0),5)[:,:,None]*np.float32([20,175,23])
        col=cv2.GaussianBlur(col,(7,7),scale*.97)
        col+=self.rng.normal(0,1.3,(480,640,1)).astype('f')
        return col.clip(0,255).astype(np.uint8)
