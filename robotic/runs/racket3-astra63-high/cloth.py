import cv2
import numpy as np
import model as m

def pattern(x,y):
    # plaid in metric table coordinates
    u=x+330;v=900-y
    fx=u-348.4-.033*(v-264)-.65*np.sin(v*.024+1.4)-.009*(u-300)*np.sin(v*.014)
    fy=v-275+.045*(u-383)+1.1*np.sin(.03*u-.008*v)
    fx=(fx+25)%86.7-25;fy=(fy+56)%107.4-56
    def strip(t,p,c):return np.interp(t,p,c)
    def layer(x,y):
        a=strip(x,[-25,-18,-17,-8,-6,-5,-4,-2,2,4,5,7,8,11,12,13,30,31,50,61.7],
             [0,1,-14,-13,1,10,0,-5,-5,0,10,-8,-13,-12,4,40,38,4,4,0])
        b=strip(y,[-56,-44,-42,-30,-29,-23,-19,-18,-15,-11,-8,-5,-4,5,7,13,15,27,29,51.4],
             [0,2,26,30,15,24,26,5,0,-13,-10,-6,6,2,-12,-10,-2,-9,0,0])
        c=strip(x,[-25,-12,-4,-2,2,4,10,13,27,37,61.7],[0,0,5,34,34,2,0,15,15,0,0])
        d=strip(y,[-56,-41,-19,-12,-3,-2,1,3,51.4],[0,2,5,3,1,17,17,0,0])
        return np.stack([a+b-.88*(c+d),a+b,a+b+.58*(c+d)],-1)
    plaid=layer(fx,fy)
    value=164-35*((u-282)/255)**2-24*((v-224)/218)**2+4*np.sin(v*.046+u*.015)+3*np.cos(u*.048-v*.06)
    return np.clip(plaid+(value[...,None]+[8,0,-7]),0,255)

def plate(im,mask,init):
    y,x=np.indices((480,640),dtype=np.float32);grid=np.stack([x,y],-1);world=m.unproject(grid,0).reshape(480,640,3);X,Y=world[...,0],world[...,1]
    a=init[6:15].reshape(3,3);loc=(m.unproject(grid,10).reshape(480,640,3)-init[3:6])@a.T
    u,v=loc[...,0],loc[...,1]
    clean=(u*u+v*v<124**2)|((u< -80)&(abs(v)<49)&(u>-270))
    ball=(x-np.where(mask)[1].mean())**2+(y-np.where(mask)[0].mean()-19)**2<56**2
    clean|=ball|((x<102)&(y<338)&(y>54))|((x>565)&(y<309)&(y>8))
    # preserve props along the far and near edges
    clean&=~(((x<177)&(y<114)&(x>92))|((x>177)&(x<310)&(y<111))|((x>320)&(x<555)&(y<105)))
    col=pattern(X,Y)
    col=cv2.GaussianBlur(col.astype('f'),(9,9),1.38)
    sides=np.where(X<-258,np.clip((-258-X)/40,0,1),np.where(X>202,np.clip((X-202)/48,0,1),0))
    col=col*(1-.51*sides[...,None]);edge=np.minimum(X+265,207-X)
    dark=np.array([29.,27,32])+6*np.sin(x[...,None]*.04+y[...,None]*.05)
    a=np.clip((edge+5)*.12,0,1)[...,None];col=col*a+dark*(1-a)
    wt=cv2.GaussianBlur(cv2.dilate(clean.astype('f'),np.ones((9,9),np.uint8)),(31,31),5)[...,None]
    return np.clip(col*wt+(1-wt)*im,0,255).astype('uint8')
