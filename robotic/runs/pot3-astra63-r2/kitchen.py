"""The fixed scenery, in kitchen coordinates with worktop height zero."""
import numpy as np
from shapes import Builder, Mesh, rounded_ring, pi
from scene import KITCHEN, STOVE, STOVE_SIZE, BURNER, SINK, SINK_SIZE, DEPTH


def faucet(b, origin):
    chrome=(128,137,146); dark=(84,94,107)
    b.lathe(origin,[(.217,0),(.226,.012),(.217,.031),(.156,.058),(.145,.164),(.131,.676),(.107,.723),(.073,.756)],chrome,.69)
    b.lathe(origin,[(.147,.109),(.15,.124)],(96,104,113),.64)
    b.rod(origin+[.075,0,.424],origin+[.388,0,.424],.105,chrome,.73,24,.025)
    b.rod(origin+[.313,0,.424],origin+[.392,0,.424],.121,dark,.64,24,.013)
    b.rod(origin+[.347,0,.108],origin+[.389,0,.756],.037,chrome,.72,14,.014)
    b.rod(origin+[.389,0,.745],origin+[.39,0,.77],.041,(154,158,160),.8)
    # Sweep the spout around its curved centreline.
    path=[]; ang=np.linspace(0,2*pi,20,endpoint=False)
    for a in np.r_[0,np.linspace(0,pi,25),pi]:
        y=.33*(np.cos(a)-1); z=1.22+.35*np.sin(a)
        if not path: z=.729
        if len(path)==26: z=1.066
        radial=np.array([0,np.cos(a),np.sin(a)])
        path.append(origin+[0,y,z]+.075*(np.outer(np.cos(ang),[1,0,0])+np.outer(np.sin(ang),radial)))
    for i,(a,c) in enumerate(zip(path,path[1:])): b.strip(a,c,chrome,.85)
    b.lathe(origin+[0,-.66,0],[(.078,.997),(.087,1.019),(.082,1.162)],(143,149,150),.55)
    b.lathe(origin+[0,-.66,0],[(.074,.992),(.074,1.008)],dark,.32)


def cabinet(b):
    ivory=(245,249,248); warm=(219,188,155); shadow=(99,90,86)
    # frame, toe kick and fascia
    for x in [.351,6.793]:
        b.box([x,2.95,-2.14],[.151,3.72,4.16],warm,.035)
    b.box([3.57,2.93,-3.454],[6.47,3.69,.139],warm,.032)
    b.box([3.57,4.70,-1.75],[6.45,.071,3.41],shadow)
    b.box([3.57,1.199,-.314],[6.263,.139,.369],ivory,.075)
    b.box([3.57,1.218,-.527],[6.27,.085,.046],shadow)
    b.box([3.60,1.242,-1.94],[.074,.083,2.874],shadow)
    b.box([5.175,1.172,-1.952],[3.104,.105,2.814],ivory,.064)
    b.box([2.007,1.172,-.765],[3.127,.105,.441],ivory,.064)
    b.box([2.007,1.172,-3.073],[3.127,.105,.554],ivory,.064)
    for x,w in [(.8,.714),(3.31,.52)]:
        b.box([x,1.173,-1.89],[w,.108,1.825],ivory,.068)
    b.box([2.0,2.935,-1.94],[3.13,3.33,.078],(225,217,208),.04)
    b.box([2.0,2.949,-2.93],[3.13,3.32,.084],(130,108,87),.025)
    b.box([3.55,2.96,-1.95],[.08,3.5,2.86],(156,128,107))
    for cx in [2.08,5.146]:
        for side in (-1,1):
            x=cx+side*.625
            b.rod([x,1.136,-.818],[x,1.065,-.818],.134,(103,111,121),.35,24,.02)
            b.rod([x,1.08,-.818],[x,.866,-.818],.074,(137,144,152),.42,18,.013)
        b.rounded([cx,.89,-.818],[1.375,.145,.158],.064,(126,138,150),.42,.024)
    b.box([.319,3.777,2.21],[.121,2.03,4.438],(165,148,131),.04)
    b.box([.32,2.768,2.21],[.124,.04,4.438],(228,205,173),.07)


def kitchen_mesh():
    b=Builder(0)
    cabinet(b)
    # Wood countertop around a rounded rectangular opening.
    b.id=3
    wood=(245,216,185); metal=(109,118,128);lip=(159,159,156)
    x,y,_=SINK@KITCHEN
    dx,dy=SINK_SIZE/2
    dx+=.012; dy+=.024
    x0,x1,y0,y1=.235,6.90,1.059,4.82
    for a,c,u,v in [(x0,x-dx,y0,y1),(x+dx,x1,y0,y1),(x-dx,x+dx,y0,y-dy),(x-dx,x+dx,y+dy,y1)]:
        b.box([(a+c)/2,(u+v)/2,-.064],[c-a,v-u,.128],wood,.10)
    b.box([(x0+x1)/2,y0-.012,-.067],[x1-x0,.028,.112],(245,220,192),.11)
    b.box([(x0+x1)/2,y0-.013,-.121],[x1-x0,.029,.021],(178,151,128),.04)
    def ring(w,h,r,z): return rounded_ring(w,h,r,z,10)+[x,y,0]
    v=ring(dx,dy,.0001,0)
    u=ring(dx,dy,.36,.001)
    b.strip(v,u,wood,.1,False)
    v=u;b.id=4
    for w,h,r,z,c,g in [(dx-.013,dy-.013,.35,.026,lip,.43),
                        (dx-.057,dy-.056,.331,.029,(153,160,165),.50),
                        (dx-.096,dy-.098,.318,.008,(124,132,137),.7),
                        (dx-.119,dy-.121,.304,-.054,(98,105,110),.56),
                        (dx-.197,dy-.201,.275,-DEPTH+.134,metal,.46),
                        (dx-.221,dy-.225,.268,-DEPTH+.071,(136,144,149),.62),
                        (dx-.26,dy-.26,.254,-DEPTH+.024,(164,171,175),.77),
                        (dx-.34,dy-.34,.23,-DEPTH,metal,.50)]:
        u=ring(w,h,r,z)
        b.strip(v,u,c,g,False); v=u
    b.cap(v,(131,138,142),.42)
    b.lathe([x,y,-DEPTH],[(.151,.002),(.145,.012)],(154,158,163),.45)
    b.lathe([x,y,-DEPTH],[(.112,.013),(.112,.016)],(70,75,79),.24)
    b.id=5
    # black glass hob with two printed burners and touch controls
    p=STOVE@KITCHEN
    b.rounded(p-[0,0,BURNER*.5],[*STOVE_SIZE,BURNER],.102,(51,59,64),.20,.016,steps=7)
    for yy,r in [(2.28,.507),(3.696,.498)]:
        center=np.array([1.787,yy,BURNER])
        b.lathe(center,[(r,.002),(r-.014,.002)],(146,146,138),.12,caps=False,steps=64)
        b.lathe(center,[(.270,.002),(.269,.004)],(69,39,41),.15,steps=48)
        b.lathe(center,[(.245,.006),(.187,.006)],(136,50,49),.13,caps=False,steps=48)
        b.lathe(center,[(.147,.006),(.108,.006)],(142,45,43),.18,caps=False,steps=40)
        b.lathe(center,[(.079,.006),(.078,.008)],(162,58,55),.17,steps=32)
    for yy in (2.79,3.21):
        b.lathe([2.492,yy,BURNER],[(.073,.002),(.072,.01)],(146,56,48),.21,steps=24)
        b.box([2.492,yy,BURNER+.012],[.076,.016,.005],(230,168,125))
        if yy<3:b.box([2.492,yy,BURNER+.013],[.015,.076,.005],(230,168,125))
    b.id=6
    faucet(b,np.array([5.336,4.253,0.]))
    return Mesh([b.done().at([0,0,0],KITCHEN)])
