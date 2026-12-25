#include "math3.h"
#include <vector>
#include <array>
using namespace std;
using Color=V;const V X{1,0,0},Y{0,1,0},Z{0,0,1};const R identity{X,Y,Z};
const Color silver{161,159,152},steel{109,109,105},cap{168,210,226},black{36,36,35},graphite{62,61,58},washer{25,24,24},white{251,249,239},orange{236,130,41},lime{157,210,85},maple{221,187,132};
struct Cam {V p; R r;double f,cx,cy,k;};
struct Vertex{V p;Color c;};
struct Shape{Pose p;V h;};
struct Branch{V a,b;};
struct Renderer {
    Cam cam;int W,H;unsigned char *image,*id;float *depth;bool mask;
    int group; Pose frame; V cup,hand;double gloss=0;
    V world(V p){return frame.p+frame.r*p;}
    Vertex vertex(V p,V n,Color c){
        V w=world(p); V d=w-cam.p;V a=cam.r.inv(d);
        double iz=1/a.z, u=a.x*iz,v=a.y*iz; double f=cam.f*(1+cam.k*(u*u+v*v));
        V pos={cam.cx+f*u,cam.cy+f*v,iz};
        if(mask)return {pos,{}};
        n=frame.r*n; V e=(-d).unit();
        V light=V{-.28,-.52,.81}.unit(), other=V{.71,.42,.56}.unit();
        double blend=.74+.14*n.z+.29*max(0.,light.dot(n))+.17*max(0.,other.dot(n));
        double glint=0.;
        if(gloss>0){
            double a=max(0.,n.dot((light+e).unit())),b=max(0.,n.dot((other+e).unit()));
            glint=gloss*(pow(a,32)+.65*pow(b,18)+.12*pow(1-abs(n.dot(e)),3));
        }
        if(group==1){
            double t=(w-hand).sq()/1800;
            blend=(.41+.64*blend)*(1-.22/(1+t*t));
            if(w.z<37)blend*=.85+.15*clip((w.z-8)/29,0,1);
        }
        if(group==4){
            double m=max(0.,n.dot(V{-.63,-.72,.29}));
            glint+=12*pow(m,9);
        }
        if(group==2||group==3){
            blend*=1.08;
            double t=(w-cup).sq()/2700;
            blend*=1-.29/(1+t*t);
        }
        return {pos,c*blend+V{1,1,1}*glint};
    }
    void tri(Vertex a,Vertex b,Vertex c){
        if(min({a.p.z,b.p.z,c.p.z})<=0)return;
        int x0=max(0,(int)ceil(min({a.p.x,b.p.x,c.p.x}))),y0=max(0,(int)ceil(min({a.p.y,b.p.y,c.p.y})));
        int x1=min(W-1,(int)floor(max({a.p.x,b.p.x,c.p.x}))),y1=min(H-1,(int)floor(max({a.p.y,b.p.y,c.p.y})));
        if(x0>x1||y0>y1)return;
        V ab=b.p-a.p,ac=c.p-a.p;
        double det=ab.x*ac.y-ab.y*ac.x;if(abs(det)<1e-10)return;
        double ux=ac.y/det,uy=-ac.x/det,vx=-ab.y/det,vy=ab.x/det;
        for(int y=y0;y<=y1;y++){
            int k=y*W+x0;
            double u=(x0-a.p.x)*ux+(y-a.p.y)*uy,v=(x0-a.p.x)*vx+(y-a.p.y)*vy;
            for(int x=x0;x<=x1;x++,k++,u+=ux,v+=vx){
                if(u< -1e-8||v< -1e-8||u+v>1.00000001)continue;
                float z=a.p.z+ab.z*u+ac.z*v;
                if(z<=depth[k])continue;
                depth[k]=z; id[k]=group;
                if(!mask){V col=a.c*(1-u-v)+b.c*u+c.c*v;
                    image[3*k]=clip(col.z,0,255);image[3*k+1]=clip(col.y,0,255);image[3*k+2]=clip(col.x,0,255);}
            }
        }
    }
    void quad(Vertex a,Vertex b,Vertex c,Vertex d){tri(a,b,c);tri(a,c,d);}
    void plane(V center,V u,V v,V n,Color color){
        quad(vertex(center-u-v,n,color),vertex(center+u-v,n,color),vertex(center+u+v,n,color),vertex(center-u+v,n,color));
    }
    void block(V p,V h,Color col,R r=identity){
        V a=r.x*h.x,b=r.y*h.y,c=r.z*h.z;
        for(double s:{-1.,1.}){
            plane(p+a*s,b,c,r.x*s,col);plane(p+b*s,a,c,r.y*s,col);plane(p+c*s,a,b,r.z*s,col);
        }
    }
    // Small chamfers along the edges of the plastic handle.
    void strap(const Shape& part){
        auto r=part.p.r;V pos=part.p.p;
        V h=part.h;double bevel=1.;
        V last={},first={};
        for(int k=0;k<=16;k++){
            double t=M_PI*k/8; double c=cos(t),s=sin(t);
            V n=r.y*c+r.z*s;
            V edge=pos+r.y*copysign(h.y-bevel,c)+r.z*copysign(h.z-bevel,s)+n*bevel;
            if(k==0)first=edge;
            if(k==16)edge=first;
            V dx=r.x*h.x;
            if(k){
                double a=t-M_PI/8;
                V v=r.y*cos(a)+r.z*sin(a);
                Color shade=lime*1.03;
                quad(vertex(last-dx,v,shade),vertex(last+dx,v,shade),vertex(edge+dx,n,shade),vertex(edge-dx,n,shade));
                for(double j:{-1.,1.}){
                    V cap=r.x*j;
                    tri(vertex(pos+dx*j,cap,shade),vertex(last+dx*j,cap,shade),vertex(edge+dx*j,cap,shade));
                }
            }
            last=edge;
        }
    }
    // Lathed surfaces, with independent end radii and normals.
    void band(V a,V b,double ra,double rb,V axis,Color col,int count=28,double slope=0,double flip=1){
        V u=axis.cross(abs(axis.z)<.91?Z:X).unit();
        Vertex A,B;
        double ang=2*M_PI/count,cs=cos(ang),sn=sin(ang);V t=u;
        for(int i=0;i<=count;i++){
            V n=(t+axis*slope).unit()*flip;
            Vertex C=vertex(a+t*ra,n,col),D=vertex(b+t*rb,n,col);
            if(i)quad(A,C,D,B);
            A=C;B=D;t=t*cs+axis.cross(t)*sn;
        }
    }
    void disc(V p,V n,double radius,Color c,int count=28){
        V u=n.cross(abs(n.z)<.91?Z:X).unit()*radius;
        Vertex a=vertex(p,n,c),b=vertex(p+u,n,c); double ang=2*M_PI/count,cs=cos(ang),sn=sin(ang);
        for(int i=0;i<count;i++){u=u*cs+n.cross(u)*sn;Vertex d=vertex(p+u,n,c);tri(a,b,d);b=d;}
    }
    void rod(V a,V b,double r,Color c,int n=24,double bevel=0){
        V t=(b-a).unit();if(!mask){bevel=min(bevel,(b-a).len()*.44);}
        else {n=min(n,12);bevel=0;}
        band(a+t*bevel,b-t*bevel,r,r,t,c,n);
        if(bevel){band(a,a+t*bevel,r-bevel,r,t,c,n,-1);band(b-t*bevel,b,r,r-bevel,t,c,n,1);}
        disc(a,-t,r-bevel,c,n);disc(b,t,r-bevel,c,n);
    }
    void cupMesh(Pose obj,double *m,Shape *bars,int nb){
        frame=obj;group=1;gloss=18;
        double h=m[0],rt=m[1],rb=m[2],w=m[3];V bottom=Z*(-h);
        band(bottom+Z*4,-Z*.8,rb,rt,Z,lime,64,-.03);
        band(bottom+Z*1,bottom+Z*4,rb-1,rb,Z,lime,64,-.33);
        band(bottom,bottom+Z,rb-4,rb-1,Z,lime*.89,64,-2);
        disc(bottom,-Z,rb-4,lime*.9,48);
        band(-Z*.8,{},rt,rt-.65,Z,{179,225,103},64,1);
        band({}, {},rt-.65,rt-w+.35,Z,{211,238,140},64,100);
        band({},-Z*.8,rt-w+.35,rt-w,Z,lime,64,-1,-1);
        band(bottom+Z*4,-Z*.8,rb-w,rt-w,Z,lime*1.02,64,-.03,-1);
        disc(bottom+Z*4,Z,rb-w,lime*.92,48);
        for(int j=0;j<nb;j++)strap(bars[j]);
    }
    void stand(Shape*b,Branch *pegs,double rad){
        frame={{},identity}; group=2;gloss=9;
        for(int i=0;i<2;i++)block(b[i].p.p,b[i].h,i?Color{226,193,136}:maple,b[i].p.r);
        for(int i=0;i<5;i++){
            auto p=pegs[i];V e=(p.b-p.a).unit();rod(p.a,p.b+e*(rad*.6),rad,{236,211,164},20,.9);
            if(!mask)disc(p.b+e*(rad*.61),e,rad*.78,{202,177,136},20);
        }
    }
    void linkage(double s,double gap,double side){
        double y=side*15.;auto point=[&](double x,double z){return V{.5+s*(gap*.5+x),y,z};};
        V path[]={point(.6,98),point(36,98),point(40,111),point(40,154),point(34,158),point(30,156),point(.6,121)};
        V off=Y*2.7;
        for(int i=0;i<7;i++){
            V a=path[i],b=path[(i+1)%7],n=(b-a).cross(Y).unit()*s;
            quad(vertex(a-off,n,white),vertex(a+off,n,white),vertex(b+off,n,white),vertex(b-off,n,white));
            for(double u:{1.,-1.})tri(vertex(path[1]+off*u,Y*u,white),vertex(a+off*u,Y*u,white),vertex(b+off*u,Y*u,white));
        }
        if(!mask)for(V a:{point(5,117.5),point(35,117.5),point(35,152.5)}){
            disc(a+off*side*1.03,Y*side,2.8,steel,10);disc(a+off*side*1.04,Y*side,1.6,graphite,8);
        }
    }
    void gripper(Pose flange,double g,double *m,V guide){
        frame=flange;group=3;gloss=8;
        block({0,0,9},{55,23,10},black);block({10,0,48},{73,25,32},graphite);
        block({10,0,76},{73,25.1,5},graphite*.91);
        block({0,-25,24},{26,1.2,9},black);
        if(!mask){
            block({-22,0,81},{40,24,1},graphite);
            for(int j=0;j<5;j++)disc({-62.4+20*j,-25.3,70.7},-Y,3.0,silver*1.55,12);
            disc({-12,-25.3,56},-Y,3.3,white,12);
            for(double s:{-1.,1.}){
                for(double t:{-1.,1.})disc({s*46,t*18,-1.2},-Z,2.7,silver,12);
                V last={74,s*9,6};rod(last,last+Z*21,6,{77,146,107},12);
                V end=flange.r.inv(guide-flange.p)+V{0,5*s,-10};
                V p1=last+V{18,0,-135},p2=end+V{112,-12,-88};
                for(int j=1;j<=22;j++){
                    double u=j/22.,v=1-u;
                    V next=V{74,s*9,6}*(v*v*v)+p1*(3*v*v*u)+p2*(3*v*u*u)+end*(u*u*u);
                    rod(last,next,1.65,graphite,8);last=next;
                }
            }
        }
        for(double s:{-1.,1.}){
            double gap=max(g,0.);double x=.5+s*(gap*.5+19);
            block({x,0,87},{17,16,8},black);block({x,0,100},{19,17,9},white);
            linkage(s,gap,1);linkage(s,gap,-1);
            double tip=m[8],width=m[7];
            auto side=[&](double z,bool out){
                double u=out?40-.34*(z-150):max(-gap*.5+.8,-m[9]+m[10]*(z-195));
                return V{m[11]+s*(gap*.5+u),m[12],z};
            };
            auto beam=[&](V a,V b,double thick,Color col){
                V t=(b-a).unit();block((a+b)*.5,{thick*.5,width*.5,(b-a).len()*.5+.15},col,{Y.cross(t),Y,t});
            };
            block({x,0,129},{19,width*.5,19},orange);
            beam(side(118,false)+X*(s*2),side(tip,false)+X*(s*2),4,orange);
            beam(side(145,true)-X*(s*2),side(tip,true)-X*(s*2),4,orange*.94);
            for(double z=148;z<tip-5;z+=8)beam(side(z,false)+X*s*2,side(z+4,true)-X*s*2,2.5,{225,112,29});
            beam(side(tip-3,false),side(tip-3,true),6,orange);
        }
    }
    void robot(Pose *j){
        frame={{},identity};group=4;gloss=72;
        V a=j[0].p,b=j[1].p,c=j[2].p,d=j[3].p,e=j[4].p,f=j[5].p;
        V s=j[0].r.z,u=j[3].r.z,v=j[4].r.z;
        auto cover=[&](V p,V axis,double size){
            gloss=24;rod(p,p+axis*20,size,cap,28,4);rod(p+axis*18,p+axis*23,size-5,cap,28,1.8);
            disc(p+axis*23.2,axis,3.8,silver,12);disc(p+axis*23.3,axis,2.2,steel,12);
            V norm=axis.cross(abs(axis.z)<.8?Z:X).unit();
            for(int k=0;k<4;k++){
                V h=p+axis*23.25+norm*(size*.64);
                disc(h,axis,1.6,cap*.76,10);
                norm=axis.cross(norm);
            }
            gloss=72;
        };
        auto link=[&](V p,V q,double r){
            V t=(q-p).unit();rod(p,q,r,silver,32,3);
            rod(p+t*54,q-t*54,r-1,{189,190,185},32);
            for(double h:{0.,1.}){
                V x=p*(1-h)+q*h,axis=t*(1-2*h);
                rod(x+axis*43,x+axis*55,r+3,steel);rod(x+axis*54,x+axis*60,r+2,washer);
                rod(x+axis*60,x+axis*68,r+2,steel);
            }
        };
        rod({},Z*17,74,{181,178,168},40,3);rod(Z*17,Z*20,60,washer);rod(Z*20,a,59,steel,32,4);
        for(int k=0;k<4;k++){double t=k*M_PI/2+.785;V p={65*cos(t),65*sin(t),17};rod(p,p+Z*4,5,washer,10);}
        rod(a-s*45,a+s*64,57,silver,32,4);cover(a-s*43,-s,56);
        rod(a+s*64,a+s*70,54,black);rod(a+s*70,a+s*155,57,silver,32,4);cover(a+s*152,s,56);
        link(a+s*117,b+s*117,41);
        rod(b+s*58,b+s*153,53,silver,32,5);cover(b+s*152,s,52);
        rod(b+s*52,b+s*59,49,washer);rod(b-s*29,b+s*52,52,silver,32,4);cover(b-s*28,-s,51);
        link(b+s*13,c+s*13,36);
        rod(c-s*24,c+s*53,43,silver,28,3);cover(c-s*22,-s,43);
        rod(c+s*53,c+s*58,40,washer);rod(c+s*58,d+s*18,42,silver,28,3);
        rod(d-u*21,d+u*45,41,silver,28,2);cover(d-u*20,-u,42);
        rod(d+u*45,d+u*49,39,washer);rod(d+u*49,e+u*26,41,silver,32,3);cover(e+u*24,u,42);
        rod(e,f-v*35,41,silver,32,2);
        rod(f-v*35,f-v*30,39,washer);rod(f-v*30,f,40,{189,188,181},32,1.5);
        rod(f-v*3,f,34,steel);
        rod(f-v*27,f-v*25,40.4,silver*1.35,32);
        V port=f-v*16+u*37;rod(port,port+u*5,8,silver,18);rod(port+u*5,port+u*6,5,steel,14);
    }
};
struct ArmView{Pose pose; double gap;};
extern "C" void render(Cam *cam,int w,int h,unsigned char *rgb,unsigned char *seg,float *z,int mode,double*m,Shape*bars,int nb,Branch*pegs,double radius,Pose *mug,ArmView *arm,Pose *joints){
    auto draw=[&](Renderer&a){
        a.cup=mug->p-mug->r.z*45;a.hand=arm->pose.p+arm->pose.r.z*192;
        a.stand(bars+nb,pegs,radius);a.cupMesh(*mug,m,bars,nb);
        a.gripper(arm->pose,arm->gap,m,joints[2].p);a.robot(joints);
    };
    Renderer a{*cam,w,h,rgb,seg,z,mode==0};draw(a);
    if(mode==0)return;
    // Integrate diffuse visibility over a broad ceiling light. Reconstruct world
    // coordinates from the depth buffer, then test depth from each light sample.
    struct Pixel{V pos;int idx;float occlusion;};
    vector<Pixel> pixels;
    for(int i=0;i<h;i++)for(int j=0;j<w;j++){
        int k=i*w+j;if(!seg[k])continue;
        double x=(j-cam->cx)/cam->f,y=(i-cam->cy)/cam->f;
        double f=1+cam->k*(x*x+y*y);
        V pos=cam->p+cam->r*V{x/f,y/f,1}/z[k];
        pixels.push_back({pos,k,0});
    }
    const int maps=18,res=720;
    vector<float> depth(res*res);vector<unsigned char> ids(res*res);
    for(int l=0;l<maps;l++){
        double phi=l*2.399963,rad=sqrt((l+.5)/maps)*1050;
        V light={-670+cos(phi)*rad,-430+sin(phi)*rad,1850};
        V f=(V{-440,-280,215}-light).unit(),x=f.cross(Y).unit(),y=f.cross(x);
        Cam lc={light,{x,y,f},1100,360,360,0};
        fill(depth.begin(),depth.end(),0);
        Renderer sh{lc,res,res,nullptr,ids.data(),depth.data(),true};draw(sh);
        for(auto &pt:pixels){
            V q=lc.r.inv(pt.pos-light);double F=lc.f/q.z;
            int u=int(360.5+q.x*F),v=int(360.5+q.y*F);
            if(u<0||v<0||u>=res||v>=res)continue;
            float iz=depth[v*res+u];
            if(iz*(q.z-4)>1)pt.occlusion+=.72+.28*clip((350.-q.z+1/iz)/320,0,1);
        }
    }
    for(auto pt:pixels){
        int i=pt.idx;double occ=pt.occlusion/maps;
        V p=pt.pos;
        double coef=1-(seg[i]==1?.21:.32)*occ;
        if(seg[i]==2){
            double u=p.x+1.8*p.y+sin(.04*p.z);
            coef*=.980+.020*sin(.7*u)+.021*cos(.3*u)+.015*sin(1.9*u);
        }
        if(seg[i]==4&&p.z<30)coef*=.94;
        if(seg[i]==1){
            // Approximate the warm bounce from the orange pads onto green plastic.
            V t=arm->pose.r.inv(p-arm->pose.p);
            double dx=abs(t.x)-arm->gap*.5-8;
            double dz=max(0.,abs(t.z-190)-36);
            double refl=exp(-(dx*dx+t.y*t.y+dz*dz)/880.);
            rgb[i*3+2]=clip(rgb[i*3+2]+refl*41.,0,255);
            coef+=.05*refl;
        }
        for(int c=0;c<3;c++)rgb[i*3+c]=clip(rgb[i*3+c]*coef,0,255);
    }
}
