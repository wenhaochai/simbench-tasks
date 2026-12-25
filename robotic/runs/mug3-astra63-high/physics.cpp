#include "math3.h"
#include <vector>
#include <array>
using namespace std;
// Distances in mm, time in seconds, mass in kg. Forces in mN.
struct Arm { V p; R r; double gap; };
struct State {Pose mug; V v,w; double load[6]{};};
struct Params {
    double height,top,bottom,wall,mass,cx,cz;
    double width,tip,pad,tipSlope,jawX,jawY,kpad,mu,damping,kt;
    double floorZ,muTable,kTable,muWood,kWood;
};
struct Spring { V slip{}; void reset(){slip={};} };
struct Sample { V x;double rad; Spring finger[2],table,pole,base; };
struct Bar {Pose frame; V half;};
struct Peg {V x; double rad; double id;};
struct Node {Peg peg; Spring wall,bar[8];};
// Contact of a point with a rounded box. Return separation and outward normal.
static inline double box(V p,V h,double rad,V&n){
    V q={abs(p.x)-h.x,abs(p.y)-h.y,abs(p.z)-h.z};
    if(q.x>=rad||q.y>=rad||q.z>=rad)return 1;
    V a={max(q.x,0.),max(q.y,0.),max(q.z,0.)}; double d=a.len();
    if(d>1e-8){n={copysign(a.x,p.x)/d,copysign(a.y,p.y)/d,copysign(a.z,p.z)/d};return d-rad;}
    if(q.x>q.y&&q.x>q.z){n={copysign(1.,p.x),0,0};return q.x-rad;}
    if(q.y>q.z){n={0,copysign(1.,p.y),0};return q.y-rad;}
    n={0,0,copysign(1.,p.z)};return q.z-rad;
}
struct Simulator {
    Params m;
    double dt;
    V com,invI;
    V c,v{},w{},force,torque; R r;
    double load[6]{};
    vector<Sample> samples;
    vector<Node> pegs;
    const Bar *bars;int nb;
    Bar pole,base;
    Simulator(Params par,double step,Pose start,Bar *shapes,int n,Peg*points,int np):m(par),dt(step),bars(shapes),nb(n),pole(shapes[n]),base(shapes[n+1]){
        com={m.cx,0,-m.cz}; r=start.r;c=start.p+r*com;
        // Approximate moments of the thin shell, bottom and handle
        invI=V{1./1530,1./1870,1./1780}/m.mass;
        auto append=[&](V a,double rad){samples.push_back({a-com,rad});};
        for(int j=0;j<=16;j++)for(int i=0;i<72;i++){
            double f=j/16.,a=(i+.25*(j%2))*M_PI/36;
            double radius=m.top+(m.bottom-m.top)*f-m.wall*.5;
            append({radius*cos(a),radius*sin(a),-m.wall*.5-f*(m.height-m.wall)},m.wall*.5);
        }
        for(int j=-5;j<=5;j++)for(int i=-5;i<=5;i++)if(i*i+j*j<30)
            append({i*6.8,j*6.8,2.-m.height},1.9);
        for(int j=0;j<n;j++){
            Bar b=bars[j];
            int k=max(1,int(b.half.x/3+.5));
            for(int u=0;u<=k;u++)for(int h=-1;h<=1;h++){
                V q={ (2.*u/k-1)*(b.half.x-1),h*(b.half.y-1),0};
                append(b.frame.p+b.frame.r*q,b.half.z);
            }
        }
        for(int i=0;i<np;i++)pegs.push_back({points[i]});
    }
    // Elastic Coulomb contact. The tangential spring retains the shear deformation
    // only while in contact, and yields at the friction limit.
    void contact(Spring& s,V x,V n,double depth,V surface,double k,double friction,double tau,double shear,int id){
        V dv=v+w.cross(x)-surface;
        double vn=dv.dot(n);
        double fn=k*max(0.,depth-vn*tau*min(1.,depth*2));
        V vt=dv-n*vn;
        s.slip=s.slip-n*s.slip.dot(n)+vt*dt;
        double ks=k*shear;
        double limit=friction*fn;
        V ft=(s.slip+vt*tau)*ks;
        if(ft.sq()>limit*limit){ft=ft.unit()*limit;s.slip=ft/ks;}
        V f=n*fn-ft;
        force+=f;torque+=x.cross(f);load[id]+=fn;
    }
    void jaw(Sample &s,V p,int side,const Arm&a,const Arm&prev){
        double sign=side?1.:-1.; Spring&spring=s.finger[side];
        // A tapered Fin Ray finger with a compliant flat inner face and rounded edges.
        double u=sign*(p.x-m.jawX)-a.gap*.5, y=p.y-m.jawY;
        double l=-m.pad+m.tipSlope*(p.z-195), h=40-.34*(p.z-150);
        if(u<l-s.rad||u>h+s.rad||abs(y)>m.width*.5+s.rad||p.z>m.tip+s.rad||p.z<110){spring.reset();return;}
        double round=5.; V n;
        double d=box({u-(l+h)*.5,y,p.z-(m.tip+110)*.5},
                     {(h-l)*.5-round,m.width*.5-round,(m.tip-110)*.5-round},s.rad+round,n);
        if(d>=0){spring.reset();return;}
        n={sign*n.x,n.y,n.z-n.x*(n.x<0?m.tipSlope:-.34)};n=n.unit();
        V oldP=p+V{sign*.5*(prev.gap-a.gap),0,0};
        V speed=(a.p-prev.p+(a.r*p-prev.r*oldP))/dt;
        contact(spring,r*s.x,a.r*n,-d,speed,m.kpad,m.mu,m.damping,m.kt,side);
    }
    void woodBox(Spring&spring,const Bar&b,V point,double rad){
        V n; double d=box(b.frame.r.inv(point-b.frame.p),b.half,rad,n);
        if(d>=0){spring.reset();return;}
        contact(spring,point-c,b.frame.r*n,-d,{},m.kWood*.33,m.muWood,.002,1,3);
    }
    void branches(){
        for(auto &node:pegs){
            V d=node.peg.x-c;
            if(d.sq()>115*115)continue;
            V p=r.inv(d)+com;
            double radius=node.peg.rad;
            // Closest point on the wall meridian and on the inside/outside bottom.
            double rho=sqrt(p.x*p.x+p.y*p.y);
            double z=clip(p.z,-m.height+m.wall*.5,-m.wall*.5);
            double rad=m.top-m.wall*.5+(m.top-m.bottom)*(z+m.wall*.5)/(m.height-m.wall);
            V q=V{p.x,p.y,0}*(rad/(rho+1e-10))+V{0,0,z};
            V btm={p.x,p.y,-m.height+2};
            bool bottom=rho<m.bottom&&(btm-p).sq()<(q-p).sq();if(bottom)q=btm;
            double dist=(q-p).len(),depth=radius+(bottom?2:m.wall*.5)-dist;
            if(depth>0)contact(node.wall,r*(q-com),r*(q-p).unit(),depth,{},m.kWood,m.muWood,.002,1,4);
            else node.wall.reset();
            for(int j=0;j<nb;j++){
                const Bar&b=bars[j]; Spring&spring=node.bar[j];
                V n; double bevel=1.25;
                double D=box(b.frame.r.inv(p-b.frame.p),b.half-V{bevel,bevel,bevel},radius+bevel,n);
                if(D>=0){spring.reset();continue;}
                n=r*(b.frame.r*n);contact(spring,d-n*radius,-n,-D,{},m.kWood,m.muWood,.0017,1,5);
            }
        }
    }
    void step(const Arm&a,const Arm&prev){
        force={0,0,-9810*m.mass};torque={};for(double &l:load)l=0;
        V center=a.r.inv(c-a.p);R rel=a.r.inv(r);
        bool touch=abs(center.y)<115&&abs(center.x)<190&&center.z<350&&center.z>5;
        bool low=c.z<m.floorZ+112;
        V post=c-pole.frame.p;bool near=post.x*post.x+post.y*post.y<140*140;
        bool atbase=low&&post.x*post.x+post.y*post.y<230*230;
        if(low||touch||near)for(auto&s:samples){
            if(touch){
                V p=center+rel*s.x;
                if(abs(p.y-m.jawY)<m.width*.5+s.rad){jaw(s,p,0,a,prev);jaw(s,p,1,a,prev);}
                else s.finger[0].reset(),s.finger[1].reset();
            }
            if(low||near){
                V dx=r*s.x; V p=c+dx;
                if(low){
                    double depth=m.floorZ+s.rad-p.z;
                    if(depth>0)contact(s.table,dx,{0,0,1},depth,{},m.kTable,m.muTable,.0016,.8,2);
                    else s.table.reset();
                    if(atbase)woodBox(s.base,base,p,s.rad);
                }
                if(near)woodBox(s.pole,pole,p,s.rad);
            }
        }
        branches();
        // semi-implicit Newton-Euler integration
        v+=force*(dt/m.mass); c+=v*dt;
        V L=r.inv(w);V I={1/invI.x,1/invI.y,1/invI.z};
        w+=r*((r.inv(torque)-L.cross(L.mul(I))).mul(invI))*dt;
        r=r.rotate(w*dt);
    }
    State read()const{
        State s={{c-r*com,r},v,w};copy(load,load+6,s.load);return s;
    }
};
extern "C" void simulate(Params *par,double dt,Pose *start,Bar *bars,int nb,Peg*points,int np,Arm *arms,int count,int stride,State *out){
    Simulator sim(*par,dt,*start,bars,nb,points,np);
    out[0]=sim.read();
    for(int j=1;j<count;j++){
        sim.step(arms[j],arms[j-1]);
        if(j%stride==0)out[j/stride]=sim.read();
    }
}
