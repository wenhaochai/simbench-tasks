// One free rigid body in a field of prescribed colliders.  Units: mm, s,
// forces divided by the mass of the cup. The tool geometry moves, not the cup.
#include <cmath>
#include <vector>
#include <algorithm>
#include <array>
using namespace std;

struct V {
    double x=0,y=0,z=0;
    V operator+(V q) const {return {x+q.x,y+q.y,z+q.z};}
    V operator-(V q) const {return {x-q.x,y-q.y,z-q.z};}
    V operator*(double a) const {return {a*x,a*y,a*z};}
    V operator*(V q) const {return {x*q.x,y*q.y,z*q.z};}
    V& operator+=(V q){x+=q.x; y+=q.y; z+=q.z;return *this;}
    V& operator-=(V q){x-=q.x; y-=q.y; z-=q.z;return *this;}
    double dot(V q) const {return x*q.x+y*q.y+z*q.z;}
    double norm2() const {return dot(*this);}
    V cross(V q) const {return {y*q.z-z*q.y,z*q.x-x*q.z,x*q.y-y*q.x};}
};
struct Rotation {
    V a,b,c; // columns
    V operator*(V v) const {return a*v.x+b*v.y+c*v.z;}
    V inv(V v) const {return {a.dot(v),b.dot(v),c.dot(v)};}
    void rotate(V w){
        double t=w.norm2(); double u=1-t/6, v=.5-t/24;
        if(t>.001){u=sin(sqrt(t))/sqrt(t);v=(1-cos(sqrt(t)))/t;}
        auto f=[&](V &x){V dx=w.cross(x);x+=dx*u+w.cross(dx)*v;};
        f(a);f(b);f(c);
    }
    void normalize(){
        a=a*(1/sqrt(a.norm2())); c=a.cross(b); c=c*(1/sqrt(c.norm2())); b=c.cross(a);
    }
};
struct Pose {V p; Rotation R;};
struct Body {
    Pose pose;
    V vel, L; // world linear velocity and angular momentum
    V I; // principal moments per mass
    V omega() const {V l=pose.R.inv(L);return pose.R*V{l.x/I.x,l.y/I.y,l.z/I.z};}
};
struct Robot {Pose pose;double gap;};
struct Sample {V x;double radius,weight;};
struct Patch {V displacement;int step=-2;};
struct Material {double k,damp,mu,kt,dtan;};
struct Totals {V acc,torque; double load[5]{};};

// Tangent spring for pre-sliding deformation. Project the shear force onto the
// Coulomb disk; slide the rest, and discard all history on loss of contact.
static inline void contact(Patch &patch, int step, double dt, V n, double depth,
                   V arm, V dv, V surface_rot, Material m, double w, Totals &sum, int id){
    double vn=dv.dot(n);
    double normal=m.k*depth-m.damp*vn;
    if(normal<=0) return;
    V vt=dv-n*vn;
    V tang=vt*dt;
    if(patch.step==step-1){
        V x=patch.displacement; x+=surface_rot.cross(x);
        tang+=x-n*x.dot(n);
    }
    V shear=tang*m.kt+vt*m.dtan;
    double limit=m.mu*normal, q=shear.norm2();
    if(q>limit*limit){
        shear=shear*(limit/sqrt(q));
        // Keep elastic extension inside the friction bound during sliding.
        tang=shear*(1/m.kt);
    }
    patch.displacement=tang; patch.step=step;
    V a=(n*normal-shear)*w;
    sum.acc+=a;sum.torque+=arm.cross(a);sum.load[id]+=normal*w;
}
struct Box {
    V center,half;
    bool collide(V p, double radius, V& n, double& depth) const {
        V v=p-center;
        double x=abs(v.x)-half.x, y=abs(v.y)-half.y, z=abs(v.z)-half.z;
        if(x>=radius || y>=radius || z>=radius) return false;
        if(x<=0 && y<=0 && z<=0){
            if(x>y && x>z){n={copysign(1.,v.x),0,0};depth=radius-x;}
            else if(y>z){n={0,copysign(1.,v.y),0};depth=radius-y;}
            else{n={0,0,copysign(1.,v.z)};depth=radius-z;}
            return true;
        }
        V u={copysign(max(0.,x),v.x),copysign(max(0.,y),v.y),copysign(max(0.,z),v.z)};
        double d=u.norm2(); if(d>=radius*radius) return false;
        d=sqrt(d);depth=radius-d; n=u*(1/d);return true;
    }
};
struct Peg {V base,tip;double radius;};
struct Output {Pose pose; V lin,ang; double loads[5];};
struct Params {
    double floor_z,base_height,post_half,base_half,post_height;
    double tip,shoulder,width,thickness,tip_thickness,bulge,bevel;
    Material pad,wood,mat;
};
// Extruded rubber pad with flat grasping face and a tapered back. x points
// from the center of the gap into the pad, z along the finger.
struct Pad {
    double x0,x1,y,z0,z1,z2,bevel,slope,den;
    Pad(const Params &p): x0(-p.bulge),x1(p.thickness),y(p.width*.5),
        z0(101),z1(p.shoulder),z2(p.tip),bevel(p.bevel),
        slope((x1-p.tip_thickness)/(z2-z1)),den(1/sqrt(1+slope*slope)){}
    bool collide(V v,double rad,V& n,double& depth) const {
        if(v.x<x0-rad || v.x>x1+rad || v.z>z2+rad || v.z<z0-rad || abs(v.y)>y+rad)return false;
        double d=(v.x-x1+slope*(v.z-z1))*den;
        if(d>rad)return false;
        Box bx={{(x0+x1)*.5,0,(z0+z2)*.5},{(x1-x0)*.5-bevel,y-bevel,(z2-z0)*.5-bevel}};
        if(!bx.collide(v,rad+bevel,n,depth))return false;
        if(rad-d<depth){n={den,0,den*slope};depth=rad-d;}
        return true;
    }
};

extern "C" void simulate(int steps,int npoints,const Sample* samples, const Body* initial,
        const V* com0, const Robot* path,const double* dts,const int* record,
        const Pose* rack0,int npegs,const Peg* pegs,const Params* pp,Output* outputs){
    Body state=*initial; V com=*com0; Pose stand=*rack0;
    const Params& p=*pp;
    Pad pad(p);
    Box base={{0,0,.5*p.base_height},{p.base_half,p.base_half,.5*p.base_height}};
    Box post={{0,0,p.post_height*.5},{p.post_half,p.post_half,p.post_height*.5}};
    Box palm={{0,0,48},{75,25,37}};
    vector<Patch> hist((npegs+6)*npoints);
    vector<V> axis(npegs);vector<double> invlen(npegs);
    for(int i=0;i<npegs;i++){
        axis[i]=pegs[i].tip-pegs[i].base;
        invlen[i]=1/axis[i].norm2();
    }
    vector<int> close;
    Totals sum{};
    for(int it=0;it<=steps;it++){
        Pose& cup=state.pose;
        V omega=state.omega();
        if(record[it]>=0){
            auto& out=outputs[record[it]];
            out.pose={cup.p-cup.R*com,cup.R};
            out.lin=state.vel;out.ang=omega;
            for(int j=0;j<5;j++)out.loads[j]=sum.load[j];
        }
        if(it==steps)break;
        double dt=dts[it];
        const auto& tool=path[it].pose;
        const auto& next=path[it+1].pose;
        double gap=path[it].gap*.5;
        double rate=(path[it+1].gap*.5-gap)/dt;
        V dv=(next.p-tool.p)*(1/dt);
        V dw=(tool.R.a.cross(next.R.a)+tool.R.b.cross(next.R.b)+tool.R.c.cross(next.R.c))*.5;
        V handomega=dw*(1/dt);
        V ctool=tool.R.inv(cup.p-tool.p);
        V cs=stand.R.inv(cup.p-stand.p);
        bool fingers=abs(ctool.x)<200 && abs(ctool.y)<125 && ctool.z>0 && ctool.z<p.tip+100;
        bool haspalm=ctool.z<185;
        bool rack=abs(cs.x)<210 && abs(cs.y)<210 && cs.z<p.post_height+105;
        bool onbase=rack && cs.z<p.base_height+105;
        bool pole=rack && abs(cs.x)<117 && abs(cs.y)<117;
        close.clear();
        if(rack)for(int i=0;i<npegs;i++){
            V v=cs-pegs[i].base;
            if((v-axis[i]*clamp(v.dot(axis[i])*invlen[i],0.,1.)).norm2()<110*110)close.push_back(i);
        }
        sum={};sum.acc.z=-9810;
        for(int j=0;j<npoints;j++){
            auto &s=samples[j];
            V off=cup.R*s.x;
            V pos=cup.p+off;
            V n;double dep;
            Patch* memory=&hist[j*(npegs+6)];
            auto fixed=[&](int index,V n,double overlap,Material mat,int id){
                V arm=off-n*s.radius;
                contact(memory[index],it,dt,n,overlap,arm,state.vel+omega.cross(arm),{},mat,s.weight,sum,id);
            };
            double depth=p.floor_z+s.radius-pos.z;
            if(depth>0)fixed(0,{0,0,1},depth,p.mat,0);
            if(rack){
                V q=cs+stand.R.inv(off);
                if(onbase && base.collide(q,s.radius,n,dep))fixed(1,stand.R*n,dep,p.wood,3);
                if(pole && post.collide(q,s.radius,n,dep))fixed(2,stand.R*n,dep,p.wood,3);
                for(int i:close){
                    V u=q-pegs[i].base;
                    u-=axis[i]*clamp(u.dot(axis[i])*invlen[i],0.,1.);
                    double r=pegs[i].radius+s.radius, d=u.norm2();
                    if(d<r*r){
                        d=sqrt(max(d,1.e-14));
                        fixed(6+i,stand.R*(u*(1/d)),r-d,p.wood,4);
                    }
                }
            }
            if(fingers){
                V q=ctool+tool.R.inv(off);
                auto moving=[&](int index,V normal,double overlap,double speed,int id){
                    V n=tool.R*normal, arm=off-n*s.radius;
                    V other=dv+handomega.cross((cup.p-tool.p)+arm)+tool.R.a*speed;
                    contact(memory[index],it,dt,n,overlap,arm,state.vel+omega.cross(arm)-other,dw,p.pad,s.weight,sum,id);
                };
                if(haspalm && palm.collide(q,s.radius,n,dep))moving(3,n,dep,0,1);
                if(abs(q.y)<pad.y+s.radius && q.z<pad.z2+s.radius && q.z>pad.z0-s.radius){
                    if(pad.collide({q.x-gap,q.y,q.z},s.radius,n,dep))moving(4,n,dep,rate,1);
                    if(pad.collide({-q.x-gap,q.y,q.z},s.radius,n,dep))moving(5,{-n.x,n.y,n.z},dep,-rate,2);
                }
            }
        }
        // Symplectic Euler, angular momentum in world coordinates.
        state.vel+=sum.acc*dt;
        state.L+=sum.torque*dt;
        cup.p+=state.vel*dt;
        cup.R.rotate(state.omega()*dt);
        if((it&63)==63)cup.R.normalize();
    }
}
