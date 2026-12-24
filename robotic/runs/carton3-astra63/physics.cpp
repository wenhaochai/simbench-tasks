// Single dynamic cuboid, kinematically driven spherical contact elements and
// a planar support. All forces and inertias below are divided by box mass.
// Units: mm, seconds, radians. Build: g++ -O3 -std=c++17 -shared -fPIC physics.cpp -o physics.so
#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;
namespace {
struct V {
    double x,y,z;
    V operator+(V b) const {return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b) const {return {x-b.x,y-b.y,z-b.z};}
    V operator*(double s) const {return {x*s,y*s,z*s};}
    V operator*(V b) const {return {x*b.x,y*b.y,z*b.z};}
    V &operator+=(V b){*this=*this+b;return *this;}
    double dot(V b) const {return x*b.x+y*b.y+z*b.z;}
    V cross(V b) const {return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    double sq() const {return dot(*this);}
    V limit(double l) const {double t=sq(); return t>l*l ? *this*(l/sqrt(t)) : *this;}
    V unit() const {return *this*(1./sqrt(sq()));}
};
struct Frame {
    V x,y,z; // local axes in world
    V apply(V b) const {return x*b.x+y*b.y+z*b.z;}
    V local(V b) const {return {x.dot(b),y.dot(b),z.dot(b)};}
    void rotate(V a){
        // Cayley update
        double k=1/(1+.25*a.sq());
        auto spin=[&](V u){V d=a.cross(u);return u+(d+a.cross(d)*.5)*k;};
        x=spin(x); y=spin(y); z=spin(z);
    }
};
struct Body {
    V p; Frame rot;
    V v,omega;
};
struct Wrench {V f,torque;};
struct Node {V p,omega;double radius,scale;};
struct Material {
    double stiffness,damping,mu,kt,ct,rolling,twisting,krot,crot;
};
struct PadState {
    // Tangential & angular displacement in a contact patch, like the
    // Cundall-Strack spring. Discarded on separation, truncated on slip.
    V shear,angular;
    double contact(Wrench &total,V r,V normal,double overlap,V slip,V spin,V advect,
                   double scale,const Material &mat,double dt){
        double vn=slip.dot(normal);
        double fn=scale*max(0.,mat.stiffness*overlap-mat.damping*vn);
        if(fn<=0){*this={};return 0;}
        V vt=slip-normal*vn;
        shear+=(vt+advect.cross(shear))*dt;
        shear+=normal*(-normal.dot(shear));
        double ftmax=mat.mu*fn;
        V elastic=shear*(scale*mat.kt);
        if(elastic.sq()>ftmax*ftmax){
            elastic=elastic.limit(ftmax);
            shear=elastic*(1/(scale*mat.kt));
        }
        V force=normal*fn-(elastic+vt*(mat.ct*scale)).limit(ftmax);
        total.f+=force;
        total.torque+=r.cross(force);
        // Finite area pads can transmit bounded twisting and rolling moments.
        if(mat.krot>0){
            angular+=(spin+advect.cross(angular))*dt;
            V u=angular*(scale*mat.krot);
            V twist=normal*normal.dot(u);
            V couple=twist.limit(fn*mat.twisting)+(u-twist).limit(fn*mat.rolling);
            angular=couple*(1./(scale*mat.krot));
            couple+=spin*(scale*mat.crot);
            twist=normal*normal.dot(couple);
            couple=twist.limit(fn*mat.twisting)+(couple-twist).limit(fn*mat.rolling);
            total.torque+=couple*(-1.0);
        }
        return fn;
    }
};
static inline double clamp_axis(double a,double size){return min(size,max(-size,a));}
// Exact signed distance to an oriented box in its body frame.
static inline double distance(V u,V h,V &n){
    V d=u-V{clamp_axis(u.x,h.x),clamp_axis(u.y,h.y),clamp_axis(u.z,h.z)};
    double d2=d.sq();
    if(d2>1e-15){double l=sqrt(d2);n=d*(1/l);return l;}
    double x=abs(u.x)-h.x,y=abs(u.y)-h.y,z=abs(u.z)-h.z;
    if(x>=y && x>=z){n={copysign(1.,u.x),0,0};return x;}
    if(y>=z){n={0,copysign(1.,u.y),0};return y;}
    n={0,0,copysign(1.,u.z)};return z;
}
}
extern "C" void simulate(int frames,int count,int steps,double period,const Node *nodes,
                         Body *state,const double *param,double *report){
    const double dt=period/steps;
    const V h={param[0]*.5,param[1]*.5,param[2]*.5};
    const double floor=param[3],inertia=param[4];
    const V invI={3/((h.y*h.y+h.z*h.z)*inertia),3/((h.x*h.x+h.z*h.z)*inertia),3/((h.y*h.y+h.x*h.x)*inertia)};
    const Material rubber=*(const Material*)(param+5),table=*(const Material*)(param+14);
    const double clearance=h.x*h.x+h.y*h.y+h.z*h.z;
    vector<PadState> patches(count);
    PadState feet[8]={};
    Body box=*state;
    V L={};
    for(int f=1; f<frames; ++f){
        const Node *curr=nodes+(f-1)*count,*next=curr+count;
        for(int it=0;it<steps;++it){
            double alpha=double(it)/steps;
            Wrench total={{0.,0.,-9810.},{}};
            V p=box.p,v=box.v,om=box.omega;
            Frame &R=box.rot;
            if(p.z-floor<=sqrt(clearance)){
                for(int j=0;j<8;j++){
                    V r=R.apply({j&1?h.x:-h.x,j&2?h.y:-h.y,j&4?h.z:-h.z});
                    double penetration=floor-(p.z+r.z);
                    if(penetration>0){
                        feet[j].contact(total,r,{0,0,1},penetration,v+om.cross(r),om,{},1,table,dt);
                    }else feet[j]={};
                }
            }
            for(int j=0;j<count;++j){
                const Node &a=curr[j],&b=next[j];
                V delta=b.p-a.p;
                V rel=(a.p-p)+delta*alpha;
                if(rel.sq()>pow(sqrt(clearance)+a.radius,2)) {patches[j]={};continue;}
                V n,u=R.local(rel);
                double gap=distance(u,h,n);
                if(gap>=a.radius){patches[j]={};continue;}
                V normal=R.apply(n)*-1.;  // contact pushes box away from finger
                V r=rel+normal*gap;
                V handV=delta*(1/period)+a.omega.cross(r-rel);
                V slip=v+om.cross(r)-handV;
                double magnitude=patches[j].contact(total,r,normal,a.radius-gap,slip,om-a.omega,om,
                                                a.scale,rubber,dt);
                if(report)report[f*count+j]+=magnitude/(9810.*steps);
            }
            // Semi-implicit update with world angular momentum, body inertia.
            box.v+=total.f*dt;
            box.p+=box.v*dt;
            L+=total.torque*dt;
            box.omega=R.apply(invI*R.local(L));
            R.rotate(box.omega*dt);
        }
        state[f]=box;
    }
}
