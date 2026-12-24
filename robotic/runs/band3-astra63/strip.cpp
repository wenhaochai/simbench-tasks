// Elastic ribbon dynamics. Units: mm, seconds; divide forces by a single
// vertex mass throughout, so the elastic moduli below are in s^-2.
#include <cmath>
#include <algorithm>
#include <vector>
#include <cstring>
using std::max;
using std::min;
namespace {
struct V {
    double x,y,z;
    V operator+(V a) const {return {x+a.x,y+a.y,z+a.z};}
    V operator-(V a) const {return {x-a.x,y-a.y,z-a.z};}
    V operator*(double t) const {return {x*t,y*t,z*t};}
    void operator+=(V a){*this=*this+a;}
    void operator-=(V a){*this=*this-a;}
    double dot(V a) const {return x*a.x+y*a.y+z*a.z;}
    V cross(V a) const {return {y*a.z-z*a.y,z*a.x-x*a.z,x*a.y-y*a.x};}
    double len2()const{return dot(*this);}
    double len()const{return std::sqrt(len2());}
    V unit()const{return *this*(1./std::sqrt(len2()+1e-25));}
};
struct Hand {
    V o,d,l,w;
    double gap;
    Hand(const double *a,const double*b,double t){
        auto interp=[&](int j){return a[j]+(b[j]-a[j])*t;};
        auto vec=[&](int j){return V{interp(j),interp(j+1),interp(j+2)};};
        o=vec(0); d=vec(3).unit(); w=d.cross(vec(6)).unit(); l=w.cross(d);
        gap=interp(12);
    }
    V coord(V x) const {V t=x-o; return {d.dot(t),l.dot(t),w.dot(t)};}
    V rotate(V a) const {return d*a.x+l*a.y+w*a.z;}
};
struct Contact {V n,vs;double push,mu,along;bool pad;};
struct Particle {
    V p,v,a;
    int nc;
    Contact ct[10];
    void contact(V n,double depth,V vs,double k,double damp,double mu,double along=0.,bool pad=false){
        // Nonadhesive compliant normal force and damped impact.
        if(depth<=0)return;
        double f=max(0.,depth*k-(v-vs).dot(n)*damp);
        if(f>0 && nc<10){a+=n*f; ct[nc++]={n,vs,f,mu,along,pad};}
    }
    void integrate(double dt,V &reaction){
        v+=a*dt;
        for(int i=0;i<nc;i++){
            const auto& c=ct[i];
            V vt=v-c.vs;
            vt-=c.n*vt.dot(c.n);
            // Impulse required to prevent slip, projected on Coulomb disk.
            double lim=c.mu*c.push*dt;
            V friction=vt;
            if(c.along>0.){
                // Different resistance to sliding over the printed layers of
                // the shaft (axial) and sliding along them (circumferential).
                double limx=c.along*c.push*dt;
                friction={max(-limx,min(limx,vt.x)),vt.y,vt.z};
                double q=vt.y*vt.y+vt.z*vt.z;
                if(q>lim*lim){double s=lim/sqrt(q);friction.y*=s;friction.z*=s;}
            }else if(vt.len2()>lim*lim)friction=vt*(lim/vt.len());
            v-=friction;
            if(c.pad)reaction+=friction-c.n*(dt*c.push);
        }
        p+=v*dt;
    }
};
struct Span {
    Particle lo,hi;
    V x,w,v,dx,dw;
    double bend,rest;
};
struct Options {
    double rate, width, radius, axial, diagonal, crossbar, bend, twist,
    native, stretch_damp,bend_damp,twist_damp,drag,gravity,
    table_k,mu_floor,peg_k,mu_peg,pad_k,mu_pad,pad_width,pad_len,pad_back,
    pad_depth,pad_corner,cap_rad,shaft_rad,cap_len,floor,wall,mu_along,compliance,stiff_z,flex_time;
};
inline void spring(Particle&a, Particle&b, double rest,double k,double c){
    V x=b.p-a.p;
    double r=1./std::sqrt(x.len2()+1e-22);
    V f=x*(k*(1.-rest*r)+c*(b.v-a.v).dot(x)*r*r);
    a.a+=f;b.a-=f;
}
// Distance to a finite cylinder with flat ends. Axis is X, base at 0.
inline void cylinder(Particle&a,V q,double r,double h,double br,double k,double c,double mu,double along=0.){
    if(q.x < -br || q.x > h+br || fabs(q.y)>r+br || fabs(q.z)>r+br)return;
    double m=std::sqrt(q.y*q.y+q.z*q.z+1e-20), dr=m-r;
    if(dr>=br)return;
    double dx=max(-q.x,q.x-h);
    V rad={0,q.y/m,q.z/m}, ax={q.x<h*.5?-1.:1.,0,0};
    if(dx>0 && dr>0){
        double l=std::sqrt(dx*dx+dr*dr);
        a.contact((rad*dr+ax*dx)*(1./l),br-l,{},k,c,mu);
    }else if(dx>dr) a.contact(ax,br-dx,{},k,c,mu);
    else a.contact(rad,br-dr,{},k,c,mu,along);
}
inline double sign(double d){return d<0?-1.:1.;}
// Rounded jaw pads, with their velocities evaluated at the contact point.
inline void jaw(Particle &a,V q,const Hand& h,const Hand& prev,double dt,
                int moving,const Options& o,double damp){
    const double l=o.pad_len, b=o.pad_back, w=o.pad_width, t=o.pad_depth, corner=o.pad_corner;
    double gap=h.gap*moving;
    V r={q.x-.5*(l-b),q.y+gap+(moving?.5:-.5)*t,q.z};
    V u={fabs(r.x)-(.5*(l+b)-corner),fabs(r.y)-(.5*t-corner),fabs(r.z)-(.5*w-corner)};
    double s=max(u.x,max(u.y,u.z));
    double br=o.radius+corner;
    if(s>=br)return;
    V dir;
    if(s<=0) {
        dir=(u.y==s)?V{0,sign(r.y),0}:(u.z==s?V{0,0,sign(r.z)}:V{sign(r.x),0,0});
    }else{
        V d={max(0.,u.x)*sign(r.x),max(0.,u.y)*sign(r.y),max(0.,u.z)*sign(r.z)};
        s=d.len(); if(s>=br)return; dir=d*(1./s);
    }
    V old=q;old.y+=gap-prev.gap*moving;
    V vs=(a.p-prev.o-prev.rotate(old))*(1./dt);
    a.contact(h.rotate(dir),br-s,vs,o.pad_k,damp,o.mu_pad,0.,true);
}
inline void scenery(Particle &a,const Options &o,const V *pegs,const Hand&h,const Hand&prev,double dt,
                     double tc,double pc,double dc){
    const V p=a.p;
    if (p.z<o.floor+o.radius) a.contact({0,0,1},o.floor+o.radius-p.z,{},o.table_k,tc,o.mu_floor);
    if (p.x>o.wall-o.radius && fabs(p.y)<150.) a.contact({-1,0,0},p.x+o.radius-o.wall,{},o.table_k,tc,o.mu_floor);
    if (p.x>300){
        for(int j=0;j<3;j++){
            V q=p-pegs[j];
            if(fabs(q.y)>26||fabs(q.z)>26) continue;
            cylinder(a,q,o.cap_rad,o.cap_len,o.radius,o.peg_k,pc,o.mu_peg);
            q.x-=o.cap_len-1.;
            cylinder(a,q,o.shaft_rad,o.wall-pegs[j].x-o.cap_len+3.,o.radius,o.peg_k,pc,o.mu_peg,o.mu_along);
        }
    }
    if((p-h.o).len2()<9000.){
        V q=h.coord(p);
        if(fabs(q.z)<.5*o.pad_width+o.radius && q.x<o.pad_len+o.radius && q.x> -o.pad_back-o.radius){
            jaw(a,q,h,prev,dt,0,o,dc);
            jaw(a,q,h,prev,dt,1,o,dc);
        }
    }
}
struct Solver {
    int N;const Options o;const V *pegs;
    std::vector<Span> band;
    double tc,pc,dc;
    V flex={}, flex_v={};
    Solver(int n,const Options& cfg,const V* pegs_,const V* init):N(n),o(cfg),pegs(pegs_),band(n){
        tc=1.25*sqrt(o.table_k); pc=1.1*sqrt(o.peg_k);dc=.66*sqrt(o.pad_k);
        for(int i=0;i<N;++i){
            auto&s=band[i];s.lo.p=init[2*i];s.hi.p=init[2*i+1];s.x=(s.lo.p+s.hi.p)*.5;
        }
        for(int i=0;i<N;++i){
            auto&s=band[i];auto&a=band[(i+N-1)%N];auto&b=band[(i+1)%N];
            V t=(b.x-a.x)*.5, lap=a.x+b.x-s.x*2.;
            s.rest=(b.x-s.x).len();
            // signed, material-frame spontaneous curvature of the strip
            s.bend=o.native*lap.dot(t.cross({0,0,1}))/max(t.len2(),1e-6);
        }
    }
    void step(double dt,const Hand&h,const Hand&prev){
        V g={0,0,-o.gravity};
        for(auto&s:band){
            s.lo.a=g-s.lo.v*o.drag;s.hi.a=g-s.hi.v*o.drag;
            s.lo.nc=s.hi.nc=0;
            s.x=(s.lo.p+s.hi.p)*.5;
            s.w=s.hi.p-s.lo.p;
            s.v=(s.lo.v+s.hi.v)*.5;
            s.dw=s.hi.v-s.lo.v;
        }
        for(int i=0;i<N;++i){
            Span&s=band[i],&b=band[i+1<N?i+1:0],&a=band[i?i-1:N-1];
            // Two tensile rails, crossbars and shear diagonals.
            spring(s.lo,b.lo,s.rest,o.axial,o.stretch_damp);
            spring(s.hi,b.hi,s.rest,o.axial,o.stretch_damp);
            spring(s.lo,s.hi,o.width,o.crossbar,o.stretch_damp);
            double diag=sqrt(s.rest*s.rest+o.width*o.width);
            spring(s.lo,b.hi,diag,o.diagonal,.55*o.stretch_damp);
            spring(s.hi,b.lo,diag,o.diagonal,.55*o.stretch_damp);
            // Bending energy per section, with t a centered tangent and w
            // the transverse material vector: |laplacian(x) - k0 t X w|^2.
            V t=(b.x-a.x)*.5;
            double k=s.bend/o.width;
            V e=a.x+b.x-s.x*2.-t.cross(s.w)*k;
            V de=a.v+b.v-s.v*2.-(((b.v-a.v)*.5).cross(s.w)+t.cross(s.dw))*k;
            V f=e*o.bend+de*o.bend_damp;
            V u=s.w.cross(f)*(.5*k);
            V m=f.cross(t)*(2*k);
            a.lo.a-=f+u; a.hi.a-=f+u;
            b.lo.a-=f-u; b.hi.a-=f-u;
            s.lo.a+=f*2.-m;s.hi.a+=f*2.+m;
            // Twist/warp stiffness and internal dissipation.
            V tau=(b.w-s.w)*o.twist+(b.dw-s.dw)*o.twist_damp;
            s.hi.a+=tau;s.lo.a-=tau;b.hi.a-=tau;b.lo.a+=tau;
        }
        V reaction={};
        for(auto&s:band){
            scenery(s.lo,o,pegs,h,prev,dt,tc,pc,dc);
            scenery(s.hi,o,pegs,h,prev,dt,tc,pc,dc);
            s.lo.integrate(dt,reaction); s.hi.integrate(dt,reaction);
        }
        // Compliance about the prescribed pose: a critically damped spring
        // supporting the wrist. Only the actual pad reaction loads this DOF.
        double omega=1./o.flex_time;
        V force=reaction*(1./dt);
        force.z*=o.stiff_z;
        flex_v+=((force*(o.compliance*1.e-6)-flex)*(omega*omega)-flex_v*(2.*omega))*dt;
        flex+=flex_v*dt;
    }
};
}
// Symplectic Euler, small substeps, continuously interpolated kinematic jaws.
extern "C" int simulate(int n,int frames,int stride,const double *times,double*robot,
                        const double*posts,const double*options,double*positions){
    auto* out=reinterpret_cast<V*>(positions);
    Solver s(n,*reinterpret_cast<const Options*>(options),reinterpret_cast<const V*>(posts),out);
    Hand last(robot,robot,0);
    std::vector<double> reference(robot,robot+frames*stride);
    for(int j=1;j<frames;j++){
        const double *a=reference.data()+(j-1)*stride,*b=a+stride;
        double time=times[j]-times[j-1];
        int steps=max(1,int(std::ceil(time*s.o.rate-1e-7)));
        for(int k=1;k<=steps;k++){
            Hand h(a,b,double(k)/steps); h.o+=s.flex;
            s.step(time/steps,h,last);last=h;
        }
        auto* row=robot+j*stride;
        for(int col:{0,13,stride-3}){
            row[col]+=s.flex.x;row[col+1]+=s.flex.y;row[col+2]+=s.flex.z;
        }
        for(int i=0;i<n;++i){
            auto& q=s.band[i];
            if(!(q.lo.p.len2()<1.e10 && q.hi.p.len2()<1.e10))return j;
            out[2*(j*n+i)]=q.lo.p;out[2*(j*n+i)+1]=q.hi.p;
        }
    }
    return 0;
}
