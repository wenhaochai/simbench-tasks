// A small implicit mass/spring and frictional contact solver. Units: mm, g, s.
// No robot state is used here except the transforms of the two moving wedges.
#include <cmath>
#include <algorithm>
#include <array>
using std::min;
using std::max;

namespace {
struct V {
    double x,y,z;
    V operator+(V a) const {return {x+a.x,y+a.y,z+a.z};}
    V operator-(V a) const {return {x-a.x,y-a.y,z-a.z};}
    V operator*(double k) const {return {k*x,k*y,k*z};}
    V& operator+=(V a){return *this=*this+a;}
    V& operator-=(V a){return *this=*this-a;}
    double dot(V a) const {return x*a.x+y*a.y+z*a.z;}
    double sq() const {return dot(*this);}
    double len() const {return std::sqrt(sq());}
    V unit() const {return *this*(1./max(len(),1.e-9));}
    V proj(V n) const {return n*dot(n);}
    V limited(double k) const { double q=sq(); return q>k*k ? *this*(k/std::sqrt(q)): *this; }
};
constexpr V up{0,0,1};
constexpr int N=30;  // link count, particles 0..N, bead N+1
constexpr int B=N+1;
constexpr int S=N+2;
constexpr int inner=7;
inline bool innerK(int i) {return i==inner || N-i==inner;}
inline bool outerK(int i) {return i==2 || N-i==2;}
inline double sq(double x){return x*x;}

struct Particle {
    V x, v;
    double inv, r, rjaw;
};

// Implicit Euler spring: j = -h*k*(g+h*v) - h*b*v
//     => v + g/(h+b/k) + j/(h*k*(h+b/k)) = 0.
// 'inv' below is the reciprocal effective inverse mass including the CFM.
struct Stretch {
    V n;
    double bias,soft,inv,j;
    void prepare(Particle* a, double h, double rest, double k, double tau) {
        V d=a[1].x-a[0].x;
        double l=max(d.len(),1.e-7); n=d*(1./l);
        bias=(l-rest)/(h+tau); soft=1./(k*h*(h+tau));
        inv=1./(a[0].inv+a[1].inv+soft);
        j*=.82; apply(a,j);
    }
    void apply(Particle* a, double t) {
        a[0].v-=n*(t*a[0].inv); a[1].v+=n*(t*a[1].inv);
    }
    void solve(Particle* a) {
        const double t=-inv*((a[1].v-a[0].v).dot(n)+bias+j*soft);
        j+=t; apply(a,t);
    }
};

// Isotropic discrete bending energy B |x_{i-1}-2x_i+x_{i+1}|^2/(2 l^3).
struct Bend {
    V bias,j;
    double soft,inv;
    void prepare(Particle* a,double h,double k,double tau) {
        bias=(a[0].x+a[2].x-a[1].x*2)*(1./(h+tau));
        soft=1./(k*h*(h+tau)); inv=1./(a[0].inv+4*a[1].inv+a[2].inv+soft);
        j=j*.82; apply(a,j);
    }
    void apply(Particle* a,V t) {
        a[0].v+=t*a[0].inv; a[1].v-=t*(2*a[1].inv); a[2].v+=t*a[2].inv;
    }
    void solve(Particle *a) {
        V t=(a[0].v+a[2].v-a[1].v*2+bias+j*soft)*(-inv);
        j+=t; apply(a,t);
    }
};

struct Contact {
    Particle* a;
    Particle* b;
    V n, v0, jt;
    double jn, inv, effective, soft,bias,mu;
    void init(Particle* a1,Particle* a2, V normal, V velocity,double depth,
              double h,double k,double tau,double friction) {
        a=a1; b=a2; n=normal; v0=velocity;
        jt={}; jn=0; mu=friction;
        double w=a->inv+(b?b->inv:0.);
        effective=1./w; soft=1./(h*k*(h+tau)); inv=1./(w+soft);
        bias=-depth/(h+tau);
    }
    void solve() {
        V v=a->v-(b?b->v:v0);
        double vn=v.dot(n);
        double normal=max(0.,jn-inv*(vn+bias+jn*soft));
        V t=(jt-(v-n*vn)*effective).limited(mu*normal);
        V impulse=n*(normal-jn)+(t-jt);
        jn=normal; jt=t;
        a->v+=impulse*a->inv;
        if (b) b->v-=impulse*b->inv;
    }
};

// The bead is a massive slider on a piecewise linear guide. Its bore bears
// laterally on the nearest point of the local cord and axially on either stop.
// Force reactions are distributed barycentrically back onto that segment.
struct Slider {
    int i;
    double u,inv,eff,soft,mu,stop;
    V bias,n,j;
    void prepare(Particle *p,double h,double limit,double k,double tau,double friction) {
        double best=1.e30, s=i+u;
        for(int m=max(inner,i-3);m<=min(N-inner-1,i+3);m++) {
            double l=max(0.,limit-m),r=min(1.,N-limit-m);
            if(l>r) continue;
            V d=p[m+1].x-p[m].x, delta=p[B].x-p[m].x;
            double f=std::clamp(delta.dot(d)/max(d.sq(),1.e-9),l,r);
            double e=(delta-d*f).sq();
            if(e<best) {best=e; s=m+f;}
        }
        i=(int)s; u=s-i;
        n=(p[i+1].x-p[i].x).unit();
        stop=s<limit+1.e-7?1.:(s>N-limit-1.e-7?-1.:0.);
        V delta=p[B].x-p[i].x*(1-u)-p[i+1].x*u;
        double w=p[B].inv+sq(1-u)*p[i].inv+sq(u)*p[i+1].inv;
        mu=friction; eff=1./w;
        soft=1./(h*k*(h+tau)); inv=1./(w+soft);
        bias=delta*(1./(h+tau)); j=j*.8; apply(p,j);
    }
    void apply(Particle* p,V t) {
        p[B].v+=t*p[B].inv;
        p[i].v-=t*((1-u)*p[i].inv);
        p[i+1].v-=t*(u*p[i+1].inv);
    }
    void solve(Particle* p) {
        V v=p[B].v-p[i].v*(1-u)-p[i+1].v*u;
        V x=j-(v+bias+j*soft)*inv;
        double axial=x.dot(n);
        V lateral=x-n*axial;
        double maxdrag=lateral.len()*mu;
        double drag=std::clamp(j.dot(n)-v.dot(n)*eff,-maxdrag,maxdrag);
        if(stop*axial>0 && stop*axial>stop*drag) drag=axial;
        V r=lateral+n*drag;
        apply(p,r-j); j=r;
    }
};

struct Jaw {
    V o,e,n,f; // tip, pointing proximally, inward normal, transverse
    V point(V a) const {return o+e*a.x+n*a.y+f*a.z;}
    V local(V p) const {p-=o;return {p.dot(e),p.dot(n),p.dot(f)};}
    // Signed distance to convex wedge. In local coordinates x in [0,60],
    // y in [-thickness(x),0], abs(z) <= half_width.
    double sdf(V a, V &grad, double width) const {
        double x=std::clamp(a.x,0.,58.);
        double z=std::clamp(a.z,-width,width);
        constexpr double base=6.2, slope=.205;
        if(a.y < -base-slope*x)
            x=std::clamp((a.x-slope*(a.y+base))/(1+slope*slope),0.,58.);
        double y=std::clamp(a.y,-base-slope*x,0.);
        V diff=a-V{x,y,z}; double dist=diff.len();
        if(dist>1.e-7) {
            grad=(e*diff.x+n*diff.y+f*diff.z)*(1./dist); return dist;
        }
        dist=a.y; grad=n;
        if(-a.x>dist){dist=-a.x;grad=e*(-1);}
        if(a.x-58>dist){dist=a.x-58;grad=e;}
        double back=(-a.y-base-slope*a.x)/std::sqrt(1+slope*slope);
        if(back>dist){dist=back;grad=(n+e*slope)*(-1./std::sqrt(1+slope*slope));}
        if(std::abs(a.z)-width>dist){dist=std::abs(a.z)-width;grad=f*(a.z>0?1.:-1.);}
        return dist;
    }
};

// Polynomial Hermite interpolation of each rigid jaw's pose, then orthogonalize.
Jaw pose(const V* keys,int frames,int m,int side,double u) {
    const V* a=keys+8*m+4*side;
    const V* prev=a-(m>0?8:0);
    const V* next=a+8+(m+2<frames?8:0);
    double v=1.-u;
    double c1=u*u*(1+2*v), c0=1.-c1;
    double ca=.5*u*v*v,cb=-.5*u*u*v;
    V p[4];
    for(int j=0;j<4;j++) p[j]=a[j]*c0+a[8+j]*c1+(a[8+j]-prev[j])*ca+(next[j]-a[j])*cb;
    p[1]=p[1].unit();p[2]=(p[2]-p[2].proj(p[1])).unit();
    p[3]=(p[3]-p[3].proj(p[1])-p[3].proj(p[2])).unit();
    return {p[0],p[1],p[2],p[3]};
}
} // namespace

extern "C" void run(int frames, int steps, int iters, const double* times, const V* poses,
                    const V* initial,double start_s,const double* par,V* out,double* track) {
    const double L=par[0], ks=par[1], ts=par[2], kb=par[3], tb=par[4], knotbend=par[5];
    const double beadmass=par[6], knotmass=par[7], line=par[8], friction=par[9], nutfriction=par[10];
    const double gripmu=par[11], gripk=par[12], griptau=par[13], width=par[14], extra=par[15];
    const double slidemuf=par[16], place=par[17], beadR=par[18], gravity=9810.;
    const double kr=par[19], cr=par[20], br=par[21];
    Particle p[S]{};
    Stretch stretch[N]{};
    Bend bend[N-1]{};
    Slider sleeve{};
    sleeve.i=(int)start_s; sleeve.u=start_s-sleeve.i;
    Contact contacts[S*10];
    for(int i=0;i<S;i++) {
        int near=std::min(i,N-i);
        bool knot=innerK(i)||outerK(i);
        double rad=knot?kr:(near==0?br:(near==1?.81*kr:cr));
        double mass=knot?knotmass:(near==0?.65*line:line);
        if(i==B){rad=beadR;mass=beadmass;}
        // Frayed material is very soft compared with the central knots.
        double jawrad=near==0 ? .54*br : rad+extra;
        if(i==B) jawrad=rad-.9;
        p[i]={initial[i],{},1./mass,rad,jawrad};
    }
    for(int frame=0;frame<frames;frame++) {
        for(int i=0;i<S;i++) out[frame*S+i]=p[i].x;
        track[frame]=sleeve.i+sleeve.u;
        if(frame==frames-1) break;
        const double h=(times[frame+1]-times[frame])/steps;
        Jaw jaw[2]={pose(poses,frames,frame,0,0),pose(poses,frames,frame,1,0)};
        for(int step=0;step<steps;step++) {
            int nc=0;
            for(int i=0;i<S;i++) {
                auto &a=p[i];
                a.v.z-=gravity*h;
                double gap=a.x.z-a.r;
                if(gap<0.03) {
                    contacts[nc++].init(&a,nullptr,up,{},-gap,h,(i==B?1.25e7:1.0e6),.0018,
                                        i==B?nutfriction:friction);
                }
            }
            for(int side=0;side<2;side++) {
                Jaw obj=jaw[side], next=pose(poses,frames,frame,side,(step+1.)/steps);
                for(int i=0;i<S;i++) {
                    auto &a=p[i];
                    if((a.x-obj.o).sq()>sq(80.))continue;
                    V local=obj.local(a.x), n;
                    if(std::abs(local.z)>width+a.rjaw || local.x < -a.rjaw || local.y>a.rjaw)continue;
                    double dist=obj.sdf(local,n,width);
                    if(dist>=a.rjaw)continue;
                    V surfaceV=(next.point(local)-a.x)*(1./h);
                    // More compliant padding along the thin edges of the blade.
                    // Low friction on the back of the plastic, rubber on the inside.
                    double inside=max(0.,n.dot(obj.n));
                    double mu=.20+(gripmu-.20)*inside;
                    double k=gripk*(1.+.65*(1.-inside));
                    contacts[nc++].init(&a,nullptr,n,surfaceV,a.rjaw-dist,h,k,griptau,mu);
                }
                jaw[side]=next;
            }
            for(int i=0;i<=N;i++) for(int j=i+3;j<=B;j++) {
                if(j==B && std::abs(i-(sleeve.i+sleeve.u))<3.8) continue;
                V d=p[i].x-p[j].x;
                double r=(p[i].r+p[j].r)*.95;
                if(d.sq()<r*r && nc<S*10) contacts[nc++].init(p+i,p+j,d.unit(),{},r-d.len(),h,7.e5,.003,.28);
            }
            for(int i=0;i<N;i++) stretch[i].prepare(p+i,h,L,ks,ts);
            for(int i=0;i<N-1;i++) {
                double stiffness=kb;
                if(innerK(i+1) || outerK(i+1)) stiffness*=knotbend;
                if(i==0 || i==N-2) stiffness*=.45;
                bend[i].prepare(p+i,h,stiffness,tb);
            }
            sleeve.prepare(p,h,inner+place/L,2.e6,.0015,slidemuf);
            for(int iter=0;iter<iters;iter++) {
                if(iter&1) {
                    for(int i=0;i<N;i++) stretch[i].solve(p+i);
                    for(int i=0;i<N-1;i++) bend[i].solve(p+i);
                } else {
                    for(int i=N-1;i>=0;i--) stretch[i].solve(p+i);
                    for(int i=N-2;i>=0;i--) bend[i].solve(p+i);
                }
                sleeve.solve(p);
                for(int i=0;i<nc;i++) contacts[i].solve();
            }
            for(auto &a:p) a.x+=a.v*h;
        }
    }
}
