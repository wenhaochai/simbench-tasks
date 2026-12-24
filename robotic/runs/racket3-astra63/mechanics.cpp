// Two rigid bodies; compliant normal contacts with tangential friction.
// Units kg, m, s. The only kinematic geometry in the integrator is the
// moving pads of the hands. Coordinates are in the robot base frame.
#include <cmath>
#include <algorithm>
#include <vector>
using std::min;
using std::max;
constexpr double pi=3.141592653589793;
struct V {
    double x,y,z;
    V operator+(V b) const {return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b) const {return {x-b.x,y-b.y,z-b.z};}
    V operator-() const {return {-x,-y,-z};}
    V operator*(double b) const {return {x*b,y*b,z*b};}
    V operator/(double b) const {return (*this)*(1./b);}
    V &operator+=(V b){return *this=*this+b;}
    double dot(V b) const {return x*b.x+y*b.y+z*b.z;}
    V cross(V b) const {return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    V mult(V b) const {return {x*b.x,y*b.y,z*b.z};}
    double len2() const {return dot(*this);}
    double len() const {return sqrt(len2());}
    V norm() const {return (*this)/max(1e-12,len());}
    V limited(double l) const {return len2()>l*l?norm()*l:*this;}
    void write(double *out) const {out[0]=x;out[1]=y;out[2]=z;}
};
static const V up={0,0,1}, zero={0,0,0};
struct Axes {
    V a,b,c;
    V operator*(V u) const {return a*u.x+b*u.y+c*u.z;}
    V local(V u) const {return {a.dot(u),b.dot(u),c.dot(u)};}
    void step(V wdt){
        V x=a+wdt.cross(a+wdt.cross(a)*.5),y=b+wdt.cross(b+wdt.cross(b)*.5);
        a=x.norm();c=a.cross(y).norm();b=c.cross(a);
    }
};
constexpr Axes I={{1,0,0},{0,1,0},{0,0,1}};
struct Rigid {
    V p,v,w,L,F,T; Axes R;
    double m; V inertia;
    V vel(V x) const {return v+w.cross(x-p);}
    void force(V x,V f){ F+=f; T+=(x-p).cross(f); }
    void torque(V t){T+=t;}
    void reset(){F=up*(-9.81*m);T=zero;}
    void integrate(double h){
        v+=F*(h/m); p+=v*h;
        L+=T*h;
        w=R*(R.local(L).mult({1/inertia.x,1/inertia.y,1/inertia.z}));
        R.step(w*h);
    }
};
struct Mat { double k,d,mu,dtan,kt; };
struct Bristle { V disp; };
// local contact patch deformation is retained while touching, never a
// constraint on a body pose. Sliding projects traction onto the Coulomb disk.
static double contact(Rigid &a,Rigid *b,V x,V n,double overlap,V drive,
                      Mat mat, double h,Bristle *e=nullptr, double rolling=0){
    if(overlap<=0){if(e)e->disp=zero;return 0;}
    V rel=a.vel(x)-(b?b->vel(x):drive);
    double vn=rel.dot(n);
    V vt=rel-n*vn;
    double fn=max(0.,mat.k*overlap-mat.d*vn);
    V tr=vt*(-mat.dtan);
    if(e){
        e->disp+=vt*h; e->disp+=n*(-n.dot(e->disp));
        e->disp=e->disp.limited(fn*mat.mu/max(.01,mat.kt));
        tr+=e->disp*(-mat.kt);
    }
    V f=n*fn+tr.limited(mat.mu*fn);
    a.force(x,f);if(b)b->force(x,-f);
    if(rolling>0){
        V dw=a.w-(b?b->w:zero);
        V trq=dw*(-rolling*fn/(1.+dw.len()));
        a.torque(trq);if(b)b->torque(-trq);
    }
    return fn;
}
struct Pad { V p; double r; };
struct Params {
    double mr,mb, gripK,gripD,gripMu,gripT,gripS,
           ballK,ballD,ballMu,ballT,ballS,ballRoll,
           netK,netD,netMu,netT,netRoll,rimK,rimD,rimMu,
           tableMu,tableK,tableD, floorMu, floorRoll,
           netZ,sag,ringR,rail,ballR,shaft,com,handle0,handle1,edge,
           indexNet,indexRing,indexFriction,halfWidth,bevel,contour;
};
struct Scene {
    Params cfg; Rigid rac,ball;
    V floorPt[24];
    // racket local Y points down the shaft, away from center of hoop.
    V head() const {return rac.p-rac.R.b*cfg.com;}
    V local(V x) const {return rac.R.local(x-head());}
    V handle(V x) const {
        return head()+rac.R.b*max(cfg.handle0,min(cfg.handle1,(x-head()).dot(rac.R.b)));
    }
    // Rounded rectangular foam grip, with flared ends for slip resistance.
    // Return vector from the pad center to the closest point of its core.
    V grip_nearest(V p) const {
        V q=local(p);
        double w=cfg.halfWidth, rad=cfg.bevel;
        double yh=(cfg.handle0+cfg.handle1)*.5;
        double a=q.y-yh;
        double l=(cfg.handle1-cfg.handle0)*.5;
        double b=max(-l,min(l,a));
        double shape=cfg.contour;
        double h=cfg.shaft + shape*(b/l)*(b/l);
        double dx=max(rad-w,min(w-rad,q.x))-q.x;
        double dz=max(rad-h,min(h-rad,q.z))-q.z;
        double dy=b-a;
        // On the flared portion the closest surface has an axial normal
        if(fabs(a)<l)dy=fabs(dz)*2*shape*b/(l*l);
        return rac.R*V{dx,dy,dz};
    }
    void setup(const double *init){
        const auto &a=cfg;
        rac.m=a.mr; rac.inertia=V{.014,.0045,.018}*a.mr;
        ball.m=a.mb; ball.inertia=V{1,1,1}*(.48*a.mb*a.ballR*a.ballR);
        ball.p={init[0],init[1],init[2]}; ball.R=I;
        double yaw=init[6];rac.R={{cos(yaw),sin(yaw),0},{-sin(yaw),cos(yaw),0},up};
        rac.p=V{init[3],init[4],init[5]}+rac.R.b*a.com;
        for(int j=0;j<24;j++)floorPt[j]=V{cos(j*pi/12),sin(j*pi/12),0}*a.ringR;
    }
    bool onTable(V x) const {return x.y<cfg.edge && x.y>-.27 && x.x>.35 && x.x<1.05;}
    void table(double h){
        const Params &a=cfg;
        if(onTable(ball.p))contact(ball,nullptr,ball.p-up*a.ballR,up,a.ballR-ball.p.z,zero,
                   {540,1.9,a.floorMu,3.4,0},h,nullptr,a.floorRoll);
        V q=head();
        auto foot=[&](V x,double r){
            if(x.z<r && onTable(x))contact(rac,nullptr,x-up*r,up,r-x.z,zero,
                       {a.tableK,a.tableD,a.tableMu,13,0},h);
        };
        if(q.z<a.ringR+a.rail)for(V p:floorPt)foot(q+rac.R*p,a.rail);
        for(int j=0;j<4;j++)foot(q+rac.R.b*(a.handle0+j*(a.handle1-a.handle0)/3),a.shaft);
    }
    // The strings are homogenized to a slightly concave elastic bed. The
    // raised plastic surround is a true torus, with a continuous normal.
    double bed(V p,double r,V drive,Rigid *body,double h,double stiffness) {
        const Params &a=cfg; V q=local(p);
        if(fabs(q.z)>r+.03)return 0;
        double rho=sqrt(q.x*q.x+q.y*q.y),result=0;
        if(rho>a.ringR+a.rail+r)return 0;
        V t=(rac.R.a*q.x+rac.R.b*q.y)/max(1e-10,rho);
        auto apply=[&](V n,double overlap,Mat mat,double roll){
            if(overlap<=0)return;
            V point=p-n*(r-.5*overlap);
            if(body) result+=contact(*body,&rac,point,n,overlap,zero,mat,h,nullptr,roll);
            else if(stiffness>0){
                Mat padMat{mat.k*stiffness,mat.d*stiffness,a.indexFriction,2,0};
                result+=contact(rac,nullptr,point,-n,overlap,drive,padMat,h);
            }
        };
        if(rho<a.ringR){
            double sag=a.sag/(a.ringR*a.ringR);
            double z=q.z-a.netZ+sag*(a.ringR*a.ringR-rho*rho);
            V n=(rac.R.c-t*(2*sag*rho)).norm();
            apply(z>=0?n:-n,r-std::abs(z),{a.netK,a.netD,a.netMu,a.netT,0},a.netRoll);
        }
        V diff=t*(rho-a.ringR)+rac.R.c*q.z;
        if(!body)stiffness=a.indexRing;
        if(diff.len2()<(a.rail+r)*(a.rail+r))
            apply(diff.norm(),r+a.rail-diff.len(),{a.rimK,a.rimD,a.rimMu,a.netT,0},a.netRoll);
        return result;
    }
    void save(double *out){
        ball.p.write(out);head().write(out+3);rac.R.a.write(out+6);rac.R.b.write(out+9);rac.R.c.write(out+12);
        ball.v.write(out+15);ball.w.write(out+18);rac.v.write(out+21);rac.w.write(out+24);
    }
};
static V get(const Pad *s,int stride,int n,int j){return s[n*stride+j].p;}
extern "C" void simulate(int frames,int steps,int nl,int nr,const double *times,const double *init,
                          const Params *settings, const Pad *pads,double *out){
    Scene scene{}; scene.cfg=*settings;scene.setup(init);
    const Params &a=scene.cfg;
    int count=nl+nr;
    std::vector<Bristle> hand(count),grip(count);
    std::vector<V> tangents(count*frames);
    for(int i=0;i<frames;i++)for(int j=0;j<count;j++){
        int i0=max(0,i-1),i1=min(frames-1,i+1);
        tangents[i*count+j]=(get(pads,count,i1,j)-get(pads,count,i0,j))*.5;
    }
    Rigid &ball=scene.ball,&rac=scene.rac;
    scene.save(out);
    for(int f=0;f+1<frames;f++){
        double T=times[f+1]-times[f],h=T/steps;
        double sum[5]={};
        for(int s=0;s<steps;s++){
            double t=double(s)/steps,b=t*t,phi=b*(3-2*t),df=6*t*(1-t);
            ball.reset();rac.reset();
            scene.table(h);
            sum[2]+=scene.bed(ball.p,a.ballR,zero,&ball,h,1);
            V rail=scene.handle(ball.p),db=ball.p-rail;
            if(db.len2()<(a.ballR+a.shaft)*(a.ballR+a.shaft))
                contact(ball,&rac,ball.p-db.norm()*a.ballR,db.norm(),a.ballR+a.shaft-db.len(),zero,
                        {a.rimK,a.rimD,a.rimMu,a.netT,0},h,nullptr,a.netRoll);
            for(int j=0;j<count;j++){
                int idx=f*count+j;
                V p0=pads[idx].p,dp=pads[idx+count].p-p0, m0=tangents[idx],m1=tangents[idx+count];
                V p=p0+dp*phi+m0*(t*(1-t)*(1-t))+m1*(b*(t-1));
                V vel=(dp*df+m0*((1-t)*(1-3*t))+m1*(t*(3*t-2)))/T;
                double r=pads[idx].r;
                V u=ball.p-p;
                double dr=a.ballR+r;
                if(u.len2()<dr*dr){
                    V n=u.norm();double ov=dr-u.len();
                    sum[1]+=contact(ball,nullptr,ball.p-n*(a.ballR-.5*ov),n,ov,vel,
                        {a.ballK,a.ballD,a.ballMu,a.ballT,a.ballS},h,&hand[j],a.ballRoll);
                } else hand[j].disp=zero;
                // power grip contact with padded shaft
                V dif=scene.grip_nearest(p);
                double contactR=a.bevel+r;
                if(dif.len2()<contactR*contactR){
                    V n=dif.norm();double ov=contactR-dif.len();
                    sum[0]+=contact(rac,nullptr,p+n*(r-.5*ov),n,ov,vel,
                        {a.gripK,a.gripD,a.gripMu,a.gripT,a.gripS},h,&grip[j]);
                } else grip[j].disp=zero;
                if(j>=nl && (a.indexNet+a.indexRing)>0)
                    sum[3]+=scene.bed(p,r,vel,nullptr,h,a.indexNet);
            }
            rac.integrate(h);ball.integrate(h);
        }
        out+=32;scene.save(out);for(int j=0;j<5;j++)out[27+j]=sum[j]/steps;
    }
}
