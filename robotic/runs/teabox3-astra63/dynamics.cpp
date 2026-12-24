// Reduced coordinates: horizontal translation of front foot, heading, forward
// rocking about front foot, rotation of upper compartment about transverse pin.
// Rigid-body mass matrix assembled from the two sets of COM Jacobians. SI units.
#include <algorithm>
#include <cmath>
#include <cstring>
using namespace std;
namespace {
constexpr double G=9.81, rad=3.141592653589793/180;
struct V {
    double x=0,y=0,z=0;
    V operator+(V b) const {return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b) const {return {x-b.x,y-b.y,z-b.z};}
    V operator-() const {return {-x,-y,-z};}
    V operator*(double k) const {return {x*k,y*k,z*k};}
    void operator+=(V b){x+=b.x;y+=b.y;z+=b.z;}
    void operator-=(V b){x-=b.x;y-=b.y;z-=b.z;}
    double dot(V b) const {return x*b.x+y*b.y+z*b.z;}
    V cross(V b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    double norm()const{return sqrt(dot(*this));}
    V unit()const{return *this*(1/max(1e-12,norm()));}
    V limit(double r)const{double s=dot(*this);return s>r*r?*this*(r/sqrt(s)):*this;}
};
constexpr V X{1,0,0},Y{0,1,0},Z{0,0,1};
struct R {
    V x,y,z;
    V at(V v)const{return x*v.x+y*v.y+z*v.z;}
    V local(V v)const{return {x.dot(v),y.dot(v),z.dot(v)};}
    R tilt(double a)const{double c=cos(a),s=sin(a);return {x*c-z*s,y,z*c+x*s};}
};
struct Finger {
    V tip,u,g,s;
    V world(V v)const{return tip+u*v.x+g*v.y+s*v.z;}
    V local(V p)const{V v=p-tip;return {u.dot(v),g.dot(v),s.dot(v)};}
};
using Row=double[5];
struct Coords {
    // q: table x, table y, yaw, cabinet tilt, relative door angle
    Row q={},v={};
    R base,door;
    V foot,pin,vc,w,wd,vpin;
    void update(){
        double a=q[2],c=cos(a),s=sin(a);
        base=R{{c,s,0},{-s,c,0},Z}.tilt(q[3]);door=base.tilt(q[4]);
        foot={q[0],q[1],0};pin=foot+base.at({-.00222,0,.1344});
        vc={v[0],v[1],0};w=Z*v[2]+base.y*v[3];wd=w+base.y*v[4];
        vpin=vc+w.cross(pin-foot);
    }
    V velocity(V p,bool hinge)const{return hinge?vpin+wd.cross(p-pin):vc+w.cross(p-foot);}
    void J(V p,bool hinge,V *j)const{
        j[0]=X;j[1]=Y;j[2]=Z.cross(p-foot);j[3]=base.y.cross(p-foot);j[4]=hinge?base.y.cross(p-pin):V{};
    }
    void force(Row b,V p,V f,bool hinge)const{
        b[0]+=f.x;b[1]+=f.y;V t=(p-foot).cross(f);b[2]+=t.z;b[3]+=t.dot(base.y);
        if(hinge)b[4]+=(p-pin).cross(f).dot(base.y);
    }
    // Contribute J^T M J, gravity and the velocity-dependent bias forces.
    void inertial(Row *A,Row b,bool hinge,V com,double mass,V inertia)const{
        const R& r=hinge?door:base;
        V o=hinge?pin:foot, p=o+r.at(com), om=hinge?wd:w;
        V j[5],l[5]={V{},V{},Z,base.y,hinge?base.y:V{}}; J(p,hinge,j);
        V ar=Z.cross(base.y)*v[2];
        V acc=ar.cross(p-o)*(v[3]+(hinge?v[4]:0))+om.cross(om.cross(p-o));
        if(hinge)acc+=ar.cross(pin-foot)*v[3]+w.cross(w.cross(pin-foot));
        V F=(-Z*G-acc)*mass;
        auto I=[&](V a){V t=r.local(a);return r.at({inertia.x*t.x,inertia.y*t.y,inertia.z*t.z});};
        V torque=-om.cross(I(om))-I(ar*(v[3]+(hinge?v[4]:0)));
        for(int i=0;i<5;i++){
            b[i]+=j[i].dot(F)+l[i].dot(torque);
            V ii=I(l[i]);
            for(int k=0;k<5;k++) A[i][k]+=mass*j[i].dot(j[k])+ii.dot(l[k]);
        }
    }
};
// Spring-slider contact: integrate tangential elastic displacement, project
// the trial shear onto the Coulomb cone. No tangential load when separated.
struct Contact {
    V shear;
    V load(V n,double depth,V rel,double k,double damping,double mu,double dt,double cap=100.){
        if(depth<=0){shear={};return {};}
        double vn=rel.dot(n), fn=clamp(k*depth-vn*damping,0.,cap);
        V vt=rel-n*vn;
        shear-=n*shear.dot(n)+vt*(k*dt);
        shear=shear.limit(fn*mu);
        return n*fn+(shear-vt*(damping*.55)).limit(mu*fn);
    }
};
// Contact/material constants in the same order as physics.py.
enum Parameter {
    LOOP_X, LOOP_DROP, PAD_HALF, LOOP_RADIUS, PAD_LEAD,
    PAD_WIDTH, GRIP_MU, FLARE, GRIP_K, GRIP_D,
    WOOD_RADIUS, WOOD_K, BODY_MASS, BIN_MASS, LOOP_MASS,
    BODY_CG, BIN_CGX, BIN_CGZ, LAX_LENGTH, PULL_K,
    PULL_D, BEND_K, BEND_D, ASYM, TABLE_K,
    TABLE_D, TABLE_MU, CATCH, CATCH_WIDTH, HINGE_D,
    HINGE_MU, ROCK_D, DT, SUPPORT, LOAD_SHIFT,
    OPEN_CATCH, RELAX, RECOVERY, DEFLECT,
};

struct Model {
    const double *p;
    Coords a;
    V cloth,vs; // position and velocity of the free fold of fabric
    Contact jaws[2],feet[4],panel[2][3][2];
    V strapF; double pressure[2]={},yield=0.;
    // Sewn end of the strap, on the door (not on the robot).
    V sewnEnd()const{return a.pin+a.door.at({.00267,0,.0946});}
    V rest()const{return sewnEnd()+a.door.at({p[LOOP_X]*.001,0,-p[LOOP_DROP]*.001});}
    void init(const double *pose){
        a.q[0]=pose[0]*.001;
        a.q[1]=pose[1]*.001;
        a.q[2]=pose[2];
        a.update();
        // Static equilibrium of the elastic fold under its own weight,
        // with no external contact. This avoids a first-frame transient.
        V bias=rest()-sewnEnd()-Z*(p[LOOP_MASS]*G/p[BEND_K]);
        double l=bias.norm(), slack=p[LAX_LENGTH]*.001;
        double eq=l-max(0.,l-slack)*p[PULL_K]/(p[PULL_K]+p[BEND_K]);
        cloth=sewnEnd()+bias.unit()*eq;
    }
    V grip(int fi,const Finger &j,const Finger &prev,double dt){
        // Rounded box pad vs the rolled cloth, expressed in pad coordinates.
        // u increases toward fingertip, g points from fixed to opposing jaw.
        V v=j.local(cloth);
        double side=fi==0?1:-1;
        double slope=p[FLARE]; // slope of each inner face along its length
        double x=clamp(v.x,-.055,p[PAD_LEAD]*.001);
        double center=-side*x*slope;
        V point={x,clamp(v.y-center,-p[PAD_HALF]*.001,p[PAD_HALF]*.001)+center,clamp(v.z,-p[PAD_WIDTH]*.001,p[PAD_WIDTH]*.001)};
        V delta=v-point;
        double dist=delta.norm(), depth=p[LOOP_RADIUS]*.001-dist;
        V n0=delta*(1./max(1e-12,dist));
        if(dist<1e-10){n0={0,-side,0};depth+=max(0.,p[PAD_HALF]*.001+side*(v.y-center));}
        V n=(j.u*n0.x+j.g*n0.y+j.s*n0.z).unit();
        V vjaw=(j.world(point)-prev.world(point))*(1./dt);
        V f=jaws[fi].load(n,depth,vs-vjaw,p[GRIP_K],p[GRIP_D],p[GRIP_MU],dt,20.);
        pressure[fi]=f.dot(n);
        return f;
    }
    void contactWood(int fi,const Finger &j,const Finger &prev,double dt,Row b){
        for(int k=0;k<3;k++){
            V finger=j.tip-j.u*(k*.024), v=(finger-(prev.tip-prev.u*(k*.024)))*(1./dt);
            for(int door=0;door<2;door++){
                R r=door?a.door:a.base;
                V origin=door?a.pin-r.at({-.00222,0,.1344}):a.foot;
                V loc=r.local(finger-origin);
                // Door front panel; lower cabinet, lid and side rails
                V target;
                if(door)target={clamp(loc.x,-.0072,.00045),clamp(loc.y,-.1185,.1185),clamp(loc.z,.12485,.2305)};
                else {
                    target={clamp(loc.x,-.119,0.),clamp(loc.y,-.1288,.1288),clamp(loc.z,0.,.240)};
                    if(fabs(target.y)<.1185 && target.z>.121 && target.z<.233){
                        if(target.z<.175)target.z=.121;else target.z=.233;
                    }
                }
                V delta=loc-target;
                double d=delta.norm(),depth=(p[WOOD_RADIUS]+k*1.25)*.001-d;
                V n=d<1e-10?r.x:r.at(delta)*(1/d);
                V f=panel[fi][k][door].load(n,depth,v-a.velocity(finger,door),p[WOOD_K],2.,.5,dt,12.);
                a.force(b,finger,-f,door);
            }
        }
    }
    void step(const Finger* j,const Finger* prev,double dt){
        Row A[5]={},b={};
        double mb=p[BODY_MASS],md=p[BIN_MASS],ms=p[LOOP_MASS];
        a.inertial(A,b,false,{-p[BODY_CG]*.001,0,.111},mb,V{.012,.0073,.008}*mb);
        a.inertial(A,b,true,{-p[BIN_CGX]*.001,0,p[BIN_CGZ]*.001},md,V{.006,.0025,.006}*md);
        // A lumped flexible textile. It bends easily, but takes increasing
        // tension once pulled taut. Axial and bending damping act internally.
        V anchor=sewnEnd(),d=cloth-anchor, bend=rest()-cloth;
        V dv=vs-a.velocity(cloth,true);
        double len=max(1e-9,d.norm());V n=d*(1/len);
        double ext=len-p[LAX_LENGTH]*.001;
        double tension=max(0.,p[PULL_K]*ext+p[PULL_D]*dv.dot(n)*clamp(ext*400,0.,1.));
        strapF=(n*tension-bend*p[BEND_K]+dv*p[BEND_D]).limit(32.);
        a.force(b,cloth,strapF,true);
        // Equal and opposite reactions, with all coupling to the robot
        // confined to the two collision routines below.
        V fc=-strapF-Z*(ms*G);
        for(int fi=0;fi<2;fi++){
            fc+=grip(fi,j[fi],prev[fi],dt);
            contactWood(fi,j[fi],prev[fi],dt,b);
        }
        // Table friction at the footprint. Pressure shifts toward the leading
        // edge under torque, and only that edge bears load when tipped.
        double wt=(mb+md)*G-strapF.z;
        wt=clamp(wt,1.,(mb+md)*G*2.5);
        double rear=a.q[3]>.00001?0.:clamp(-b[3]/(.115*wt),0.,1.);
        for(int i=0;i<4;i++){
            double sy=i&1?1:-1;
            // Effective support radius and lateral pressure transfer.
            double transfer=strapF.dot(a.base.y)*(cloth.z/(2*p[SUPPORT]*.001*wt));
            double share=(i<2?1-rear:rear)*(.5+sy*clamp(p[ASYM]+p[LOAD_SHIFT]*transfer,-.46,.46));
            V foot=a.foot+a.base.y*(sy*p[SUPPORT]*.001)-a.base.x*(i<2?0.:.115);
            V rel=a.velocity(foot,false);rel.z=0;
            V f=feet[i].load(Z,share*wt/p[TABLE_K],rel,p[TABLE_K],p[TABLE_D],p[TABLE_MU],dt);
            f.z=0;
            a.force(b,foot,f,false);
        }
        // Closed detent and hinge friction. The weight of the rotating
        // compartment provides the over-center effect at large angles.
        double lat=p[CATCH]*max(0.,1-a.q[4]/(rad*p[CATCH_WIDTH]));
        // Spring-loaded catch: an elastic detent can relax by viscous
        // deformation (Maxwell element). Contact pressure in the detent
        // falls with the internal displacement of the catch.
        double range=rad*p[CATCH_WIDTH];
        double extension=clamp(a.q[4]-yield,0.,range);
        yield+=dt*(extension*p[RELAX]-yield*p[RECOVERY]);
        lat*=max(0.,1-yield/range)*clamp(extension/(p[DEFLECT]*rad),0.,1.);
        // Opposite, shallow detent at the open limit.
        double stop=p[OPEN_CATCH]*max(0.,1-(61.1*rad-a.q[4])/(rad*7.));
        b[4]+=stop-lat-p[HINGE_D]*a.v[4]-p[HINGE_MU]*tanh(a.v[4]*65.);
        b[3]-=a.v[3]*p[ROCK_D];
        // Projected Gauss-Seidel for angular end-stop impulses, solving for
        // the coupled generalized velocity increment over this time step.
        Row dvq={};
        double low=-a.q[3]/dt-a.v[3],lowD=-a.q[4]/dt-a.v[4],highD=(61.1*rad-a.q[4])/dt-a.v[4];
        for(int j=0;j<7;j++)for(int i=0;i<5;i++){
            double acc=b[i]*dt;
            for(int k=0;k<5;k++)acc-=A[i][k]*dvq[k];
            dvq[i]+=acc/A[i][i];
            if(i==3)dvq[i]=clamp(dvq[i],low,(90*rad-a.q[3])/dt-a.v[3]);
            if(i==4)dvq[i]=clamp(dvq[i],lowD,highD);
        }
        for(int i=0;i<5;i++){a.v[i]+=dvq[i];a.q[i]+=dt*a.v[i];}
        vs+=fc*(dt/ms);cloth+=vs*dt;
        a.update();
    }
    void write(double* out){
        for(int i=0;i<5;i++)out[i]=a.q[i]*(i<2?1000:1);
        out[5]=cloth.x*1000;out[6]=cloth.y*1000;out[7]=cloth.z*1000;
        out[8]=strapF.x;out[9]=strapF.y;out[10]=strapF.z;
        out[11]=pressure[0];out[12]=pressure[1];
    }
};
void sample(Finger* dst,const double *a,const double *b,double t){
    for(int fi=0;fi<2;fi++){
        V f[4];
        for(int k=0;k<4;k++){
            int i=fi*12+k*3;V v{a[i],a[i+1],a[i+2]},w{b[i],b[i+1],b[i+2]};
            f[k]=v+(w-v)*t;
        }
        V u=f[1].unit(),g=(f[2]-u*u.dot(f[2])).unit();
        dst[fi]={f[0]*.001,u,g,f[3].unit()};
    }
}
}
extern "C" void run(int n,const double *times,const double *robot,const double *start,const double *params,double* result){
    Model m{};m.p=params;m.init(start);m.write(result);
    Finger a[2],b[2];sample(a,robot,robot,0);
    for(int i=1;i<n;i++){
        double interval=times[i]-times[i-1];
        int count=max(1,(int)round(interval/params[DT]));
        double dt=interval/count;
        for(int k=1;k<=count;k++){
            sample(b,robot+24*(i-1),robot+24*i,double(k)/count);
            m.step(b,a,dt);
            a[0]=b[0];a[1]=b[1];
        }
        m.write(result+13*i);
    }
}
