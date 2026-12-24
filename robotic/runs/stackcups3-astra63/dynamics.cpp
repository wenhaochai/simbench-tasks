// Rigid-body dynamics for thin, tapered drinking cups. Millimetres, seconds;
// one unit of mass = one cup. The robot has prescribed motion (infinite inertia).
// No grip state. Finger contact is distributed and compliant; the only shear
// forces, including at a stationary contact patch, are Coulomb friction.
#include <cmath>
#include <algorithm>
#include <cstring>
using std::sqrt;
using std::max;
using std::min;

namespace {
struct V {
    double x,y,z;
    V operator+(V b) const {return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b) const {return {x-b.x,y-b.y,z-b.z};}
    V operator-() const {return {-x,-y,-z};}
    V operator*(double d) const {return {d*x,d*y,d*z};}
    V& operator+=(V b){x+=b.x;y+=b.y;z+=b.z;return *this;}
    V& operator-=(V b){x-=b.x;y-=b.y;z-=b.z;return *this;}
    double dot(V b) const {return x*b.x+y*b.y+z*b.z;}
    double sq() const {return dot(*this);}
    V unit()const{return (*this)*(1/sqrt(sq()+1e-30));}
    V cross(V b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    void write(double* p) const {p[0]=x;p[1]=y;p[2]=z;}
};
static const V Z={0,0,1};
V readvec(const double* p){return {p[0],p[1],p[2]};}
struct Parameters {
    double table,height,lip,rTop,com;
    double tip,x0,halfwidth,padR,separationScale,center,skin;
    double fingerK,fingerC,mu,muFloor,muCup,iters;
    double It,Iz,lipsize,backMu,stressLimit;
    double backX,backY,backK;
};
struct Body {
    V p,v,w,axis,e1; // COM, velocities, local z and x axes
    double invT,invZ;
    V invI(V L)const{return L*invT+axis*((invZ-invT)*axis.dot(L));}
    void advance(double dt){
        p+=v*dt;
        // Integrate an axisymmetric top, conserving world angular momentum.
        V L=w*(1/invT)+axis*((1/invZ-1/invT)*axis.dot(w));
        V da=w*dt;
        auto turn=[&](V r){V u=da.cross(r);return r+u+da.cross(u)*.5;};
        axis=turn(axis).unit();e1=turn(e1);e1=(e1-axis*axis.dot(e1)).unit();w=invI(L);
    }
};
struct Hand {
    V p,x,y,z;
    double opening;
    Hand(const double* a):p(readvec(a)),x(readvec(a+3)),y(readvec(a+6)),z(readvec(a+9)),opening(a[12]){}
};

// Contact using a normal impulse and a two-dimensional (round) friction cone.
// The optional soft term integrates a spring and dashpot by backward Euler.
struct Contact {
    Body *a,*b;
    V ra,rb,n,vel;
    V nA,nB;
    double friction,bias,gamma,mn,mt,normal;
    V shear;
    void setup(Body& A,Body* B,V pt,V N,V velocity,double mu,double target,double soft){
        a=&A;b=B;ra=pt-A.p;vel=velocity;n=N;friction=mu;bias=target;gamma=soft;
        nA=A.invI(ra.cross(n));
        double k=1+n.dot(nA.cross(ra)), scale=1+ra.sq()*A.invT;
        if(b){rb=pt-b->p;nB=b->invI(rb.cross(n)); k+=1+n.dot(nB.cross(rb));scale+=1+rb.sq()*b->invT;}
        mn=1/(k+soft);mt=.96/scale;normal=0;shear={};
    }
    inline void solve(){
        V v=a->v+a->w.cross(ra)-vel;
        if(b) v-=b->v+b->w.cross(rb);
        double change=(bias-n.dot(v)-gamma*normal)*mn;
        if(change<=-normal){if(!normal) return;change=-normal;}
        normal+=change;
        V impulse=n*change;
        a->v+=impulse;a->w+=nA*change;
        if(b){b->v-=impulse;b->w-=nB*change;}
        v=a->v+a->w.cross(ra)-vel;
        if(b) v-=b->v+b->w.cross(rb);
        V s=shear-(v-n*n.dot(v))*mt;
        double limit=friction*normal;
        if(s.sq()>limit*limit)s=s*(limit/sqrt(s.sq()));
        V ds=s-shear;shear=s;
        a->v+=ds;a->w+=a->invI(ra.cross(ds));
        if(b){b->v-=ds;b->w-=b->invI(rb.cross(ds));}
    }
};
constexpr int N=48;
struct World {
    Parameters p;
    double dt,invdt,taper,cost;
    V ring[N];
    Body cups[3];
    Contact cons[900];
    int nc;
    double load[3][2];
    World(const Parameters& param,double delta,const double* xy):p(param),dt(delta),invdt(1/delta){
        taper=(p.lip-1.5-p.rTop)/p.height;cost=1/sqrt(1+taper*taper);
        for(int j=0;j<N;j++){double a=j*6.283185307179586/N;ring[j]={std::cos(a),std::sin(a),0};}
        for(int i=0;i<3;i++){
            cups[i]={{xy[2*i],xy[2*i+1],p.table+p.com},{},{},Z,{1,0,0},1/p.It,1/p.Iz};
            load[i][0]=load[i][1]=0;
        }
    }
    void solid(Body& a,Body* b,V pt,V n,double d,double mu){
        if(nc<900)cons[nc++].setup(a,b,pt,n,{},mu,-d*invdt*(d<0?.24:1.),0.);
    }
    // The rim and the smaller closed end are the support features of a cup.
    void ground(Body& b){
        V e2=b.axis.cross(b.e1);
        for(int end=0;end<2;end++){
            V c=b.p+b.axis*((end?p.height:0)-p.com);
            double r=end?p.rTop:p.lip-.7;
            if(c.z-r*sqrt(max(0.,1-b.axis.z*b.axis.z))>p.table+2) continue;
            // Normals on the planar contact patch. Start with equal support
            // pressure, rather than solving the rim in a preferred direction.
            // This initial impulse is included in the normal multiplier and
            // can be removed in full by the solver (e.g. during lift-off).
            int begin=nc;
            for(int j=0;j<N;j+=4){
                V s=c+(b.e1*ring[j].x+e2*ring[j].y)*r;
                if(s.z<p.table+2)solid(b,nullptr,s,Z,s.z-p.table,p.muFloor);
            }
            if(nc>begin){
                double lambda=max(0.,-b.v.z)/(nc-begin);
                for(int k=begin;k<nc;k++){
                    auto& q=cons[k];q.normal=lambda;
                    b.v+=q.n*lambda;b.w+=q.nA*lambda;
                }
            }
        }
    }
    // Signed distance from a point to the tapered side / upper disk. The
    // top corner is rounded in the exterior distance. Normal points out.
    inline double wall(V axis,double rho,double h,V radial,V &n) const {
        double vertical=h-p.height;
        double side=(rho-p.rTop+vertical*taper)*cost;
        if(rho>p.rTop && vertical>taper*(rho-p.rTop)){
            V d=radial*(1-p.rTop/rho)+axis*vertical;
            double l=sqrt(d.sq());n=d*(1/max(1.e-10,l));return l;
        }
        if(vertical>side){n=axis;return vertical;}
        n=radial*(cost/max(1.e-10,rho))+axis*(cost*taper);return side;
    }
    // A rolled bottom edge and samples along the sidewall against the
    // other cup. The open bottom isn't a supporting face.
    void pair(Body& a,Body& b){
        V e2=a.axis.cross(a.e1), bz=b.axis, b0=b.p-bz*p.com;
        const double rr=p.lipsize;
        V gap=a.p-b.p;
        double h0=gap.dot(bz), par=a.axis.dot(bz);
        double st=sqrt(max(0.,1-par*par));
        if(std::abs(h0)>p.height+st*p.lip+5)return;
        for(int k=0;k<=4;k++){
            double h=k==0?rr:(p.height-.6)*k*.25;
            double rad=k==0?rr:.6;
            double r=k==0?p.lip-rr:p.rTop+taper*(p.height-h)-rad;
            V center=a.p+a.axis*(h-p.com)-b0;
            double z=center.dot(bz);
            if(z+st*r < -rad-1 || z-st*r > p.height+rad+1)continue;
            if((center-bz*z).sq()>std::pow(r+p.lip+rad+1.25,2))continue;
            if(k>0 && par>.99 && (z<2 || z>p.height+3))continue;
            int stride=k==0?1:2;
            for(int j=0;j<N;j+=stride){
                V u=center+(a.e1*ring[j].x+e2*ring[j].y)*r;
                double H=u.dot(bz);if(H>p.height+rad+1 || H< -rad-1)continue;
                V radial=u-bz*H;
                if(radial.sq()>(p.lip+rad+1.2)*(p.lip+rad+1.2))continue;
                double rho=sqrt(radial.sq()+1.e-20);
                V n;double dist;
                if(H<rr*2.2){
                    V d=radial*(1-(p.lip-rr)/rho)+bz*(H-rr);
                    double l=sqrt(d.sq()+1e-18);dist=l-rr; n=d*(1/l);
                }else{
                    if(k!=0 && rho<p.rTop-3 && H<p.height-3)continue;
                    dist=wall(bz,rho,H,radial,n);
                }
                dist-=rad;
                if(dist<1. && dist>-9.)solid(a,&b,b0+u-n*rad,n,dist,p.muCup);
            }
        }
    }
    // Quadrature on the gripper. Each sample is a spring normal to the
    // contacted surface, with no tensile forces. Use a saturating elastic
    // response to approximate buckling of a thin plastic wall. The contact
    // normal is the gradient of the exterior gap, not a jaw axis.
    void sample(Body& b,V origin,V c,double rad,V ref,V vbase,V omega,
                V padNormal,double Kscale){
        V u=c-origin;
        double H=u.dot(b.axis);
        if(H>p.height+rad || H< -rad)return;
        V radial=u-b.axis*H;
        if(radial.sq()>(p.lip+rad)*(p.lip+rad))return;
        double rho=sqrt(radial.sq()+1e-18);
        V normal;
        double d=wall(b.axis,rho,H,radial,normal)-rad;
        if(d>=0)return;
        V point=c-normal*(rad+.5*d);
        V v=vbase+omega.cross(point-ref);
        double strength=Kscale/(1-d/p.stressLimit);
        double K=p.fingerK*strength,C=p.fingerC*sqrt(strength);
        double mu=normal.dot(padNormal)>0?p.mu:p.backMu;
        double ddl=dt*K+C;
        if(nc<900)cons[nc++].setup(b,nullptr,point,-normal,v,mu,-K*d/ddl,invdt/ddl);
    }
    void finger(Body& b,const Hand& h,const Hand& next,V omega,int side){
        const double rad=p.padR;
        const double gap=max(0.,.5*h.opening*p.separationScale-p.skin);
        const double gap1=max(0.,.5*next.opening*p.separationScale-p.skin);
        const double y=p.center+side*(gap+rad);
        V base=h.p+h.y*y+h.x*p.x0;
        V origin=b.p-b.axis*p.com;
        if((base+h.z*(p.tip-34)-b.p).sq()>129*129)return;
        V vbase=(next.p-h.p+next.y*(y+side*(gap1-gap))-h.y*y)*invdt;
        V ref=h.p+h.y*y;
        for(int k=0;k<14;k++){
            double z=p.tip-rad-k*4.;
            V line=base+h.z*z;
            double elev=(line-origin).dot(b.axis);
            if(elev-(p.halfwidth-rad)*std::abs(b.axis.dot(h.x))>p.height+rad)continue;
            for(int j=-2;j<=2;j++){
                double x=.5*j*(p.halfwidth-rad);
                sample(b,origin,line+h.x*x,rad,ref,vbase,omega,h.y*side,1.);
            }
        }
        // Curved backs and the wider cast roots. These can brush a second
        // cup when approaching the table or opening the gripper.
        constexpr double r=3.5;
        for(int k=0;k<=10;k++){
            double z=64+5.5*k;
            double width=7.+p.backY*std::pow(max(0.,(131-z)/64.),1.7);
            double s=max(0.,min(1.,(121-z)/26.));
            double xf=p.x0+p.halfwidth+(p.backX-p.x0-p.halfwidth)*s;
            V line=ref+h.z*z+h.y*(side*(width-r-rad));
            if((line-origin).dot(b.axis)-20.>p.height+r)continue;
            for(int j=0;j<=5;j++){
                double x=xf-r-(xf-2*r+17.)*j/5.;
                sample(b,origin,line+h.x*x,r,ref,vbase,omega,{},p.backK);
            }
        }
    }
    void palm(Body& b,const Hand& h,const Hand& next,V omega){
        V d=h.p+h.z*48.-b.p;
        if(d.sq()>159.*159. || std::abs(d.dot(h.z))>91.)return;
        V origin=b.p-b.axis*p.com;
        V vel=(next.p-h.p)*invdt;
        for(int j=-6;j<=6;j++){
            V line=h.p+h.y*(p.center+12.*j)+h.z*48.;
            for(int k=-1;k<=1;k++)
                sample(b,origin,line+h.x*(10.*k-3.),8.,h.p,vel,omega,{},2.);
        }
    }
    void step(const Hand& h,const Hand& next){
        nc=0;
        int ranges[7];
        for(int i=0;i<3;i++){
            Body& b=cups[i];
            b.v.z-=9810*dt;
            ground(b);
            for(int j=0;j<i;j++){
                Body& a=cups[j];
                if((b.p-a.p).sq()<145*145){pair(a,b);pair(b,a);}
            }
        }
        V omega=(h.x.cross(next.x)+h.y.cross(next.y)+h.z.cross(next.z))*(.5*invdt);
        for(auto& b:cups)palm(b,h,next,omega);
        ranges[0]=nc;
        for(int i=0;i<6;i++){
            finger(cups[i/2],h,next,omega,(i%2)*2-1);ranges[i+1]=nc;
        }
        for(int j=0;j<int(p.iters);j++){
            if((j&1)==0){for(int k=0;k<nc;k++)cons[k].solve();}
            else {for(int k=nc-1;k>=0;k--)cons[k].solve();}
        }
        for(int i=0;i<6;i++){
            double total=0;for(int j=ranges[i];j<ranges[i+1];j++)total+=cons[j].normal;
            load[i/2][i%2]=total*invdt/9810;
        }
        for(auto& b:cups)b.advance(dt);
    }
    void output(double *out){
        for(int i=0;i<3;i++,out+=14){
            auto& b=cups[i];
            (b.p-b.axis*p.com).write(out);b.axis.write(out+3);
            b.v.write(out+6);b.w.write(out+9);out[12]=load[i][0];out[13]=load[i][1];
        }
    }
};
}
extern "C" void simulate(int frames,int nsub,double dt,const double *hands,const double* init,const double* params,double* out){
    Parameters p;
    static_assert(sizeof(p)==26*sizeof(double));
    std::memcpy(&p,params,sizeof(p));
    World world(p,dt,init);
    world.output(out);
    for(int i=1;i<frames;i++){
        for(int j=0;j<nsub;j++,hands+=13)world.step(Hand(hands),Hand(hands+13));
        world.output(out+42*i);
    }
}
