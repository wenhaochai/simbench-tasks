// Single free body, unilateral compliant contact. Lengths in mm, seconds,
// forces and inertias divided by the foam mass. No external dependencies.
#include <cmath>
#include <algorithm>
using namespace std;
namespace {
struct V {
    double x,y,z;
    V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
    V operator*(double f)const{return {x*f,y*f,z*f};}
    V mul(V b)const{return {x*b.x,y*b.y,z*b.z};}
    double dot(V b)const{return x*b.x+y*b.y+z*b.z;}
    V cross(V b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    double norm2()const{return dot(*this);}
    V unit()const{return *this*(1./sqrt(norm2()+1e-40));}
    V ab()const{return {abs(x),abs(y),abs(z)};}
    V positive()const{return {max(0.,x),max(0.,y),max(0.,z)};}
    V sgn(V b)const{return {copysign(x,b.x),copysign(y,b.y),copysign(z,b.z)};}
};
struct M { // columns
    V a,b,c;
    V operator*(V x)const{return a*x.x+b*x.y+c*x.z;}
    V loc(V x)const{return {a.dot(x),b.dot(x),c.dot(x)};}
    M operator*(const M& m)const{return {*this*m.a,*this*m.b,*this*m.c};}
    void step(V w){ // rotation vector in global frame
        const double t=w.norm2();
        V ca=w.cross(a),cb=w.cross(b);
        double f=1-t*(1./6-t/120),g=.5-t*(1./24-t/720);
        a=a+ca*f+w.cross(ca)*g; b=b+cb*f+w.cross(cb)*g;
        a=a.unit(); c=a.cross(b).unit(); b=c.cross(a);
    }
};
struct Pose {V t; M r;};
struct Probe {V p; double rad,weight;};
struct Par {
    V half,com,inertia;
    double kFloor,dFloor,frFloor,kHand,dHand,frHand,frOther,stiffT,dampT;
    double rounding,falloff;
    V offL,offR;
    double gainL,gainR;
    double yieldDepth, normalMemory, padZ, notch, sideSoft, frictionY, floorY;
};
struct Friction {
    V shear,normal0;
    V force(V normal,V relVel,double dep,double dt,double k,double d,double mu,const Par& par,bool floor=false){
        double vn=normal.dot(relVel);
        V vt=relVel-normal*vn;
        // No tensile traction. Fade viscosity on first/last touch.
        double beta=min(dep*par.falloff,1.0);
        // Yielding indentation against the narrow pads, linear support
        // against the broad wooden surface. The local shear spring stores
        // elastic strain, slipping when the Coulomb limit is reached.
        double compression=floor ? dep : dep/sqrt(1.+dep*dep/(par.yieldDepth*par.yieldDepth));
        double fn=max(0.,k*compression-d*vn*beta);
        normal0=normal;
        shear=shear-normal*shear.dot(normal)-vt*(dt*k*par.stiffT);
        double lim=fn*mu;
        double t=shear.norm2(); if(t>lim*lim)shear=shear*(lim/sqrt(t));
        V ft=shear-vt*(beta*d*par.dampT);
        double scale=floor ? par.floorY : par.frictionY;
        double u=ft.x*ft.x+ft.z*ft.z+ft.y*ft.y/(scale*scale); if(u>lim*lim)ft=ft*(lim/sqrt(u));
        return normal*fn+ft;
    }
};
// Signed distance to a rounded box and its outward normal.
inline double sd(V r,V half,V &n){
    V d=r.ab()-half; V e=d.positive(); double s=e.norm2();
    if(s>1.e-18){double h=sqrt(s);n=e.sgn(r)*(1./h);return h;}
    if(d.x>d.z && d.x>d.y){n={copysign(1.,r.x),0.,0.};return d.x;}
    if(d.y>d.z){n={0.,copysign(1.,r.y),0.};return d.y;}
    n={0.,0.,copysign(1.,r.z)};return d.z;
}
struct Body {
    V cm,vel,L; M A;
    Friction ground[8],touch[2][40];
};
}
extern "C" void simulate(int n,const double* times,const Pose* palms,const double* gaps,const Pose* start,const Par* par,const Probe* probes,int m,double timestep,Pose* out,double* log){
    if(m>40 || m<1 || n<1)return;
    const Par &p=*par;
    Body obj={}; obj.A=start->r; obj.cm=start->t+obj.A*p.com;
    V &x=obj.cm,&vel=obj.vel,&L=obj.L; M &A=obj.A;
    V inv={1/p.inertia.x,1/p.inertia.y,1/p.inertia.z};
    V corners[8];
    V r={p.rounding,p.rounding,p.rounding},hw=p.half-r;
    for(int i=0;i<8;i++)corners[i]=V{(i&1)?hw.x:-hw.x,(i&2)?hw.y:-hw.y,(i&4)?hw.z:-hw.z}-p.com;
    out[0]=*start;
    for(int frame=1;frame<n;frame++){
        double duration=max(times[frame]-times[frame-1],1e-6);
        int steps=max(1,(int)ceil(duration/timestep-1e-6));double h=duration/steps;
        V pc[2][40],pv[2][40];
        for(int j=0;j<2;j++)for(int i=0;i<m;i++){
            auto coord=[&](int f){const Pose &T=palms[2*f+j]; V s=probes[i].p; if(j && i<=1)s.z+=p.padZ;
                if(i<6) s.y+=copysign(.5*gaps[2*f+j],s.y);
                return T.r*s+T.t+(j==0?p.offL:p.offR);};
            pc[j][i]=coord(frame-1);pv[j][i]=(coord(frame)-pc[j][i])*(1./duration);
        }
        V action[3]={}; double maxDep[3]={};
        for(int q=0;q<steps;q++){
            V omega=A*inv.mul(A.loc(L));
            V f={0,0,-9810},moment={};
            // Corner patches of the support surface. The floor is z=0.
            for(int i=0;i<8;i++){
                V b=A*corners[i]; b.z-=p.rounding;
                double dep=-x.z-b.z;
                if(dep<=0){obj.ground[i]={};continue;}
                V u=vel+omega.cross(b);
                V F=obj.ground[i].force({0,0,1},u,dep,h,p.kFloor,p.dFloor,p.frFloor,p,true);
                f=f+F;moment=moment+b.cross(F);
                action[2]=action[2]+F;maxDep[2]=max(maxDep[2],dep);
            }
            // Rubber/foam contact patches under the robot. Friction coordinates
            // rotate with the foam. Stick is limited by local normal force.
            for(int j=0;j<2;j++){
                V df={},dm={};
                for(int i=0;i<m;i++){
                    Friction &fr=obj.touch[j][i]; const Probe &pr=probes[i];
                    V world=pc[j][i]+pv[j][i]*(q*h);
                    V l=A.loc(world-x)+p.com;
                    V da=l.ab()-p.half;
                    if(max(da.x,max(da.y,da.z))>=pr.rad){fr={};continue;}
                    V normal; double s=sd(l,hw,normal)-p.rounding;
                    if(s>=pr.rad){fr={};continue;}
                    // Shallow cut through each raised rim, down to the web.
                    if(p.notch>0 && abs(l.y)<p.notch+pr.rad && l.z>-17-pr.rad && abs(l.x)>110){
                        V n; V v={0,abs(l.y)-p.notch,-17-l.z};
                        double ds=sd(v+V{0,500,500},V{500,500,500},n);
                        if(-ds>s){s=-ds;normal={0,-copysign(n.y,l.y),n.z};}
                    }
                    // When a pad deeply indents the foam, estimate the normal
                    // on the relaxed side of the indentation. This prevents the
                    // nearest face flipping abruptly near an edge. The force is
                    // still compressive, and clears immediately on separation.
                    if(p.normalMemory>0 && fr.normal0.norm2()>.1 && s<pr.rad){
                        V proxyPt=l-fr.normal0*min(43.,(pr.rad-s)*p.normalMemory);
                        V previous;
                        sd(proxyPt,hw,previous);
                        if(previous.dot(fr.normal0)<-.25) {
                            normal=previous;
                        }
                    }
                    double dep=pr.rad-s;
                    if(dep<=0){fr={};continue;}
                    // At the centre of the compressed layer.
                    V b=A*(l-p.com-normal*(s+.5*dep));
                    V u=A.loc(vel+omega.cross(b)-pv[j][i]);
                    double k=pr.weight*(j?p.gainR:p.gainL);
                    k*=1.-p.sideSoft*abs(normal.x);
                    V F=A*fr.force(normal*(-1.),u,dep,h,k*p.kHand,k*p.dHand,j?p.frOther:p.frHand,p);
                    df=df+F;dm=dm+b.cross(F); maxDep[j]=max(maxDep[j],dep);
                }
                f=f+df; moment=moment+dm;action[j]=action[j]+df;
            }
            // Symplectic Euler. L is angular momentum in the lab frame.
            vel=vel+f*h; L=L+moment*h;
            x=x+vel*h;
            omega=A*inv.mul(A.loc(L)); A.step(omega*h);
        }
        out[frame]={x-A*p.com,A};
        if(log){for(int j=0;j<3;j++){
            V u=action[j]*(1./(9810*steps)); double *a=log+frame*12+4*j;
            a[0]=u.x;a[1]=u.y;a[2]=u.z;a[3]=maxDep[j];
        }}
    }
}
