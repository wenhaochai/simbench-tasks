// Small rigid body solver. Dimensions: mm, seconds, mass relative to the red cube.
// g++ -std=c++17 -O3 -fPIC -shared mechanics.cpp -o mechanics.so
#include <cmath>
#include <algorithm>
using std::sqrt; using std::abs; using std::min; using std::max;
namespace {
struct V {
    double x,y,z;
    V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
    V operator-()const{return {-x,-y,-z};}
    V operator*(double q)const{return {x*q,y*q,z*q};}
    double dot(V b)const{return x*b.x+y*b.y+z*b.z;}
    V cross(V b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    double sq()const{return dot(*this);}
    V unit()const{return *this*(1./sqrt(sq()+1.e-40));}
    double operator[](int i)const{return i==0?x:(i==1?y:z);}
    V limit(double r)const{double d=sq();return d>r*r ? *this*(r/sqrt(d)):*this;}
};
struct Frame { V p, axis[3]; };
struct Body:Frame {
    V h,v,w; double im,ii; // inverse mass, inverse inertia (isotropic for a cube)
    V velocity(V r) const{return v+w.cross(r);}
    void push(V r,V j){v=v+j*im; w=w+r.cross(j)*ii;}
    void step(double dt){
        p=p+v*dt;
        // exponential map
        V t=w*dt; double s=t.sq(), a=1-s/6, b=.5-s/24;
        if(s>1e-5){a=std::sin(sqrt(s))/sqrt(s);b=(1-std::cos(sqrt(s)))/s;}
        for(V &e:axis){V y=t.cross(e);e=e+y*a+t.cross(y)*b;}
        axis[0]=axis[0].unit();axis[2]=axis[0].cross(axis[1]).unit();axis[1]=axis[2].cross(axis[0]);
    }
    double support(V n)const{return h.x*abs(n.dot(axis[0]))+h.y*abs(n.dot(axis[1]))+h.z*abs(n.dot(axis[2]));}
};
struct Surface { double stiffness, damping, mu, roll, torsion; };
struct Contact {
    Body *a,*b;
    V n,ra,rb,jt,tau;
    double gamma,goal,normalMass,slideMass,jn,mu,roll,twist,angularMass;
    double invmass(V x)const{return a->im+b->im+a->ii*ra.cross(x).sq()+b->ii*rb.cross(x).sq();}
    void make(Body &A,Body &B,V p,V N,double depth,const Surface &m,double dt,double scale){
        a=&A;b=&B;ra=p-a->p;rb=p-b->p;n=N;
        jn=0;jt=tau={};mu=m.mu;roll=m.roll;twist=m.torsion;
        double K=dt*m.stiffness+m.damping;
        gamma=1.0/(dt*K*scale);
        goal=depth*m.stiffness/K;
        normalMass=1.0/(invmass(n)+gamma);
        slideMass=1.0/(a->im+b->im+a->ii*ra.sq()+b->ii*rb.sq());
        angularMass=1.0/(a->ii+b->ii);
    }
    void iterate(){
        V v=a->velocity(ra)-b->velocity(rb);
        double J=max(0.,jn+(goal-n.dot(v)-gamma*jn)*normalMass);
        if(J==0 && jn==0)return;
        V f=n*(J-jn); jn=J; a->push(ra,f);b->push(rb,-f);
        // Coulomb stick/slip: project the accumulated tangent impulse on the friction disk.
        v=a->velocity(ra)-b->velocity(rb);
        V t=(jt-(v-n*n.dot(v))*slideMass).limit(mu*J);
        a->push(ra,t-jt); b->push(rb,jt-t);jt=t;
        if(roll>0 || twist>0){
            // Finite contact patches can also resist rolling and spin, proportional to pressure.
            V T=tau-(a->w-b->w)*angularMass;
            V s=n*n.dot(T); T=s.limit(J*twist)+(T-s).limit(J*roll);
            a->w=a->w+(T-tau)*a->ii; b->w=b->w-(T-tau)*b->ii;tau=T;
        }
    }
};
struct Manifold {
    Contact c[256];int count; double dt;
    void add(Body &a,Body &b,V p,V n,double d,const Surface &m,double scale=1){
        if(d>0 && count<256)c[count++].make(a,b,p,n,d,m,dt,scale);
    }
    void ground(Body &a,Body &floor,const Surface &m){
        if(a.p.z>1.733*a.h.x)return;
        for(int i=0;i<8;i++){
            V p=a.p;for(int j=0;j<3;j++)p=p+a.axis[j]*((i&(1<<j))?a.h[j]:-a.h[j]);
            if(p.z<0) add(a,floor,p,{0,0,1},-p.z,m);
        }
    }
    // The pads have rounded edges. Approximate each by a grid of overlapping
    // spherical caps; each cap exerts pressure on the nearest part of the box.
    void rounded(Body &a,Body &b,const Surface &m){
        V r=b.p-a.p;
        if(r.sq()>2.*(a.h.sq()+b.h.sq()))return;
        double radius=b.h.x;
        V u=(b.axis[1]*(b.h.y-radius)), v=(b.axis[2]*(b.h.z-radius));
        constexpr int N=4;
        for(int i=0;i<N;i++)for(int j=0;j<N;j++){
            V p=b.p+u*(-1.+(2.*i)/(N-1))+v*(-1.+(2.*j)/(N-1));
            V delta=p-a.p, d={}; double gap=-1e8;V closest={};
            for(int k=0;k<3;k++){
                double x=a.axis[k].dot(delta);
                double h=abs(x)-a.h[k];V out=x<0?-a.axis[k]:a.axis[k];
                if(h>gap){gap=h;closest=out;}
                if(h>0)d=d+out*h;
            }
            double dist=d.sq();
            if(dist>=radius*radius) continue;
            dist=dist>0?sqrt(dist):gap;
            V n=dist>0?d*(-1./dist):-closest;
            add(a,b,p+n*(.5*(radius+dist)),n,radius-dist,m,4./(N*N));
        }
    }
    // Clip a convex polygon to one plane of a reference face.
    static int clip(const V* in,int k,V* out,V axis,V origin,double h){
        if(k==0)return 0;
        V p=in[k-1];double a=(p-origin).dot(axis)-h;int l=0;
        for(int j=0;j<k;j++){
            V q=in[j];double b=(q-origin).dot(axis)-h;
            if((a>0)!=(b>0))out[l++]=p+(q-p)*(a/(a-b));
            if(b<=0)out[l++]=q;
            p=q;a=b;
        }
        return l;
    }
    static V edge(Body &a,V direction,int i){
        V p=a.p;for(int j=0;j<3;j++)if(i!=j)p=p+a.axis[j]*(a.axis[j].dot(direction)>0?a.h[j]:-a.h[j]);
        return p;
    }
    void boxes(Body &a,Body &b,const Surface &m){
        V d=a.p-b.p;
        if(d.sq()>2.*(a.h.sq()+b.h.sq()))return;
        double depth=1e9; V n={}; int id=-1;
        // 15 separating axes. Prefer face manifolds to nearly equivalent edge contacts.
        for(int i=0;i<15;i++){
            V e;
            if(i<3)e=b.axis[i];
            else if(i<6)e=a.axis[i-3];
            else { e=a.axis[(i-6)/3].cross(b.axis[(i-6)%3]);if(e.sq()<1e-9)continue;e=e.unit(); }
            double proj=d.dot(e); double overlap=a.support(e)+b.support(e)-abs(proj);
            if(overlap<=0)return;
            if(overlap+(i>=6?.04:0)<depth){n=proj>=0?e:-e;depth=overlap;id=i;}
        }
        if(id>=6){
            int i=(id-6)/3,j=(id-6)%3;
            V A=edge(a,-n,i), B=edge(b,n,j), u=a.axis[i],v=b.axis[j];
            double s=u.dot(v),r=(B-A).dot(u),t=(B-A).dot(v);
            double f=std::clamp((r-s*t)/(1-s*s),-a.h[i],a.h[i]);
            double g=std::clamp(s*f-t,-b.h[j],b.h[j]);
            add(a,b,(A+u*f+B+v*g)*.5,n,depth,m,1);
            return;
        }
        Body &ref=id<3?b:a, &inc=id<3?a:b;V N=id<3?n:-n;
        int i=id%3,j=0;
        for(int k=1;k<3;k++)if(abs(N.dot(inc.axis[k]))>abs(N.dot(inc.axis[j])))j=k;
        V mid=inc.p+inc.axis[j]*(inc.axis[j].dot(N)>0?-inc.h[j]:inc.h[j]);
        V u=inc.axis[(j+1)%3]*inc.h[(j+1)%3],v=inc.axis[(j+2)%3]*inc.h[(j+2)%3];
        V p[16]={mid-u-v,mid-u+v,mid+u+v,mid+u-v},q[16]; int k=4;
        for(j=0;j<3;j++)if(j!=i){
            k=clip(p,k,q,ref.axis[j],ref.p,ref.h[j]);
            k=clip(q,k,p,-ref.axis[j],ref.p,ref.h[j]);
        }
        for(j=0;j<k;j++){
            double dep=ref.h[i]-(p[j]-ref.p).dot(N);
            if(dep>0)add(a,b,p[j]+N*(dep*.5),n,dep,m,1);
        }
    }
};
}
// The only prescribed motion belongs to the arm. Both blocks have free 6D state.
extern "C" void integrate(int frames,int steps,double dt,int nbody,int nlinks,
                    const Frame* start,const double* size,const Frame* arm,const V* halfsize,
                    const double* par,double* out){
    Surface table={par[0],par[1],par[2],par[3],par[4]};
    Surface pad={par[5],par[6],par[7],par[8],par[9]};
    Surface blocks={par[0],par[1],.36,.1,.2};
    int iters=(int)par[10];
    Body cube[2]={},robot[32]={},floor={};
    for(int i=0;i<nbody;i++){
        Body &b=cube[i];static_cast<Frame&>(b)=start[i];double s=size[i];
        b.h=V{1,1,1}*(.5*s);b.im=i==0?1.:par[11];b.ii=b.im*6/(s*s*par[12]);
    }
    Manifold M;M.dt=dt;
    for(int t=0;t<frames;t++){
        for(int i=0;i<nbody;i++){
            Body &b=cube[i];
            for(V x:{b.p,b.axis[0],b.axis[1],b.axis[2],b.v,b.w}){
                *out++=x.x;*out++=x.y;*out++=x.z;
            }
        }
        if(t==frames-1)break;
        for(int s=0;s<steps;s++,arm+=nlinks){
            M.count=0;
            for(int j=0;j<nlinks;j++){
                Body &r=robot[j];static_cast<Frame&>(r)=arm[j];r.h=halfsize[j];
                const Frame &end=arm[nlinks+j];r.v=(end.p-r.p)*(1./dt);
                V spin={};for(int k=0;k<3;k++)spin=spin+r.axis[k].cross(end.axis[k]);
                r.w=spin*(.5/dt);
            }
            for(int i=0;i<nbody;i++){
                Body &b=cube[i]; b.v.z-=9810*dt;
                M.ground(b,floor,table);
                for(int j=0;j<2;j++) M.rounded(b,robot[j],pad);
                for(int j=2;j<nlinks;j++) M.boxes(b,robot[j],pad);
            }
            if(nbody==2)M.boxes(cube[0],cube[1],blocks);
            for(int it=0;it<iters;it++)for(int j=0;j<M.count;j++)M.c[j].iterate();
            for(int i=0;i<nbody;i++)cube[i].step(dt);
        }
    }
}
