// Position-based (XPBD-style) rope simulator: particle chain, contact and Coulomb friction with
// a table and with kinematic robot capsules. The robot acts on the rope only through contact.
#include <cmath>
#include <cstdlib>
struct V{double x,y,z;};
static inline V operator+(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
static inline V operator-(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
static inline V operator*(double s,V a){return {s*a.x,s*a.y,s*a.z};}
static inline double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static inline double cl(double v){return v<0?0:(v>1?1:v);}
// closest parameters of segments p1q1 and p2q2
static void closest(V p1,V q1,V p2,V q2,double&s,double&t){
  V d1=q1-p1,d2=q2-p2,r=p1-p2; double a=dot(d1,d1),e=dot(d2,d2),f=dot(d2,r),c=dot(d1,r),b=dot(d1,d2),den=a*e-b*b;
  s=den>1e-18?cl((b*f-c*e)/den):0.5; t=(b*s+f)/(e+1e-18);
  if(t<0){t=0;s=cl(-c/(a+1e-18));} else if(t>1){t=1;s=cl((b-c)/(a+1e-18));}
}
// removes tangential slip d (relative motion in this substep) within the friction cone
static inline V friction(V d,V n,double pen,double mu){
  V tg=d-dot(d,n)*n; double l=std::sqrt(dot(tg,tg)); if(l<1e-12) return {0,0,0};
  double k=mu*pen/l; if(k>1)k=1; return (-k)*tg;
}
extern "C" void simulate(int N,double*X0,const double*rad,const double*invm,const double*rest,
  int nsteps,double dt,int ncap,const double*caps /*nsteps,ncap,6*/,const double*crad /*ncap,2*/,
  double ztab,double mu_t,double mu_f,double bend,double damp,double soft,int iters,int every,double*out){
  V*x=(V*)X0; V*xp=(V*)std::malloc(sizeof(V)*N); V*v=(V*)std::calloc(N,sizeof(V));
  int no=0;
  for(int i=0;i<N;i++) out[no*N*3+i*3]=x[i].x,out[no*N*3+i*3+1]=x[i].y,out[no*N*3+i*3+2]=x[i].z; no++;
  double keep=std::exp(-damp*dt);
  for(int s=1;s<nsteps;s++){
    const V*c=(const V*)caps+(size_t)s*ncap*2, *cp=(const V*)caps+(size_t)(s-1)*ncap*2;
    for(int i=0;i<N;i++){ xp[i]=x[i]; v[i]=keep*v[i]; v[i].z-=9.81*dt; x[i]=x[i]+dt*v[i]; }
    for(int it=0;it<iters;it++){
      // bending: resists curvature (momentum conserving second difference)
      for(int i=0;i+2<N;i++){
        V C=x[i]-2.0*x[i+1]+x[i+2]; double w=invm[i]+4*invm[i+1]+invm[i+2]; V l=(-bend/w)*C;
        x[i]=x[i]+invm[i]*l; x[i+1]=x[i+1]-(2*invm[i+1])*l; x[i+2]=x[i+2]+invm[i+2]*l;
      }
      // stretch, swept both ways
      for(int pass=0;pass<2;pass++) for(int k=0;k<N-1;k++){
        int i=pass?N-2-k:k; V d=x[i+1]-x[i]; double l=std::sqrt(dot(d,d)); if(l<1e-12) continue;
        double C=(l-rest[i])/(l*(invm[i]+invm[i+1]));
        x[i]=x[i]+(C*invm[i])*d; x[i+1]=x[i+1]-(C*invm[i+1])*d;
      }
      // self contact
      for(int i=0;i<N;i++) for(int j=i+4;j<N;j++){
        V d=x[j]-x[i]; double m=rad[i]+rad[j], q=dot(d,d); if(q>=m*m||q<1e-14) continue;
        double l=std::sqrt(q),C=0.5*(l-m)/(l*(invm[i]+invm[j]));
        x[i]=x[i]+(C*invm[i])*d; x[j]=x[j]-(C*invm[j])*d;
      }
      // robot: rope segments against finger / gripper capsules
      for(int k=0;k<ncap;k++){
        V a=c[2*k],b=c[2*k+1],ap=cp[2*k],bp=cp[2*k+1]; double ra=crad[2*k],rb=crad[2*k+1],rm=ra>rb?ra:rb;
        V mid=0.5*(a+b); V h=0.5*(b-a); double reach=std::sqrt(dot(h,h))+rm+0.03;
        for(int i=0;i<N-1;i++){
          V e=x[i]-mid; if(dot(e,e)>reach*reach) continue;
          double u,t; closest(x[i],x[i+1],a,b,u,t);
          V p=(1-u)*x[i]+u*x[i+1], q=(1-t)*a+t*b, d=p-q; double l=std::sqrt(dot(d,d));
          double m=(1-u)*rad[i]+u*rad[i+1]+(1-t)*ra+t*rb; if(l>=m||l<1e-9) continue;
          V n=(1.0/l)*d; double pen=(m-l)*soft;
          double w0=1-u,w1=u,den=w0*w0*invm[i]+w1*w1*invm[i+1];
          V mv=q-((1-t)*ap+t*bp);
          V pv=(1-u)*xp[i]+u*xp[i+1];
          V corr=pen*n; V pn=p+corr;
          corr=corr+friction(pn-pv-mv,n,pen,mu_f);
          x[i]=x[i]+(w0*invm[i]/den)*corr; x[i+1]=x[i+1]+(w1*invm[i+1]/den)*corr;
        }
      }
      // table
      for(int i=0;i<N;i++){
        double pen=ztab+rad[i]-x[i].z; if(pen<=0) continue;
        x[i].z+=pen; V n={0,0,1}; x[i]=x[i]+friction(x[i]-xp[i],n,pen,mu_t);
      }
    }
    for(int i=0;i<N;i++){
      v[i]=(1.0/dt)*(x[i]-xp[i]);
      double sp=std::sqrt(dot(v[i],v[i])); if(sp>2.0) v[i]=(2.0/sp)*v[i];
    }
    if(s%every==0){ for(int i=0;i<N;i++) out[no*N*3+i*3]=x[i].x,out[no*N*3+i*3+1]=x[i].y,out[no*N*3+i*3+2]=x[i].z; no++; }
  }
  std::free(xp); std::free(v);
}
