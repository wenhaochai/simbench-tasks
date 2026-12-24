// Rope = XPBD Cosserat rod (particles + segment frames). The robot only enters through
// kinematic finger capsules; the rope moves through gravity, rod constraints, contact and friction.
#include <cmath>
#include <algorithm>
#include <cstring>
struct V{double x,y,z;};
static inline V operator+(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
static inline V operator-(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
static inline V operator*(V a,double s){return {a.x*s,a.y*s,a.z*s};}
static inline double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static inline V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
static inline double nrm(V a){return std::sqrt(dot(a,a));}
struct Q{double w,x,y,z;};
static inline Q mul(Q a,Q b){return {a.w*b.w-a.x*b.x-a.y*b.y-a.z*b.z,a.w*b.x+a.x*b.w+a.y*b.z-a.z*b.y,
 a.w*b.y-a.x*b.z+a.y*b.w+a.z*b.x,a.w*b.z+a.x*b.y-a.y*b.x+a.z*b.w};}
static inline Q conj(Q a){return {a.w,-a.x,-a.y,-a.z};}
static inline Q add(Q a,Q b,double s){return {a.w+b.w*s,a.x+b.x*s,a.y+b.y*s,a.z+b.z*s};}
static inline Q unit(Q a){double n=1/std::sqrt(a.w*a.w+a.x*a.x+a.y*a.y+a.z*a.z);return {a.w*n,a.x*n,a.y*n,a.z*n};}
static inline V d3(Q q){return {2*(q.x*q.z+q.w*q.y),2*(q.y*q.z-q.w*q.x),q.w*q.w-q.x*q.x-q.y*q.y+q.z*q.z};}
static double segseg(V p1,V q1,V p2,V q2,double&s,double&t){
  V d1=q1-p1,d2=q2-p2,r=p1-p2; double a=dot(d1,d1),e=dot(d2,d2),f=dot(d2,r),c=dot(d1,r),b=dot(d1,d2),den=a*e-b*b;
  s=den>1e-14?std::clamp((b*f-c*e)/den,0.,1.):0.; t=(b*s+f)/e;
  if(t<0){t=0;s=std::clamp(-c/a,0.,1.);} else if(t>1){t=1;s=std::clamp((b-c)/a,0.,1.);}
  return nrm(p1+d1*s-p2-d2*t);
}
// P: 0 dt,1 iters,2 kbend,3 ktwist,4 mu_table,5 mu_finger,6 damping,7 contact softness,8 finger radius,
//    9 torsional friction,10 static/kinetic ratio,11 bend damping
// tool per frame: capsules (end a, end b): 2 fingers x 2 pad edges, then the gripper body = 30 numbers
extern "C" int simulate(int n,const double*x0,const double*q0,const double*rad,const double*invm,const double*rest,
   int nf,const double*tf,const double*tool,const double*P,double body_r,double*out){
  const int M=256; if(n>M) return 1;
  V x[M],xp[M],v[M],w[M]; Q q[M],qp[M]; V om[M];
  for(int i=0;i<n;i++){x[i]={x0[3*i],x0[3*i+1],x0[3*i+2]};v[i]={0,0,0};}
  for(int i=0;i<n-1;i++){q[i]={q0[4*i],q0[4*i+1],q0[4*i+2],q0[4*i+3]};om[i]={0,0,0};}
  double l=nrm(x[1]-x[0]);
  double len[M]; for(int i=0;i<n-1;i++)len[i]=nrm(x[i+1]-x[i]);
  double dt=P[0]; int nit=(int)P[1]; double kb=P[2],kt=P[3],mug=P[4],muf=P[5],damp=P[6],soft=P[7],rf=P[8],tors=P[9],srat=P[10],bdamp=P[11];
  memcpy(out,x,sizeof(V)*n);
  double t=tf[0]; int fr=0; (void)l;
  V cur[10],prv[10];
  auto toolAt=[&](double time,V*o){
    while(fr<nf-2 && time>tf[fr+1])fr++;
    double a=std::clamp((time-tf[fr])/(tf[fr+1]-tf[fr]),0.,1.);
    for(int k=0;k<10;k++){const double*p=tool+30*fr+3*k,*r=tool+30*(fr+1)+3*k;
      o[k]={p[0]+a*(r[0]-p[0]),p[1]+a*(r[1]-p[1]),p[2]+a*(r[2]-p[2])};}
  };
  toolAt(t,cur);
  for(int f=1;f<nf;f++){
    int ns=std::max(1,(int)std::ceil((tf[f]-tf[f-1])/dt)); double h=(tf[f]-tf[f-1])/ns;
    for(int s=0;s<ns;s++){
      t=tf[f-1]+h*(s+1); memcpy(prv,cur,sizeof(cur)); toolAt(t,cur);
      for(int i=0;i<n;i++){xp[i]=x[i]; v[i].z-=9.81*h; x[i]=x[i]+v[i]*h;}
      for(int i=0;i<n-1;i++){qp[i]=q[i]; Q o={0,om[i].x,om[i].y,om[i].z}; q[i]=unit(add(q[i],mul(o,q[i]),0.5*h));}
      double squeeze[2][M]={{0}};   // how deep each finger presses on each segment
      // finger motion (rotation of the hand about its axis, for torsional friction)
      V ha=(prv[0]+prv[2])*.5-(prv[1]+prv[3])*.5, hb=(cur[0]+cur[2])*.5-(cur[1]+cur[3])*.5;
      V n0=prv[2]-prv[0], n1=cur[2]-cur[0]; ha=ha*(1/nrm(ha)); hb=hb*(1/nrm(hb)); n0=n0*(1/nrm(n0)); n1=n1*(1/nrm(n1));
      V m0=cross(ha,n0),m1=cross(hb,n1);
      V rot=(cross(ha,hb)+cross(n0,n1)+cross(m0,m1))*.5;
      for(int it=0;it<nit;it++){
        for(int k=0;k<n-1;k++){ int i=(it&1)?n-2-k:k;
          double L=len[i],wa=invm[i],wb=invm[i+1],wq=(invm[i]+invm[i+1])*.5/(L*L)*0.25;
          V C=(x[i+1]-x[i])*(1/L)-d3(q[i]);
          V g=C*(1/((wa+wb)/L+4*wq*L+1e-12));
          x[i]=x[i]+g*wa; x[i+1]=x[i+1]-g*wb;
          Q e3b={0,0,0,-1}; Q gq={0,g.x,g.y,g.z};
          q[i]=unit(add(q[i],mul(mul(gq,q[i]),e3b),2*wq*L));
        }
        for(int k=0;k<n-2;k++){ int i=(it&1)?n-3-k:k;
          Q d=mul(conj(q[i]),q[i+1]); const double*r=rest+4*i; double sg=(d.w*r[0]+d.x*r[1]+d.y*r[2]+d.z*r[3])<0?-1:1;
          Q om0={0,(d.x-sg*r[1]),(d.y-sg*r[2]),(d.z-sg*r[3])};
          om0.x*=kb;om0.y*=kb;om0.z*=kt;
          Q a=q[i],b=q[i+1];
          q[i]=unit(add(a,mul(b,om0),0.5)); q[i+1]=unit(add(b,mul(a,om0),-0.5));
        }
        // fingers and gripper body
        for(int c=0;c<5;c++){
          V A=cur[2*c],B=cur[2*c+1],Ap=prv[2*c],Bp=prv[2*c+1]; double R=c<4?rf:body_r, sf=c<4?soft:1.0;
          V lo={std::min(A.x,B.x),std::min(A.y,B.y),std::min(A.z,B.z)},hi={std::max(A.x,B.x),std::max(A.y,B.y),std::max(A.z,B.z)};
          for(int i=0;i<n-1;i++){
            double m=R+0.02; if(x[i].x<lo.x-m||x[i].x>hi.x+m||x[i].y<lo.y-m||x[i].y>hi.y+m||x[i].z<lo.z-m||x[i].z>hi.z+m)continue;
            double s_,t_; double d=segseg(x[i],x[i+1],A,B,s_,t_);
            double rr=rad[i]*(1-s_)+rad[i+1]*s_, pen=rr+R-d; if(pen<=0||d<1e-9)continue;
            V pc=x[i]*(1-s_)+x[i+1]*s_, fc=A*(1-t_)+B*t_; V nn=(pc-fc)*(1/d);
            double wa=invm[i]*(1-s_),wb=invm[i+1]*s_, den=wa*(1-s_)+wb*s_; if(den<=0)continue;
            V dp=nn*(pen*sf);
            V rel=(pc-(xp[i]*(1-s_)+xp[i+1]*s_))-(fc-(Ap*(1-t_)+Bp*t_));
            V tg=rel-nn*dot(rel,nn); double tl=nrm(tg), lim=muf*pen*sf;
            if(tl>1e-12){ double k_= tl<=lim*srat?1.0:std::min(1.0,lim/tl); dp=dp-tg*k_; }
            x[i]=x[i]+dp*(wa/den); x[i+1]=x[i+1]+dp*(wb/den);
            if(c<4)squeeze[c&1][i]=std::max(squeeze[c&1][i],pen);
          }
        }
        // table
        for(int i=0;i<n;i++){ double pen=rad[i]-x[i].z; if(pen>0){ x[i].z=rad[i];
            double dx=x[i].x-xp[i].x,dy=x[i].y-xp[i].y,tl=std::sqrt(dx*dx+dy*dy),lim=mug*pen;
            if(tl>1e-12){ double k_= tl<=lim*srat?1.0:std::min(1.0,lim/tl); x[i].x-=dx*k_; x[i].y-=dy*k_; } } }
        // self contact
        if(it==nit-1) for(int i=0;i<n;i++)for(int j=i+3;j<n;j++){ V d=x[i]-x[j]; double R=(rad[i]+rad[j])*.9; double d2=dot(d,d);
            if(d2<R*R&&d2>1e-12){double dd=std::sqrt(d2); V c=d*((R-dd)/dd/(invm[i]+invm[j])); x[i]=x[i]+c*invm[i]; x[j]=x[j]-c*invm[j];}}
      }
      // torsional friction: only for a segment pinched between both fingers, only twist about its own axis,
      // and never more than a Coulomb limit that grows with the squeeze
      for(int i=0;i<n-1;i++){ double pinch=std::min(squeeze[0][i],squeeze[1][i]); if(pinch<=0)continue;
        Q o={0,rot.x,rot.y,rot.z}; Q with_hand=unit(add(qp[i],mul(o,qp[i]),.5));
        Q d=mul(with_hand,conj(q[i])); if(d.w<0) d={-d.w,-d.x,-d.y,-d.z};
        V t_=d3(q[i]); double slip=2*std::atan2(d.x*t_.x+d.y*t_.y+d.z*t_.z,d.w);
        double lim=muf*pinch/rad[i], a_=std::clamp(slip*tors,-lim,lim), s_=std::sin(a_/2);
        q[i]=unit(mul({std::cos(a_/2),t_.x*s_,t_.y*s_,t_.z*s_},q[i])); }
      double df=std::exp(-damp*h);
      for(int i=0;i<n;i++){v[i]=(x[i]-xp[i])*(df/h); double sp=nrm(v[i]); if(sp>2)v[i]=v[i]*(2/sp); if(!(sp<1e9)||!(nrm(x[i])<10)) return 2;}
      for(int i=0;i<n-1;i++){Q d=mul(q[i],conj(qp[i])); double sg=d.w<0?-1:1; om[i]={d.x*2*sg/h*df,d.y*2*sg/h*df,d.z*2*sg/h*df};}
      // internal damping
      for(int i=0;i<n;i++)w[i]=v[i];
      for(int i=1;i<n-1;i++)v[i]=w[i]+((w[i-1]+w[i+1])*.5-w[i])*bdamp;
    }
    memcpy(out+3*n*f,x,sizeof(V)*n);
  }
  return 0;
}
// z-buffered triangles in pixel coords (u,v,depth), flat colour
extern "C" void raster(int nt,const double*tri,const int*col,int W,int H,float*z,unsigned char*img,int*id){
  for(int k=0;k<nt;k++){const double*p=tri+9*k;
    double x0=p[0],y0=p[1],x1=p[3],y1=p[4],x2=p[6],y2=p[7];
    double area=(x1-x0)*(y2-y0)-(x2-x0)*(y1-y0); if(std::fabs(area)<1e-9)continue;
    int ax=std::max(0,(int)std::floor(std::min({x0,x1,x2}))),bx=std::min(W-1,(int)std::ceil(std::max({x0,x1,x2})));
    int ay=std::max(0,(int)std::floor(std::min({y0,y1,y2}))),by=std::min(H-1,(int)std::ceil(std::max({y0,y1,y2})));
    for(int y=ay;y<=by;y++)for(int x=ax;x<=bx;x++){
      double w0=((x1-x)*(y2-y)-(x2-x)*(y1-y))/area,w1=((x2-x)*(y0-y)-(x0-x)*(y2-y))/area,w2=1-w0-w1;
      if(w0<-1e-9||w1<-1e-9||w2<-1e-9)continue;
      double d=1/(w0/p[2]+w1/p[5]+w2/p[8]); int i=y*W+x;
      if(d<z[i]){z[i]=(float)d; if(img){img[3*i]=col[3*k];img[3*i+1]=col[3*k+1];img[3*i+2]=col[3*k+2];} if(id)id[i]=col[3*k+3*0];}
    }
  }
}
