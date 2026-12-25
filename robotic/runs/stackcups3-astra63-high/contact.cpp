// Compliant rigid-body dynamics. Length mm, time s, mass in units of one cup.
#include "vector.h"
struct Pose {V p;Axes R;};
struct Hand:Pose {double opening;};
struct Params {
 double floorZ,H,lip,top,com,transverse,axial,
 padX,padY,padZ,padHalf,padDepth,inset,padK,padMu,padShear,padDamping,curve,
 floorK,floorMu,plasticK,plasticMu;
};
struct Cup:Pose {
 V v,w,F,T,L;
 V speed(V a) const {return v+w.cross(a-p);}
 void force(V a,V f){F=F+f;T=T+(a-p).cross(f);}
 void step(double dt,const Params &m){
  v=v+F*dt; p=p+v*dt;
  L=L+T*dt;
  w=L/m.transverse+R.z*(R.z.dot(L)*(1./m.axial-1./m.transverse));
  R.rotate(w*dt);
  F={0,0,-9810};T={};
 }
};
// Tangential elastic displacement in the contact patch. Coulomb yield
// truncates the spring during sliding. Unloaded contacts have no memory.
struct Patch {
 V shear;
 V traction(V n,double depth,V rate,double dt,double K,double mu,double kt,double damping){
  double vn=rate.dot(n);
  double f=K*max(0.,min(depth,7.)-damping*vn);
  V slip=rate-n*vn;
  shear=shear-n*n.dot(shear)+slip*dt;
  double bound=mu*f/(kt*K);
  if(shear.norm2()>bound*bound)shear=shear.unit()*bound;
  V t=shear*(kt*K)+slip*(K*damping*.7);
  if(t.norm2()>mu*mu*f*f)t=t.unit()*(mu*f);
  return n*f-t;
 }
};
constexpr int around=40,levels=5,N=around*levels;
constexpr int nx=8,nz=12,ny=2,P=nx*ny*nz;
struct Sample{V a; double radius;};
struct Sim {
 Params m;
 Cup cups[3];
 Sample shell[N];
 Patch feet[3][N],pair[3][3][N],rubber[3][2][P];
 double slope,sinv;
 Sim(Params par):m(par){
  slope=(m.lip-2.2-m.top)/m.H;sinv=1/sqrt(1+slope*slope);
  for(int i=0;i<N;i++){
   double angle=i*6.283185307179586/around;int l=i/around;
   double r=l==0?1.7:1.1, z=l==0?r:l==levels-1?m.H-r:m.H*l/(levels-1);
   double a=(l==0?m.lip:m.top+(m.H-z)*slope)-r;
   shell[i]={{a*cos(angle),a*sin(angle),z-m.com},r};
  }
 }
 // Sphere sample vs truncated cone with rolled rim. Returns outward normal.
 double overlap(const Cup& c,V x,double r,V& n){
  V a=x-c.p; double h=a.dot(c.R.z),z=h+m.com;
  if(z < -r || z>m.H+r)return 0;
  V side=a-c.R.z*h;double d2=side.norm2();
  if(d2>(m.lip+r)*(m.lip+r))return 0;
  double d=sqrt(d2+1.e-14);
  double ds=(d-m.top-(m.H-z)*slope)*sinv,cap=z-m.H,base=-z;
  double sd=max(max(ds,cap),base);
  if(z<6 && d>m.lip-6){
   double dr=d-(m.lip-1.7),dz=z-1.7,len=sqrt(dr*dr+dz*dz+1e-15);
   if(len-1.7 < sd && len<1.7+r){n=(side*(dr/d)+c.R.z*dz)/len;return 1.7+r-len;}
  }
  if(sd>=r)return 0;
  // Round off the cap/side corner at the scale of one sample.
  if(z>m.H-7 && ds > -6 && cap > -6){
   double x=max(0.,d-m.top+1.5),y=max(0.,cap+1.5);
   if(x+y>0.){
    double len=sqrt(x*x+y*y);
    n=(side*(x/d)+c.R.z*y)/len;
    return max(0.,r+1.5-len);
   }
  }
  if(sd==ds)n=(side/d+c.R.z*slope)*sinv;
  else n=sd==cap?c.R.z:-c.R.z;
  return r-sd;
 }
 void surface(int i,double dt){
  Cup& c=cups[i];
  bool nearby[3];for(int j=0;j<3;j++)nearby[j]=j!=i && (c.p-cups[j].p).norm2()<168*168;
  for(int k=0;k<N;k++){
   Sample s=shell[k]; V x=c.p+c.R.global(s.a);
   double depth=m.floorZ+s.radius-x.z;Patch& pt=feet[i][k];
   if(depth>0){
    V a=x-V{0,0,s.radius};
    c.force(a,pt.traction({0,0,1},depth,c.speed(a),dt,m.floorK,m.floorMu,.8,.003));
   }else pt.shear={};
   for(int j=0;j<3;j++)if(nearby[j]){
    Cup& b=cups[j];Patch& contact=pair[i][j][k];V n;
    double dep=overlap(b,x,s.radius,n);
    if(dep>0){V a=x-n*(s.radius-.5*dep);
     V force=contact.traction(n,dep,c.speed(a)-b.speed(a),dt,m.plasticK,m.plasticMu,.75,.0025);
     c.force(a,force);b.force(a,-force);
    }else contact.shear={};
   }
  }
 }
 void fingers(const Hand &h,const Hand &next,int sign,double dt){
  // Lining projects into the measured jaw opening, up to the center plane.
  double gap=max(0.,h.opening*.5-m.inset);
  double nextGap=max(0.,next.opening*.5-m.inset);
  V o{m.padX,m.padY+sign*(gap+3),m.padZ-m.padDepth*.5};
  V center=h.p+h.R.global(o);
  for(int i=0;i<3;i++){
   Cup& c=cups[i];V rel=c.R.local(center-c.p);
   if(rel.x*rel.x+rel.y*rel.y>8200 || fabs(rel.z)>100)continue;
   Patch *patch=rubber[i][sign>0];
   for(int iz=0;iz<nz;iz++)for(int iy=0;iy<ny;iy++)for(int ix=0;ix<nx;ix++,patch++){
    const double radius=1.6;
    V offset{o.x+(2.*ix/(nx-1)-1)*(m.padHalf-radius),o.y+sign*(iy?1.4:-1.4),m.padZ-radius-iz*(m.padDepth-2*radius)/(nz-1)};
    double t=std::clamp((m.padZ-radius-offset.z)/46.,0.,1.);
    if(iy)offset.y+=sign*(m.curve*t*t+m.inset);
    V x=h.p+h.R.global(offset); V n; double depth=overlap(c,x,radius,n);
    // The second layer is a one-sided surface on the back of the
    // finger. The rubber layer handles the load on the inside.
    if(depth>0 && !(iy && sign*n.dot(h.R.y)>.4)){
     V cp=x-n*(radius-.5*depth);
     V local=h.R.local(cp-h.p);local.y+=sign*(nextGap-gap);
     V padVelocity=(next.p+next.R.global(local)-cp)/dt;
     V force=patch->traction(h.R.local(-n),depth,h.R.local(c.speed(cp)-padVelocity),dt,iy?m.padK*1.7:m.padK,iy?.37:m.padMu,m.padShear,m.padDamping);
     c.force(cp,h.R.global(force));
    }else patch->shear={};
   }
  }
 }
};
extern "C" void simulate(Params* param,V* initial,Hand* hands,double dt,int frames,int sub,Pose* result){
 Sim s(*param);for(int i=0;i<3;i++){s.cups[i].p=initial[i];s.cups[i].F.z=-9810;}
 for(int j=0;j<frames;j++){
  for(Cup& c:s.cups)*result++=c;
  if(j+1==frames)break;
  for(int k=0;k<sub;k++,hands++){
   for(int i=0;i<3;i++)s.surface(i,dt);
   for(int d:{-1,1})s.fingers(hands[0],hands[1],d,dt);
   for(Cup& c:s.cups)c.step(dt,*param);
  }
 }
}
