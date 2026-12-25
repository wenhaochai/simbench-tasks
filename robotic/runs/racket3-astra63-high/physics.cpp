// Penalty contacts for a light foam ball and a rigid toy racket. Units kg, mm, s.
#include <cmath>
#include <algorithm>
using namespace std;
struct V {
  double x,y,z;
  V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
  V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
  V operator*(double s)const{return {x*s,y*s,z*s};}
  V mul(V a)const{return {x*a.x,y*a.y,z*a.z};}
  double dot(V b)const{return x*b.x+y*b.y+z*b.z;}
  V cross(V b)const{return {y*b.z-b.y*z,z*b.x-x*b.z,x*b.y-y*b.x};}
  double len2()const{return dot(*this);}
  double norm()const{return sqrt(len2());}
  V unit()const{return *this*(1./max(1e-14,norm()));}
  V limit(double s)const{return len2()>s*s?unit()*s:*this;}
};
const V X{1,0,0},Y{0,1,0},Z{0,0,1};
struct M{
  V x=X,y=Y,z=Z;
  V operator*(V v)const{return x*v.x+y*v.y+z*v.z;}
  V inv(V v)const{return {x.dot(v),y.dot(v),z.dot(v)};}
  void move(V a){
    x=(x+a.cross(x)+a.cross(a.cross(x))*.5).unit(); y=y+a.cross(y)+a.cross(a.cross(y))*.5; z=x.cross(y).unit();y=z.cross(x);
  }
};
// Each body stores its centre of mass, velocity, angular velocity, and
// world angular momentum. invI is diagonal in body coordinates.
struct Body {
  V p{},v{},w{},L{},f{},torque{},invI{};M r;double mass;
  V speed(V pt) const {return v+w.cross(pt-p);}
  void apply(V F,V at){f=f+F;torque=torque+(at-p).cross(F);}
  void step(double h){
    v=v+f*(h/mass)-Z*(9810*h);p=p+v*h;
    L=L+torque*h;w=r*(r.inv(L).mul(invI));r.move(w*h);
    torque=f={};
  }
};
// Separating normal points into body A. Damping includes a penetration ramp.
// Both tangential and rolling drag are limited by normal load.
inline void contact(Body& a,Body* b,V pt,V n,double dep,double k,double damp,double mu,double drag,double roll=0,V vel={}, V* shear=nullptr,double dt=0.){
  if(dep<=0)return;
  V dv=a.speed(pt)-(b?b->speed(pt):vel);
  double vn=dv.dot(n); V vt=dv-n*vn;
  double fn=k*dep-damp*vn*min(1.,dep*4);
  if(fn<=0){if(shear)*shear={};return;}
  if(shear){
    // Elastic shear of the small sticking contact patch
    V trial=*shear-n*n.dot(*shear)+vt*(dt*600.);
    *shear=trial.limit(fn*mu);
    vt=vt+*shear*(1./drag);
  }
  V force=n*fn-(vt*drag).limit(fn*mu);
  a.apply(force,pt);
  if(b)b->apply(force*(-1),pt);
  if(roll>0){
    V spin=a.w-(b?b->w:V{});
    V T=shear?(spin*4.).limit(roll*fn):spin.limit(1.)*(roll*fn);
    a.torque=a.torque-T;if(b)b->torque=b->torque+T;
  }
}
struct Pad {V p;double radius;};
// At the Python boundary output the hoop centre.
struct Frame {V ball,hoop; M rot;V bv,hw;};
struct Params{
  double ballRadius,ballMass,racketMass,com,netK,netD,netMu,netRoll,rimK,rimD,rimMu,rimRoll,netZ,rimRadius,rimWidth,
                padK,padD,padMu,padDrag,padRoll,gripK,gripD,gripMu,gripDrag,tableMu,tableK,tableD,handNet,lobe;
};
constexpr double gripX=-205,gripY=2.7;
constexpr int tableN=24;
extern "C" void simulate(int steps,double h,int stride,const Params& c,const Frame& init,int npads,const Pad* pads,Frame* out){
  // b is the ball, a is the racket. Both start at rest.
  Body b,a;
  b.p=init.ball;
  a.r=init.rot;
  a.p=init.hoop+a.r.x*c.com;
  b.mass=c.ballMass;a.mass=c.racketMass; double rb=c.ballRadius;
  double inv=1./(.43*b.mass*rb*rb);b.invI={inv,inv,inv};a.invI=V{1./3300,1./11600,1./14500}*(1/a.mass);
  V shear[64]{}; V ring[tableN];for(int j=0;j<tableN;j++){double ang=j*2*M_PI/tableN;ring[j]={cos(ang)*c.rimRadius,sin(ang)*c.rimRadius,0};}
  for(int i=0;i<=steps;i++,pads+=npads){
    V center=a.p-a.r.x*c.com;
    if(!(i%stride)) *out++=Frame{b.p,center,a.r,b.v,a.w};
    if(i==steps)break;
    V grip=center+a.r.x*gripX+a.r.y*gripY;

    // Support under hoop and grip
    if(center.z<12+c.rimRadius*sqrt(max(0.,1-a.r.z.z*a.r.z.z))){
      for(auto u:ring){V p=center+a.r*u-Z*10;
        contact(a,nullptr,p,Z,-p.z,c.tableK,c.tableD,c.tableMu,1.35);}
    }
    if(grip.z<75){
      for(double dx:{-39.,39.})for(double dy:{-6.,6.})for(double dz:{-6.,6.}){
        V pt=grip+a.r*V{dx,dy,dz}-Z*9;
        contact(a,nullptr,pt,Z,-pt.z,3200,5,c.tableMu,2.);
      }
    }

    // A rolling ball can leave the table. Include the rounded contact at the lip.
    if (b.p.z >= -60 && b.p.z < rb) {
      V edge{clamp(b.p.x,-265.,209.),clamp(b.p.y,375.,883.),min(b.p.z,0.)};
      V gap=b.p-edge; double len=gap.norm(); V normal=len<1.e-6 ? Z : gap*(1./len);
      contact(b,nullptr,b.p-normal*rb,normal,rb-len,1100,1.65,.55,3.,1.35);
    }
    if (b.p.z < -740) contact(b,nullptr,b.p-Z*rb,Z,rb-760-b.p.z,1100,1.65,.55,3.,1.35);

    // Disc of compliant string and continuous toroidal rim
    V n=a.r.z;
    V d=b.p-center;
    double z=n.dot(d);
    V radial=d-n*z;
    double rad=radial.norm();
    V u=radial*(1/max(rad,.001));
    if(rad<c.rimRadius && abs(z-c.netZ)<rb+1){
      V N=n*(z>=c.netZ?1:-1);
      contact(b,&a,b.p-N*rb,N,rb+1-abs(z-c.netZ),c.netK,c.netD,c.netMu,3.,c.netRoll);
    }
    if(abs(rad-c.rimRadius)<rb+c.rimWidth){
      V dif=d-u*c.rimRadius;double gap=dif.norm();V N=dif*(1/max(.001,gap));
      contact(b,&a,b.p-N*rb,N,rb+c.rimWidth-gap,c.rimK,c.rimD,c.rimMu,2.7,c.rimRoll);
    }
    V diff=b.p-grip;
    diff=diff-a.r.x*clamp(diff.dot(a.r.x),-39.,39.);
    if(diff.len2()<(rb+15)*(rb+15))contact(b,&a,b.p-diff.unit()*rb,diff.unit(),rb+15-diff.norm(),1000,1.4,.5,2.,.5);
    // Two curved branches from grip to hoop, approximated by capsule segments
    if(d.dot(a.r.x)<-65 && d.len2()<42000 && abs(z)<40){
      for(double sign:{-1.,1.}) {
        auto branch=[&](double u){return center+a.r*V{-165+83*u,2+sign*(8+5*u+48*pow(u,2.8)),0};};
        V prev=branch(0),nearest=prev;
        for(int seg=1;seg<=5;seg++){
          V next=branch(seg*.2),axis=next-prev;
          V here=prev+axis*clamp((b.p-prev).dot(axis)/axis.len2(),0.,1.);
          if((here-b.p).len2()<(nearest-b.p).len2())nearest=here;
          prev=next;
        }
        V dir=b.p-nearest;
        contact(b,&a,b.p-dir.unit()*rb,dir.unit(),rb+9-dir.norm(),c.rimK,c.rimD,c.rimMu,2.7,c.rimRoll);
      }
    }

    // Each pad is a kinematic sphere with velocity from adjacent samples.
    for(int j=0;j<npads;j++){
      V p=pads[j].p;double r=pads[j].radius;
      V velocity=(pads[j+npads].p-p)*(1./h);
      V delta=b.p-p;
      if(delta.len2()<(rb+r)*(rb+r)){
        V N=delta.unit();
        contact(b,nullptr,b.p-N*rb,N,rb+r-delta.norm(),c.padK,c.padD,c.padMu,c.padDrag,c.padRoll,velocity,&shear[j],h);
      }
      else shear[j]={};
      // Rounded rectangular grip against the compliant finger pads
      if((p-grip).len2()<7500){
        V l=a.r.inv(p-grip); // Nearly circular, with four small flats and a thicker wrap at the ends.
        double ax=clamp(l.x,-48.,48.);double flare=.003*(ax*ax-500.);
        double rho=sqrt(l.y*l.y+l.z*l.z)+1e-9;
        double co=l.y/rho,si=l.z/rho,cs=co*co-si*si,sn=2*co*si;
        double shape=c.lobe*(sn*sn-cs*cs);
        V rel{ax-l.x,-l.y,-l.z};double len=rel.norm();double dep=r+15.6+shape+flare-len;
        if(dep>0 && len>1e-7){
          V N=a.r*(rel*(1./len)+X*(.006*ax)+V{0,-si,co}*(8*c.lobe*sn*cs/rho)).unit();
          contact(a,nullptr,p+N*(r-.5*dep),N,dep,c.gripK,c.gripD,c.gripMu,c.gripDrag,0,velocity);
        }
      }
      // Fingertips can also compress the string bed and press on the rim
      V w=p-center;
      if(w.len2()<18000){
        double side=w.dot(n); V plane=w-n*side;double len=plane.norm();
        if(len<c.rimRadius){V N=n*(side>0?-1:1);
          contact(a,nullptr,p+N*r,N,r+1-abs(side),c.handNet,1.,.5,1.,0,velocity);}
        V v=plane*(c.rimRadius/max(.01,len))-w;
        if(v.len2()<(c.rimWidth+r)*(c.rimWidth+r))contact(a,nullptr,p+v.unit()*r,v.unit(),r+c.rimWidth-v.norm(),c.handNet*3,2.,.45,2.,0,velocity);
      }
    }
    b.step(h);a.step(h);
  }
}
