// Compliant contact solver. Lengths in millimetres, time in seconds,
// masses relative to the mass of the red block.
#include <cmath>
#include <algorithm>
#include <vector>
using namespace std;
struct V {
 double x,y,z;
 V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
 V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
 V operator*(double b)const{return {x*b,y*b,z*b};}
 double dot(V b)const{return x*b.x+y*b.y+z*b.z;}
 V cross(V b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
 double norm2()const{return dot(*this);}
 V unit()const{return *this*(1/sqrt(norm2()));}
};
struct Basis {
 V x,y,z;
 V local(V b)const{return {x.dot(b),y.dot(b),z.dot(b)};}
 V world(V b)const{return x*b.x+y*b.y+z*b.z;}
 V rotated(V b,V dr)const{V w=dr.cross(b);return b+w+dr.cross(w)*.5;}
 void spin(V dr){x=rotated(x,dr).unit();y=rotated(y,dr);z=x.cross(y).unit();y=z.cross(x);}
};
struct Pose { V p; Basis r; };
struct State {Pose pose;V v,w;};
struct Block:Pose {
 double h,m; V v,w,F,T;
 V velocity(V q) const {return v+w.cross(q-p);}
 V corner(int i,double a)const{return p+r.world({i&1?a:-a,i&2?a:-a,i&4?a:-a});}
 void push(V q,V f){F=F+f;T=T+(q-p).cross(f);}
 void step(double dt){
  v=v+(F*(1/m)-V{0,0,9810})*dt;
  // Inertia proportional to identity for a uniform cube
  w=w+T*(1.5*dt/(m*h*h));p=p+v*dt;r.spin(w*dt);
  F=T={};
 }
};
struct Material {double kn,dn,kt,dtan,mu,kg,dg,mug;};
struct Node {V pos;double radius,weight;};
struct Pad {vector<Node> cells;};
static V clampLength(V v,double mx){double n=v.norm2();return n>mx*mx?v*(mx/sqrt(n)):v;}
// Discrete elastic foundation. Node centres lie a radius under the pad
// surface. Store the tangential deflection of each cell in the pad frame.
static void contact(Block &b,const Pad &pad, V* shear, const Pose &a,const Pose &next,
                    double dt,const Material &c){
 V d=a.r.local(b.p-a.p);
 if(fabs(d.x)>b.h*1.74+35||fabs(d.y)>b.h*1.74+19||d.z>b.h*1.74+75||d.z< -b.h*1.74-3){
   fill_n(shear,pad.cells.size(),V{});return;
 }
 double h=b.h;
 V rel=b.r.local(a.p-b.p);
 Basis mat={b.r.local(a.r.x),b.r.local(a.r.y),b.r.local(a.r.z)};
 for(auto &cell:pad.cells){
  V &s=*shear++;
  V q=rel+mat.world(cell.pos); double rad=cell.radius;
  if(max({fabs(q.x),fabs(q.y),fabs(q.z)})>=h+rad){s={};continue;}
  V off={q.x-clamp(q.x,-h,h),q.y-clamp(q.y,-h,h),q.z-clamp(q.z,-h,h)};
  double dist=sqrt(off.norm2());if(dist>=rad){s={};continue;}
  if(dist<1e-9){ // node centre inside a block, nearest face
   double mx=max({fabs(q.x),fabs(q.y),fabs(q.z)});
   off=mx==fabs(q.x)?V{copysign(1.,q.x),0,0}:mx==fabs(q.y)?V{0,copysign(1.,q.y),0}:V{0,0,copysign(1.,q.z)};
   dist=mx-h;
  } else off=off*(1/dist);
  V n=b.r.world(off); V pt=b.p+b.r.world(q)-n*dist;
  V local=a.r.local(pt-a.p);
  V dv=(next.p+next.r.world(local)-pt)*(1/dt)-b.velocity(pt);
  double u=dv.dot(n); double pressure=max(0.,c.kn*(rad-dist)-c.dn*u);
  V vt=dv-n*u;
  V spring=a.r.world(s)+vt*dt; spring=spring-n*n.dot(spring);
  double limit=pressure*c.mu;
  spring=clampLength(spring,limit/c.kt);s=a.r.local(spring);
  V tang=clampLength(spring*c.kt+vt*c.dtan,limit);
  b.push(pt,(tang-n*pressure)*cell.weight);
 }
}
// Each corner of the slightly rounded block can compress the table.
static void floorForce(Block &b,const Material &c){
 constexpr double rad=.65;
 if(b.p.z>b.h*1.733)return;
 for(int i=0;i<8;i++){
  V point=b.corner(i,b.h-rad)-V{0,0,rad};
  if(point.z>=0)continue;
  V v=b.velocity(point);
  double fn=max(0.,-point.z*c.kg-v.z*c.dg)*b.m;
  V force=clampLength(V{-v.x,-v.y,0}*(b.m*800),fn*c.mug);
  force.z=fn;b.push(point,force);
 }
}
// Contact between the blocks, including grazing edge/edge impacts.
static void collide(Block &a,Block &b){
 V d=b.p-a.p;double size=a.h+b.h;
 if(d.norm2()>3*size*size)return;
 V dir{};double depth=1e6;
 V A[]={a.r.x,a.r.y,a.r.z}, B[]={b.r.x,b.r.y,b.r.z};
 auto test=[&](V n){
  if(n.norm2()<1e-10)return true;
  n=n.unit();double s=0;
  for(int i=0;i<3;i++)s+=a.h*fabs(n.dot(A[i]))+b.h*fabs(n.dot(B[i]));
  double dep=s-fabs(n.dot(d));
  if(dep<depth){dir=d.dot(n)>0?n:n*(-1);depth=dep;}
  return dep>0;
 };
 for(auto u:A)if(!test(u))return;
 for(auto v:B)if(!test(v))return;
 for(auto u:A)for(auto v:B)if(!test(u.cross(v)))return;
 // Centroid of clipped edges in the volume of intersection
 V sum{};int count=0;
 auto edges=[&](const Block &l,const Block &r){
  for(int i=0;i<8;i++)for(int bit:{1,2,4})if(!(i&bit)){
   V p=l.corner(i,l.h), v=l.corner(i+bit,l.h)-p;double lo=0,hi=1;
   for(V axis:{r.r.x,r.r.y,r.r.z}){
    double x=axis.dot(p-r.p),y=axis.dot(v);
    if(fabs(y)<1e-10){if(fabs(x)>r.h)lo=2;}
    else{double t=(-r.h-x)/y,u=(r.h-x)/y;lo=max(lo,min(t,u));hi=min(hi,max(t,u));}
   }
   if(lo<=hi){sum=sum+p+v*((lo+hi)/2);++count;}
  }
 };
 edges(a,b);edges(b,a);
 V pt=count?sum*(1./count):(a.p+b.p)*.5;
 V dv=a.velocity(pt)-b.velocity(pt);double vel=dv.dot(dir);
 double f=max(0.,1.8e6*depth+850*vel)/(1/a.m+1/b.m);
 V force=dir*f+clampLength((dv-dir*vel)*130,.35*f);
 a.push(pt,force*(-1));b.push(pt,force);
}
extern "C" void simulate(int N,int sub,double dt,const Material &mat,int nb,const Pose* initial,
 const double* half,const double* mass,int ncell,const Node* nodes,const Pose* fingers,State* out){
 Pad pads[2];Block b[2]{};vector<V>shear[2][2];
 for(int k=0;k<2;k++)pads[k].cells.assign(nodes+k*ncell,nodes+(k+1)*ncell);
 for(int j=0;j<nb;j++){
  b[j].p=initial[j].p;b[j].r=initial[j].r;b[j].m=mass[j];b[j].h=half[j];
  for(auto &s:shear[j])s.resize(ncell);
 }
 for(int it=0;it<=(N-1)*sub;it++,fingers+=2){
  if(it%sub==0)for(int j=0;j<nb;j++)*out++={{b[j].p,b[j].r},b[j].v,b[j].w};
  if(it==(N-1)*sub)break;
  for(int j=0;j<nb;j++){
   floorForce(b[j],mat);
   for(int k=0;k<2;k++)contact(b[j],pads[k],shear[j][k].data(),fingers[k],fingers[k+2],dt,mat);
  }
  if(nb==2)collide(b[0],b[1]);
  for(int j=0;j<nb;j++)b[j].step(dt);
 }
}
