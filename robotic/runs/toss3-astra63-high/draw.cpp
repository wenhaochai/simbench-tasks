// Small CPU triangle renderer, with depth tested object IDs and soft shadow masks.
#include <cmath>
#include <algorithm>
#include <vector>
#include <cstdint>
using namespace std;
struct V {
 double x,y,z;
 V operator+(V b) const{return {x+b.x,y+b.y,z+b.z};}
 V operator-(V b) const{return {x-b.x,y-b.y,z-b.z};}
 V operator*(double b) const{return {x*b,y*b,z*b};}
 double dot(V b) const{return x*b.x+y*b.y+z*b.z;}
 V unit() const{return *this*(1/sqrt(dot(*this)+1e-14));}
};
struct Frame {V o,x,y,z;
 V rotate(V p)const{return x*p.x+y*p.y+z*p.z;}
};
struct Vertex {V pos,normal;};
struct Tri {Vertex v[3];V albedo;double gloss;};
struct Camera {Frame frame;double f,u,v,k; V project(V world)const{
 V d=world-frame.o;double z=frame.z.dot(d),x=frame.x.dot(d)/z,y=frame.y.dot(d)/z;
 double s=f*(1+k*(x*x+y*y));return {u+s*x,v+s*y,z};
}};
static V shade(V base, double gloss, V normal,V p,V eye,int id){
 V view=(eye-p).unit();
 // broad light above and on the right, plus a smaller fill from behind
 V main=V{.46,-.28,.844};V fill=V{-.466,.575,.674};
 double key=max(0.,normal.dot(main)),side=max(0.,normal.dot(fill));
 double t=max(0.,(view+main).unit().dot(normal));
 double t2=max(0.,(view+fill).unit().dot(normal));
 double spec=gloss*(pow(t,24)+.48*pow(t2,19)+.10*pow(t,4));
 double br=.56+.45*key+.15*side+.105*normal.z;
 if(id==1){br=.593+.397*max(0.,normal.dot({.48,-.81,.5}))+.12*normal.z;spec+=max(0.,normal.z)*16;}
 if(id==2){spec+=max(0.,normal.z)*12;}
 if(id==3)br*=.93+.07*clamp(5*normal.dot(view),0.,1.);
 if(p.z<9)br*=.89+.11*max(p.z/9,0.);
 return base*br+V{1,.93,.88}*spec;
}
struct Target {
 int w,h;float* depth;uint8_t *object;uint8_t *color;
 template<bool mask,bool shadow> void paint(V a,V b,V c,V ca,V cb,V cc,int id){
  if(a.z<1||b.z<1||c.z<1)return;
  int x0=max(0,(int)ceil(min({a.x,b.x,c.x}))), x1=min(w-1,(int)floor(max({a.x,b.x,c.x})));
  if(x0>x1)return;
  int y0=max(0,(int)ceil(min({a.y,b.y,c.y}))), y1=min(h-1,(int)floor(max({a.y,b.y,c.y})));
  if(y0>y1)return;
  V d=b-a,e=c-a;double det=d.x*e.y-e.x*d.y;if(fabs(det)<1e-8)return;
  double dx=e.y/det,dy=-e.x/det,ex=-d.y/det,ey=d.x/det;
  for(int y=y0;y<=y1;y++){
   double u=dx*(x0-a.x)+dy*(y-a.y),v=ex*(x0-a.x)+ey*(y-a.y);
   for(int x=x0;x<=x1;x++,u+=dx,v+=ex){
    if(u< -1e-7||v< -1e-7||u+v>1.0000001)continue;
    int j=y*w+x;
    if constexpr(shadow){object[j]=255;}
    else{
     double z=a.z+d.z*u+e.z*v;
     if(z>=depth[j])continue;
     depth[j]=z; object[j]=id;
     if constexpr(!mask){
      V col=ca*(1-u-v)+cb*u+cc*v;
      color[3*j]=(uint8_t)min(255.,col.x);color[3*j+1]=(uint8_t)min(255.,col.y);color[3*j+2]=(uint8_t)min(255.,col.z);
     }
    }
   }
  }
 }
};
extern "C" void draw(int w,int h,const Camera &cam,float* depth,uint8_t* obj,uint8_t* color,uint8_t* shades,
                     int n,const Tri *tris,const Frame &f,int id,int mask,int layer){
 Target out={w,h,depth,obj,color};
 Target shadow={w,h,nullptr,shades+w*h*max(0,layer),nullptr};
 for(int i=0;i<n;i++){
  const Tri &t=tris[i];V p[3],q[3],c[3];
  for(int j=0;j<3;j++){p[j]=f.o+f.rotate(t.v[j].pos);q[j]=cam.project(p[j]);}
  if(!mask&&layer>=0){
   V s[3];for(int j=0;j<3;j++)s[j]=cam.project(p[j]+V{-.38,.20,-1.}*p[j].z);
   shadow.paint<true,true>(s[0],s[1],s[2],{},{},{},0);
  }
  if(max({q[0].x,q[1].x,q[2].x})<0||min({q[0].x,q[1].x,q[2].x})>w-1||
     max({q[0].y,q[1].y,q[2].y})<0||min({q[0].y,q[1].y,q[2].y})>h-1)continue;
  if(mask)out.paint<true,false>(q[0],q[1],q[2],{},{},{},id);
  else{
   for(int j=0;j<3;j++)c[j]=shade(t.albedo,t.gloss,f.rotate(t.v[j].normal),p[j],cam.frame.o,id);
   out.paint<false,false>(q[0],q[1],q[2],c[0],c[1],c[2],id);
  }
 }
}

// Orthographic shadow views of the scene for several samples of a large
// area light. The lookup is deferred to the final visible surfaces.
constexpr V lights[]={{.4,-.32,1.},{-.19,-.28,1.},{.32,.15,1.},{.65,-.02,1.},{.23,-.78,1.}};
constexpr int nl=5, sw=1260,sh=920;
static V lightProj(V v,V light){return V{v.x+425.-v.z*light.x, v.y+350.-v.z*light.y,650.-v.z};}
extern "C" void light_maps(float* buffer,uint8_t* dummy,int n,const Tri* tris,const Frame &f){
 for(int l=0;l<nl;l++){
  Target map={sw,sh,buffer+l*sw*sh,dummy,nullptr};
  for(int i=0;i<n;i++){
   V v[3];for(int j=0;j<3;j++)v[j]=lightProj(f.o+f.rotate(tris[i].v[j].pos),lights[l]);
   map.paint<true,false>(v[0],v[1],v[2],{},{},{},1);
  }
 }
}
extern "C" void illumination(int w,int h,const Camera &cam,const float *depth,uint8_t *obj,uint8_t *color,const float *buffer){
 for(int j=0;j<w*h;j++)if(obj[j]){
  double x=(j%w-cam.u)/cam.f,y=(j/w-cam.v)/cam.f;
  double r=1./(1.+cam.k*(x*x+y*y));
  V p=cam.frame.o+cam.frame.rotate({x*r,y*r,1.})*depth[j];
  double br=1.;
  for(int l=0;l<nl;l++){
   V pt=lightProj(p,lights[l]);int u=int(pt.x),v=int(pt.y);
   if(u>=0&&u<sw-1&&v>=0&&v<sh-1){
    double a=pt.x-u,b=pt.y-v;
    auto blocked=[&](int xx,int yy){
     double d=pt.z-buffer[l*sw*sh+yy*sw+xx];return clamp((d-1.4)*.6,0.,1.);
    };
    double shad=(1.-b)*((1.-a)*blocked(u,v)+a*blocked(u+1,v))+
                 b*((1.-a)*blocked(u,v+1)+a*blocked(u+1,v+1));
    br-=.048*shad;
   }
  }
  for(int i=0;i<3;i++)color[3*j+i]=uint8_t(min(255.,color[3*j+i]*br*1.046+.5));
 }
}
