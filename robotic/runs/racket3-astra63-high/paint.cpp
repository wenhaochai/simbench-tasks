// Z-buffer with smooth normals, world-space lighting and filtered shadow depths
#include <vector>
#include <cstdint>
#include <cmath>
#include <algorithm>
using namespace std;
struct P {
 float x,y,z;
 P operator+(P a)const{return {x+a.x,y+a.y,z+a.z};}
 P operator-(P a)const{return {x-a.x,y-a.y,z-a.z};}
 P operator*(float a)const{return {x*a,y*a,z*a};}
 float dot(P a)const{return x*a.x+y*a.y+z*a.z;}
 P unit()const{return *this*(1.f/sqrtf(max(1e-10f,dot(*this))));}
};
struct Vertex { P p,n,c;float type;};
struct Face {int i,j,k;};
struct Camera {P eye,x,y,z;float f,u,v,k;};
struct Pixel {float depth;int face;float u,v;};
constexpr int SH=1152;
struct Light {
 float dx,dy;
 vector<float> m;
 Light(float a,float b):dx(a),dy(b),m(SH*SH,1e5){}
 P project(P p)const{return {(p.x+30-dx*p.z)*1.42f+SH/2,(p.y-620-dy*p.z)*1.42f+SH/2,-p.z};}
 float depth(int x,int y)const{return (unsigned)x>=SH || (unsigned)y>=SH ?1e5f:m[y*SH+x];}
 float shadow(P p,float bias,float spread)const{
  const static P dirs[]={{.035,-.15},{.27,.13},{-.33,.03},{.26,-.48},{-.21,.52},{-.58,-.24},{.56,.43},{-.24,-.67},{.71,-.25},{-.69,.38},{.08,.88},{-.9,-.07},{.68,-.64},{-.6,.73},{.95,.14},{.04,-.95}};
  P a=project(p);float z=a.z-bias;float h=0,occ=0;
  for(int i=0;i<7;i++){
   float t=depth(int(a.x+dirs[i].x*7),int(a.y+dirs[i].y*7));if(z>t){h+=z-t;occ++;}
  }
  // Use the local key-light blocker depth to widen the penumbra.
  float distance=(h+30)/(occ+1);
  float rad=distance*spread+1.4;
  float f=0;
  for(P d:dirs){float t=depth(int(a.x+d.x*rad),int(a.y+d.y*rad));f+=z-t>min(rad*.38f,3.f)?1:0;}
  return f/16 * clamp(1.06f-distance*.0022f,.52f,1.f);
 }
};

template<bool SHADOW> inline void raster(P a,P b,P c,int id,int W,int H,Pixel* zbuf,float* map){
 int x0=max(0,(int)floorf(min({a.x,b.x,c.x}))),x1=min(W-1,(int)max({a.x,b.x,c.x}));
 if(x0>x1)return;
 int y0=max(0,(int)floorf(min({a.y,b.y,c.y}))),y1=min(H-1,(int)max({a.y,b.y,c.y}));if(y0>y1)return;
 P e=b-a,g=c-a;float det=e.x*g.y-g.x*e.y;if(abs(det)<1e-8f)return;
 float ux=g.y/det,uy=-g.x/det,vx=-e.y/det,vy=e.x/det;
 for(int y=y0;y<=y1;y++){
  float u=(x0+.5f-a.x)*ux+(y+.5f-a.y)*uy;float v=(x0+.5f-a.x)*vx+(y+.5f-a.y)*vy;
  for(int x=x0;x<=x1;x++,u+=ux,v+=vx){
   if(u<-.00002f||v<-.00002f||u+v>1.00002f)continue;
   float z=a.z+e.z*u+g.z*v;int k=x+y*W;
   if constexpr (SHADOW) map[k]=min(map[k],z);
   else if(z<zbuf[k].depth)zbuf[k]={z,id,u,v};
  }
 }
}
extern "C" void paint(const Camera &cam,int W,int H,int nv,int nf,Vertex *mesh,Face *tri, uint8_t* mat,uint8_t* rgb,int render){
 vector<Pixel> zbuf(W*H,{1e6f,-1,0,0});vector<P> proj(nv);
 for(int i=0;i<nv;i++){
  P u=mesh[i].p-cam.eye;float z=u.dot(cam.z),x=u.dot(cam.x)/z,y=u.dot(cam.y)/z,f=cam.f*(1+cam.k*(x*x+y*y));
  proj[i]={x*f+cam.u,y*f+cam.v,z};
 }
 for(int i=0;i<nf;i++){
  auto t=tri[i];auto a=proj[t.i],b=proj[t.j],c=proj[t.k];if(min({a.z,b.z,c.z})<12)continue;
  raster<false>(a,b,c,i,W,H,zbuf.data(),nullptr);
 }
 if(!render){
  // The frontmost triangle determines visibility, including partial
  // occlusion of the ball by a fingertip or the rim.
  for(int i=0;i<W*H;i++) {
   auto pixel=zbuf[i];
   if(pixel.face<0) continue;
   Face t=tri[pixel.face];
   auto a=mesh[t.i];
   if(a.type==1){
    P p=a.p*(1-pixel.u-pixel.v)+mesh[t.j].p*pixel.u+mesh[t.k].p*pixel.v;
    if(p.z < -1 && p.x>-263 && p.x<206 && p.y>355 && p.y<903)continue;
   }
   mat[i]=int(a.type);
  }
  return;
 }
 Light key(-.18,.48),fill(.12,.05);
 for(auto lamp:{&key,&fill}){
  for(int i=0;i<nv;i++)proj[i]=lamp->project(mesh[i].p);
  for(int i=0;i<nf;i++){
   auto t=tri[i];int type=int(mesh[t.i].type);if(type==4 || type==10)continue;
   raster<true>(proj[t.i],proj[t.j],proj[t.k],0,SH,SH,nullptr,lamp->m.data());
  }
 }
 // Approximate diffuse occlusion immediately below the felt sphere.
 P ball=mesh[0].p-mesh[0].n*24.4;
 P L=P{-.32,.76,1}.unit(),L2=P{.7,.58,.54}.unit(),L3=P{-1,-.1,.33}.unit();
 for(int i=0;i<W*H;i++){
  auto z=zbuf[i];P p,n={0,0,1},c;int type=0;
  if(z.face<0){
   float u=(i%W+.5f-cam.u)/cam.f,v=(i/W+.5f-cam.v)/cam.f;float f=1/(1+cam.k*(u*u+v*v));
   auto r=cam.x*(u*f)+cam.y*(v*f)+cam.z;
   if(r.z>-.05)continue;
   p=cam.eye-r*(cam.eye.z/r.z);if(abs(p.x+28)>237 || abs(p.y-629)>254)continue;
   c={float(rgb[3*i]),float(rgb[3*i+1]),float(rgb[3*i+2])};
  }else{
   Face t=tri[z.face];Vertex a=mesh[t.i],b=mesh[t.j],d=mesh[t.k];float u=z.u,v=z.v,w=1-u-v;
   p=a.p*w+b.p*u+d.p*v;
   n=(a.n*w+b.n*u+d.n*v).unit();c=a.c*w+b.c*u+d.c*v;type=int(a.type);
   if(p.z < -1 && p.x>-263 && p.x<206 && p.y>355 && p.y<903)continue;
  }
  mat[i]=type;
  float bias=type?1.6:.5;
  float k=key.shadow(p,bias,.24),s=fill.shadow(p,bias,.36);
  P d=p-ball;
  float around=type==1 ? 0 : clamp(1.75f-d.dot(d)/1480.f,0.f,1.f);
  P V=(cam.eye-p).unit();float nv=max(0.f,n.dot(V));
  if(type==0){c=c*(1-.40*k-.23*s-.18*around);}
  else if(type==7){c=c*1.35f;}
  else{
   float lambert=max(n.dot(L),0.f),side=max(n.dot(L2),0.f),back=max(n.dot(L3),0.f);
   float spec=powf(max(n.dot((L+V).unit()),0.f),22.f);
   float edge=powf(max(0.f,1-nv),3.f);
   float glint=powf(max(n.dot((L2+V).unit()),0.f),54.f);
   float gain=clamp(.4f+.15f*n.z,.31f,.57f)*(1-.4*s)+(.47*lambert+.13*side)*(1-.83*k)+.13*back;
   float shine=(35*spec+27*glint)*(1-k)+edge*19;
   if(type==1){ // felt
    float light=clamp((lambert-.18f)*1.5f,0.f,1.f);
    gain=(.49+.12*n.z)*(1-.49*s)+(.27*light+.20*lambert)*(1-.88*k)+.1*back;
    shine=6*spec+edge*16;
   }
   if(type==4){gain=.91-.4*k-.21*s+.12*lambert;shine=4;}
   if(type==3){gain+=.085*(1-k);gain=clamp(gain,.33f,1.09f);shine*=.68f;}
   if(type==5){shine*=.6;gain+=.18;}
   if(type==2){shine*=.87;gain+=.075*edge-.036;}
   if(type==6)shine*=.72;
   if(type==9){shine=2;gain=.77-.22*k-.18*s+.22*lambert;}
   c=(c*gain+P{shine,shine,shine})*(1-.26*around);
   c=c*clamp(.78f+p.z/60,.78f,1.f);
  }
  rgb[3*i]=clamp(c.x,0.f,255.f);rgb[3*i+1]=clamp(c.y,0.f,255.f);rgb[3*i+2]=clamp(c.z,0.f,255.f);
 }
}
