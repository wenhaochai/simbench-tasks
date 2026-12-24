// Small single-threaded CPU triangle rasterizer with a pinhole camera,
// normal interpolation, z buffer and orthographic area-light shadow maps.
// g++ -std=c++17 -O3 -fPIC -shared raster.cpp -o raster.so
#include <algorithm>
#include <vector>
#include <cmath>
#include <cstdint>
using namespace std;
namespace {
struct V {
    float x,y,z;
    V operator+(V a)const{return {x+a.x,y+a.y,z+a.z};}
    V operator-(V a)const{return {x-a.x,y-a.y,z-a.z};}
    V operator*(float a)const{return {x*a,y*a,z*a};}
    V operator*(V a)const{return {x*a.x,y*a.y,z*a.z};}
    float dot(V a)const{return x*a.x+y*a.y+z*a.z;}
    V normal()const{return (*this)*(1.f/sqrtf(dot(*this)+1.e-14f));}
};
struct Vertex { V p,n,c; float id; };
struct Tri {int a,b,c;};
struct Cam {
    V x,y,z,t; float f,cx,cy;
    V project(V v)const {
        const float d=z.dot(v)+t.z;
        return {cx+(x.dot(v)+t.x)*f/d,cy+(y.dot(v)+t.y)*f/d,d};
    }
    V inv(V v)const{return x*v.x+y*v.y+z*v.z;}
};
static float sat(float x){return max(0.f,min(1.f,x));}
static float sq(float a){return a*a;}
static uint8_t toByte(float a){return uint8_t(min(max(0.f,a+.5f),255.f));}
// interpolate depth and return barycentric weights at each visible point
// (use inverse depth in perspective mode).
template<bool Ortho, class Put>
static void rasterize(int w,int h,const vector<V>&pt,const Tri *tris,int nt,float *zbuffer,Put put){
    for(int k=0;k<nt;k++){
        const auto &tri=tris[k];
        V a=pt[tri.a],b=pt[tri.b],c=pt[tri.c];
        if(!Ortho && (a.z<1 || b.z<1 || c.z<1))continue;
        V e=b-a,g=c-a;
        float det=e.x*g.y-g.x*e.y;
        if(fabsf(det)<1e-6f)continue;
        int x0=max(0,int(ceilf(min({a.x,b.x,c.x})))),x1=min(w-1,int(floorf(max({a.x,b.x,c.x}))));
        int y0=max(0,int(ceilf(min({a.y,b.y,c.y})))),y1=min(h-1,int(floorf(max({a.y,b.y,c.y}))));
        if(x0>x1 || y0>y1)continue;
        float ix=g.y/det,iy=-g.x/det,jx=-e.y/det,jy=e.x/det;
        float za=Ortho?a.z:1.f/a.z,zb=Ortho?b.z:1.f/b.z,zc=Ortho?c.z:1.f/c.z;
        for(int y=y0;y<=y1;y++){
            int px=y*w+x0;
            float u=(x0-a.x)*ix+(y-a.y)*iy,v=(x0-a.x)*jx+(y-a.y)*jy;
            for(int x=x0;x<=x1;x++,px++,u+=ix,v+=jx){
                float alpha=1.f-u-v;
                if(u< -1e-5f || v< -1e-5f || alpha< -1e-5f)continue;
                float z=alpha*za+u*zb+v*zc;
                if(z>zbuffer[px]){
                    zbuffer[px]=z;
                    if(!Ortho)put(k,px,u*zb/z,v*zc/z);
                }
            }
        }
    }
}
constexpr int S=560;
struct Shadow {
    float lx,ly;
    vector<float> top;
    V project(V p)const{return {(p.x-p.z*lx)*.5f+133.f,(p.y-p.z*ly)*.5f+280.f,p.z};}
    void build(vector<V>&pt,const Vertex *verts,int n,const Tri *tris,int count){
        for(int j=0;j<n;j++)pt[j]=project(verts[j].p);
        top.resize(S*S,-500.f);
        rasterize<true>(S,S,pt,tris,count,top.data(),[](int,int,float,float){});
    }
    float occlusion(V p,float radius)const{
        V q=project(p);
        int x=int(q.x),y=int(q.y);
        if(x<1 || x>=S-1 || y<1 || y>=S-1)return 0;
        float z=top[y*S+x]-q.z;
        return sat((z-1.8f)*.16f)*(.48f+.52f*radius/(radius+max(0.f,z)));
    }
};
struct Hit {int id;float u,v;};
}
extern "C" void draw(int w,int h,const Cam *cam,const Vertex *verts,int nv,const Tri *tri,int nt,
                  uint8_t *ids,float *depth,uint8_t *image){
    vector<V> pts(nv);
    for(int i=0;i<nv;i++)pts[i]=cam->project(verts[i].p);
    fill(depth,depth+w*h,0.f);
    fill(ids,ids+w*h,0);
    vector<Hit> hits(image?w*h:0);
    rasterize<false>(w,h,pts,tri,nt,depth,[&](int k,int i,float u,float v){
        ids[i]=int(verts[tri[k].a].id);
        if(image)hits[i]={k,u,v};
    });
    if(!image)return;
    Shadow maps[]={{.45f,.46f,{}},{-.24f,.36f,{}},{.59f,-.37f,{}},{-.41f,-.6f,{}},{.08f,-.02f,{}}};
    for(auto &light:maps)light.build(pts,verts,nv,tri,nt);
    V L=V{.42f,.48f,.90f}.normal(),B=V{.16f,-.91f,.42f}.normal(),L2=V{-.46f,.36f,.68f}.normal();
    const V eye=cam->inv(cam->t)*-1.f;
    for(int i=0;i<w*h;i++){
        int tag=ids[i]; if(!tag)continue;
        Hit hit=hits[i]; const Tri &t=tri[hit.id];
        const Vertex &a=verts[t.a],&b=verts[t.b],&c=verts[t.c];
        float k=hit.u,j=hit.v,l=1-k-j;
        V p=a.p*l+b.p*k+c.p*j;
        V n=(a.n*l+b.n*k+c.n*j).normal();
        V albedo=a.c*l+b.c*k+c.c*j;
        V view=(eye-p).normal();
        if(n.dot(view)<0)n=n*(-1.f);
        float o=0;
        V test=p+n*2.5f;
        for(auto &light:maps)o+=light.occlusion(test,100.f);
        o*=.2f;
        float fill=sat(B.dot(n)),key=sat(L.dot(n)),rim=sat(L2.dot(n));
        V cool={1.0f,1.05f,1.22f},warm={1.09f,1.04f,.94f};
        float aofac=1.f-.24f*o;
        float facing=sat(n.dot(view));
        float fres=sq(1.f-facing);
        float bright=sat((view+L).normal().dot(n));
        float blue=sat((view+B).normal().dot(n));
        V color;
        if(tag==1){
            // kraft board, edge paint and paper label
            float lum=.894f+.062f*key+.056f*rim+.061f*fill+.026f*max(0.f,n.z)+.046f*facing;
            color=albedo*lum+V{2.f,12.f,36.f}*(fill*fill)+V{7,2,-3}*(key*sat(1.f-n.z));
            color=color*(1.f-.138f*o);
            color=color*(.97f+.03f*sat(p.z*.025f));
            // subtle fixed paper fleck pattern sampled in local coordinates
            float noise=sinf((a.c.x-b.c.x)*.5f+377.f*k+1259.f*j);
            color=color+V{1,1,1}*noise;
        }else{
            float m=tag==4?.795f:(tag==3?.80f:.62f);
            V diff=V{m,m,m}+warm*(key*.24f+rim*.085f)+cool*(fill*.232f);
            float bv=sq(sq(sq(bright))),cv=sq(sq(sq(blue)));
            float spec=tag==3?31.f:tag==4?74.f:tag==2?30.f:10.f;
            color=albedo*diff;
            if(tag==4){
                // brushed metal bands
                V refl=n*(2.f*facing)-view;
                float grad=sin(4.5f*refl.x+6.5f*refl.y-1.5f*refl.z);
                color=color*(.93f+.11f*grad)+V{16,18,28}*(fres+.25f*refl.z);
            }
            if(tag==2)color=color+V{8,10,22}*(.86f*fres+fill*.52f);
            if(tag==3)color=color+V{-14,-6,15}*(fill+.54f*max(0.f,-n.z));
            color=(color+warm*(spec*bv*bv)+cool*(.8f*spec*cv*cv))*aofac;
        }
        uint8_t *pixel=image+3*i;
        pixel[0]=toByte(color.z);pixel[1]=toByte(color.y);pixel[2]=toByte(color.x);
    }
}
