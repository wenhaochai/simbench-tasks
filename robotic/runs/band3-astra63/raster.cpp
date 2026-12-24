// Small z buffer renderer for the recorded (distorted) and novel views.
#include <cmath>
#include <algorithm>
#include <vector>
#include <cstdint>
using namespace std;
namespace {
struct V {
    float x,y,z;
    V operator+(V a)const{return {x+a.x,y+a.y,z+a.z};}
    V operator-(V a)const{return {x-a.x,y-a.y,z-a.z};}
    V operator*(float k)const{return {x*k,y*k,z*k};}
    float dot(V a)const{return x*a.x+y*a.y+z*a.z;}
    V norm()const{return *this*(1.f/sqrtf(max(dot(*this),1e-15f)));}
};
struct Vertex {V p,n,color;float id;};
struct Screen {float x,y,q;V c;};
struct Camera {
    V o,r,d,f;
    float focal,cx,cy,k1,k2;
    V camera(V p)const {V u=p-o;return {r.dot(u),d.dot(u),f.dot(u)};}
};
inline float sat(float a){return max(0.f,min(1.f,a));}
inline uint8_t srgb(float a){return uint8_t(min(255.f,max(0.f,a+.5f)));}
// #1 fabric; #2 printed parts; #3 metal; #4 dark inserts; #5 pegs;
// #6 panels; #7 wood. The two cameras use the same meshes and materials.
V shade(const Vertex &a,V eye) {
    V n=a.n;V v=(eye-a.p).norm();
    if(v.dot(n)<0)n=n*-1;
    V l={-.48f,-.51f,.713f},k={-.6f,.77f,.22f};
    float d=sat(n.dot(l)), r=sat(n.dot(k)),u=.5f+.5f*n.z, facing=sat(n.dot(v));
    float s=sat(n.dot((l+v).norm()));s=s*s;s*=s;s*=s;s*=s;
    float rim=1.f-facing;rim*=rim;rim*=rim;
    float high=23*s+13*rim;
    float diffuse=.51f+.40f*d+.15f*r+.10f*u;
    int m=int(a.id);
    if(m==1) {
        diffuse=.82f+.17f*d+.08f*u+.045f*r;
        high=3*s;
    }else if(m==2){diffuse=.54f+.44f*d+.19f*r+.12f*u;high=33*s+14*rim;}
    else if(m==3){diffuse=.42f+.52f*d+.25f*r+.18f*u;high=170*s*s+60*rim;}
    else if(m==4){diffuse=.60f+.45f*d+.20f*r+.16f*u;high=32*s+12*rim;}
    else if(m==5){diffuse=.57f+.47f*d+.23f*r+.10f*u;high=43*s+12*rim;}
    else if(m==6){high=7*s;diffuse=.63f+.33f*d+.13f*r+.20f*u;}
    else if(m==7){high=0;diffuse=1;}
    return a.color*diffuse+V{.95f,.97f,1.f}*high;
}
constexpr int S=1024;
constexpr float sm=1.45f;
// Orthographic light projects on the world XY plane.
inline V shadow(V p){return {(p.x+.39f*p.z-191)*sm+S*.5f,(p.y+.41f*p.z)*sm+S*.5f,p.z};}
struct Renderer {
    int width,height;
    const Camera &cam;
    float *z;
    uint8_t *id,*rgb;
    bool color;
    vector<float> shad;
    vector<Screen> projected;
    Renderer(int w,int h,const Camera& c,float *z_,uint8_t *id_,uint8_t *rgb_,bool color_):width(w),height(h),cam(c),z(z_),id(id_),rgb(rgb_),color(color_){}
    void project(const Vertex* verts,int n){
        projected.resize(n);
        for(int i=0;i<n;i++){
            const Vertex&a=verts[i];V p=cam.camera(a.p);
            float q=1.f/max(p.z,1.f),x=p.x*q,y=p.y*q;
            float r=min(1.6f,x*x+y*y);
            float f=cam.focal*(1.f+cam.k1*r+cam.k2*r*r);
            Screen&s=projected[i];s.x=x*f+cam.cx;s.y=y*f+cam.cy;s.q=p.z<5?0:q;
            if(color)s.c=shade(a,cam.o)*q;
        }
    }
    template<bool SHADOW> inline void tri(const Vertex *verts,const int *t){
        const auto &aa=verts[t[0]],&bb=verts[t[1]],&cc=verts[t[2]];
        auto &a=projected[t[0]], &b=projected[t[1]], &c=projected[t[2]];
        const int m=(int)aa.id;
        float ax,ay,bx,by,cx,cy;
        int w=SHADOW?S:width,h=SHADOW?S:height;
        V pa={},pb={},pc={};
        if(SHADOW){
            pa=shadow(aa.p);pb=shadow(bb.p);pc=shadow(cc.p);
            ax=pa.x;ay=pa.y;bx=pb.x;by=pb.y;cx=pc.x;cy=pc.y;
        }else{
            if(!a.q||!b.q||!c.q)return;
            ax=a.x;ay=a.y;bx=b.x;by=b.y;cx=c.x;cy=c.y;
        }
        float x0=max(0.f,min(ax,min(bx,cx))),x1=min(w-1.f,max(ax,max(bx,cx)));
        float y0=max(0.f,min(ay,min(by,cy))),y1=min(h-1.f,max(ay,max(by,cy)));
        if(x0>x1 || y0>y1)return;
        int ix=(int)ceilf(x0),fx=(int)x1,iy=(int)ceilf(y0),fy=(int)y1;
        float det=(bx-ax)*(cy-ay)-(by-ay)*(cx-ax);
        if(fabsf(det)<1e-7f)return;
        float dx1=(cy-ay)/det,dy1=(ax-cx)/det,dx2=(ay-by)/det,dy2=(bx-ax)/det;
        // Scanline clipping also keeps the cost of very oblique faces low.
        for(int y=iy;y<=fy;y++){
            float start1=(ix-ax)*dx1+(y-ay)*dy1, start2=(ix-ax)*dx2+(y-ay)*dy2;
            int addr=y*w+ix;
            for(int x=ix;x<=fx;x++,addr++){
                float q1=start1+(x-ix)*dx1,q2=start2+(x-ix)*dx2,q0=1.f-q1-q2;
                if(min(q0,min(q1,q2)) < -1e-5f)continue;
                if(SHADOW){
                    float depth=pa.z*q0+pb.z*q1+pc.z*q2;
                    shad[addr]=max(shad[addr],depth);
                    continue;
                }
                float inv=q0*a.q+q1*b.q+q2*c.q;
                if(inv<=z[addr])continue;
                z[addr]=inv; id[addr]=uint8_t(m);
                if(!color)continue;
                float f=1.f/inv;
                V col=(a.c*q0+b.c*q1+c.c*q2)*f;
                V p=(aa.p*(a.q*q0)+bb.p*(b.q*q1)+cc.p*(c.q*q2))*f;
                if(m==7){
                    // light maple work surface
                    float t=.055f*p.y+.007f*p.x+1.2f*sinf(.0041f*p.x+.003f*p.y)+.55f*sinf(p.y*.027f);
                    float g=sinf(2.64f*t+.6f*sinf(t*8))*.026f+.016f*sinf(t*16.f)+.008f*sinf(t*42.f)+.017f*cosf(t*4.5f);
                    col=col*(1.f+g);
                }
                auto *s=&rgb[3*addr];s[0]=srgb(col.x);s[1]=srgb(col.y);s[2]=srgb(col.z);
            }
        }
    }
    void visibility(uint8_t* occlusion)const{
        // Filtered percentage-closer shadows and small screen space contact shadows.
        constexpr float taps[][2]={{0,0},{.92f,.24f},{-.78f,.56f},{-.08f,-.95f},{.20f,.57f},{-.37f,-.39f},{.55f,-.39f},{-.26f,.14f}};
        for(int y=0;y<height;y++)for(int x=0;x<width;x++){
            int q=width*y+x;
            if(!id[q])continue;
            float depth=1/z[q];
            float fx=(x-cam.cx)/cam.focal, fy=(y-cam.cy)/cam.focal;
            float rr=fx*fx+fy*fy,k=1;
            if(cam.k1)for(int j=0;j<4;j++){float r=rr*k*k;k=1.f/(1+cam.k1*r+cam.k2*r*r);}
            V pos=cam.o+(cam.f+cam.r*(k*fx)+cam.d*(k*fy))*depth;
            V uv=shadow(pos);
            float shade=0,ao=0;
            int u=int(uv.x+.5f),v=int(uv.y+.5f);
            if(u>=11&&v>=11&&u<S-11&&v<S-11){
                float layer=shad[v*S+u]-pos.z;
                float rad=min(10.f,1.75f+.125f*max(0.f,layer));
                for(auto &d:taps){
                    int l=int(uv.x+rad*d[0]+.5f),b=int(uv.y+rad*d[1]+.5f);
                    float dz=shad[b*S+l]-pos.z;
                    if(dz>2.f+rad*.6f)shade+=1.f/(1.f+.006f*dz);
                }
            }
            for(auto &d:taps){
                int i=int(x+6*d[0]+.5f),j=int(y+6*d[1]+.5f);
                if(i<0||j<0||i>=width||j>=height)continue;
                float zi=z[j*width+i];
                if(zi>z[q]){float h=depth-1/zi;if(h>1.f&&h<30)ao+=(30-h)/30;}
            }
            float dark=(shade*.037f+ao*.025f)*(id[q]==1?.55f:1.f);
            occlusion[q]=srgb(255.f*dark);
        }
    }
};
}
extern "C" void raster(int w,int h,const float* camera,int nv,const float *verts,int nf,const int *faces,
                       float*depth,uint8_t*id,uint8_t*rgb,uint8_t*occ,int color){
    auto v=reinterpret_cast<const Vertex*>(verts);
    Renderer r(w,h,*reinterpret_cast<const Camera*>(camera),depth,id,rgb,color);
    r.project(v,nv);
    if(color){
        r.shad.assign(S*S,-1000.f);
        for(int i=0;i<nf;i++)r.tri<true>(v,faces+3*i);
    }
    for(int i=0;i<nf;i++)r.tri<false>(v,faces+3*i);
    if(color)r.visibility(occ);
}
