// Small, single-threaded triangle rasterizer. Pixel centers are integral in
// the calibrated camera. The ID image uses the same z test as the RGB views.
#include <algorithm>
#include <cmath>
#include <cstdint>
using namespace std;
struct Vertex { float x,y,z,u,v; };
struct Paint {float b,g,r,tex,id;};
extern "C" void draw(int w,int h,int n,const Vertex *v,const Paint *pa,
                     float *depth,uint8_t *ids,uint8_t *rgb,int stride,const uint8_t *tex,int shade){
    for (int i=0;i<n;i++) {
        Vertex a=v[3*i],b=v[3*i+1],c=v[3*i+2];
        if (a.z<=0 || b.z<=0 || c.z<=0) continue;
        int x0=max(0,(int)ceilf(min({a.x,b.x,c.x}))),x1=min(w-1,(int)floorf(max({a.x,b.x,c.x})));
        int y0=max(0,(int)ceilf(min({a.y,b.y,c.y}))),y1=min(h-1,(int)floorf(max({a.y,b.y,c.y})));
        if(x1<x0 || y1<y0)continue;
        float bx=b.x-a.x,by=b.y-a.y,cx=c.x-a.x,cy=c.y-a.y;
        float det=bx*cy-by*cx;
        if(fabsf(det)<.00001)continue;
        float ibx=cy/det,iby=-cx/det,icx=-by/det,icy=bx/det;
        float iz1=1/a.z,iz2=1/b.z,iz3=1/c.z;
        Paint p=pa[i];
        for(int y=y0;y<=y1;y++){
            int idx=y*w+x0;
            float db=iby*(y-a.y),dc=icy*(y-a.y);
            for(int x=x0;x<=x1;x++,idx++){
                float t=ibx*(x-a.x)+db, s=icx*(x-a.x)+dc, r=1-t-s;
                if(t<-.00004f || s<-.00004f || r<-.00004f)continue;
                float rr=r*iz1,tt=t*iz2,ss=s*iz3;
                float z=1.f/(rr+tt+ss);
                if(z>=depth[idx])continue;
                depth[idx]=z;ids[idx]=uint8_t(p.id);
                if(!shade)continue;
                auto *dst=rgb+3*idx;
                if(p.tex>0){
                    float u=(rr*a.u+tt*b.u+ss*c.u)*z;
                    float l=(rr*a.v+tt*b.v+ss*c.v)*z;
                    int ix=(int)u,iy=(int)l;
                    float fx=u-ix,fy=l-iy;
                    const uint8_t *src=tex+3*(ix+iy*stride);
                    for(int k=0;k<3;k++){
                        float q=(1-fx)*src[k]+fx*src[k+3];
                        float f=(1-fx)*src[k+3*stride]+fx*src[k+3*stride+3];
                        float mul=k==0?p.b:(k==1?p.g:p.r);
                        dst[k]=(uint8_t)clamp((q+(f-q)*fy)*mul,0.f,255.f);
                    }
                }else{dst[0]=(uint8_t)p.b;dst[1]=(uint8_t)p.g;dst[2]=(uint8_t)p.r;}
            }
        }
    }
}
