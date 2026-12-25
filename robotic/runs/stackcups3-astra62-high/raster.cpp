#include <algorithm>
#include <cmath>
#include <cstdint>
// Screen-space triangles with a depth buffer. Shared by the video and mask passes.
extern "C" void raster(const float* verts,const int* faces,int nfaces,int width,int height,float* depth,uint8_t* id,uint8_t* rgb,int part,int color) {
    for(int f=0;f<nfaces;f++) {
        const float *a=verts+6*faces[3*f], *b=verts+6*faces[3*f+1], *c=verts+6*faces[3*f+2];
        if(std::min({a[2],b[2],c[2]})<0.015f) continue;
        int xl=std::max(0,int(std::ceil(std::min({a[0],b[0],c[0]}))));
        int xr=std::min(width-1,int(std::floor(std::max({a[0],b[0],c[0]}))));
        int yl=std::max(0,int(std::ceil(std::min({a[1],b[1],c[1]}))));
        int yr=std::min(height-1,int(std::floor(std::max({a[1],b[1],c[1]}))));
        if(xl>xr||yl>yr) continue;
        float dx=b[0]-a[0], dy=b[1]-a[1], ex=c[0]-a[0], ey=c[1]-a[1];
        float det=dx*ey-dy*ex;
        if(std::abs(det)<1.e-6f) continue;
        float ux=ey/det,uy=-ex/det,vx=-dy/det,vy=dx/det;
        float ia=1/a[2],ib=1/b[2],ic=1/c[2]; float dz=ib-ia,ez=ic-ia;
        for(int y=yl;y<=yr;y++) {
            float u=(xl-a[0])*ux+(y-a[1])*uy,v=(xl-a[0])*vx+(y-a[1])*vy;
            for(int x=xl;x<=xr;x++,u+=ux,v+=vx) {
                if(u<-.0001f||v<-.0001f||u+v>1.0001f) continue;
                int i=y*width+x;
                float z=1/(ia+u*dz+v*ez);
                if(z>=depth[i]) continue;
                depth[i]=z;id[i]=part;
                if(color) for(int k=0;k<3;k++) rgb[3*i+k]=std::clamp(a[3+k]+z*(ib*u*(b[3+k]-a[3+k])+ic*v*(c[3+k]-a[3+k])),0.f,255.f);
            }
        }
    }
}
