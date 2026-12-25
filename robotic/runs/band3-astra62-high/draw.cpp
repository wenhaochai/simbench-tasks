#include <algorithm>
#include <cmath>
#include <cstdint>
struct Point {
    float x,y,z;
};
// Rasterize in calibrated image space. All meshes share one depth buffer.
extern "C" void draw(int W,int H,float* depth,uint8_t* ids,uint8_t* im,int obj,int triangles,const int* indices,const Point* p,const Point* color){
 for(int j=0;j<triangles;j++){
    int ia=indices[3*j],ib=indices[3*j+1],ic=indices[3*j+2];
    Point a=p[ia],b=p[ib],c=p[ic];
    if(std::min({a.z,b.z,c.z})<.012f)continue;
    int x0=std::max(0,int(ceilf(std::min({a.x,b.x,c.x})))),x1=std::min(W-1,int(floorf(std::max({a.x,b.x,c.x}))));
    int y0=std::max(0,int(ceilf(std::min({a.y,b.y,c.y})))),y1=std::min(H-1,int(floorf(std::max({a.y,b.y,c.y}))));
    if(x1<x0||y1<y0)continue;
    float xx=b.x-a.x,xy=c.x-a.x,yx=b.y-a.y,yy=c.y-a.y,d=xx*yy-xy*yx;
    if(fabsf(d)<1.e-7)continue;
    float u1=yy/d,v1=-yx/d,u2=-xy/d,v2=xx/d;
    for(int y=y0;y<=y1;y++){
        float u=(x0-a.x)*u1+(y-a.y)*u2,v=(x0-a.x)*v1+(y-a.y)*v2;
        int index=y*W+x0;
        for(int x=x0;x<=x1;x++,index++,u+=u1,v+=v1){
            float w=1-u-v;
            if(u<-.0001f||v<-.0001f||w<-.0001f)continue;
            float z=w*a.z+u*b.z+v*c.z;
            if(z>=depth[index])continue;
            depth[index]=z;
            ids[index]=obj;
            if(im)for(int k=0;k<3;k++)im[3*index+k]=uint8_t(std::clamp(w*((&color[ia].x)[k])+u*((&color[ib].x)[k])+v*((&color[ic].x)[k]),0.f,255.f));
        }
    }
 }
}

// Compare the visible surface of the camera with an orthographic light view.
// Direction coefficients include pixels per metre on the first two axes.
extern "C" void shadow_mask(int pixels,int size,const float* depth,const Point* dirs,
        const Point* origin,const float* light,float* shade){
    for(int i=0;i<pixels;i++){
        float d=depth[i];
        if(d>3)continue;
        float px=origin->x+dirs[i].x*d,py=origin->y+dirs[i].y*d;
        int x=int(px+.5f), y=int(py+.5f);
        if(x<4 || x>=size-4 || y<4 || y>=size-4)continue;
        float z=origin->z+dirs[i].z*d;
        const float* tile=light+y*size+x;
        float distance=z-*tile;
        int r=distance>.035f?3:1;
        float occluded=0;
        for(int yy=-r;yy<=r;yy+=r)for(int xx=-r;xx<=r;xx+=r){
            float gap=z-tile[yy*size+xx];
            occluded+=std::clamp((gap-.0018f)*550.f,0.f,1.f);
        }
        shade[i]=occluded/9.f;
    }
}
