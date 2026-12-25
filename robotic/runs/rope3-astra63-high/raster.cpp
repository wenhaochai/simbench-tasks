#include <cmath>
#include <algorithm>
#include <vector>
using namespace std;
struct Vertex {float x,y,z,b,g,r,id;};
extern "C" void draw(int nv,int nf,const float* v,const int* indices,float *cam,int scale,unsigned char *dst,float *depth){
    int W=640*scale,H=480*scale;
    vector<Vertex> verts(nv);
    for(int i=0;i<nv;i++,v+=10){
        float x=v[0]-cam[0],y=v[1]-cam[1],z=v[2]-cam[2];
        float Z=cam[9]*x+cam[10]*y+cam[11]*z;
        float X=(cam[3]*x+cam[4]*y+cam[5]*z)/Z,Y=(cam[6]*x+cam[7]*y+cam[8]*z)/Z;
        float f=cam[12]*(1+cam[13]*(X*X+Y*Y));
        float u=(X*f+cam[14]+.5f)*scale-.5f, w=(Y*f+cam[15]+.5f)*scale-.5f;
        float nx=v[3],ny=v[4],nz=v[5];
        float eye=-(x*nx+y*ny+z*nz)/sqrtf(x*x+y*y+z*z+1);
        float diffuse=clamp(.38f*nx-.52f*ny+.76f*nz,-1.f,1.f);
        float fill=-.74f*nx+.58f*ny+.34f*nz;
        float brightness=.65f+.19f*max(0.f,diffuse)+.19f*max(0.f,fill)+.13f*max(0.f,eye)+.12f*nz;
        float spec=max(0.f,(eye+diffuse)*.5f);
        spec*=spec;spec*=spec;spec*=spec;spec*=spec;
        spec*=v[6]<110?49.f:18.f;
        float occl=1.f-.32f*max(0.f,1-v[2]*.078f);
        if(v[9]==1)brightness+=.045f;
        verts[i]={u,w,1.f/Z,occl*(brightness*v[6]+spec),occl*(brightness*v[7]+spec),occl*(brightness*v[8]+spec),v[9]};
    }
    for(int k=0;k<nf;k++,indices+=3){
        auto a=verts[indices[0]],b=verts[indices[1]],c=verts[indices[2]];
        if(min({a.z,b.z,c.z})<=0 ||max({a.z,b.z,c.z})>.05)continue;
        int x0=max(0,(int)ceilf(min({a.x,b.x,c.x}))),x1=min(W-1,(int)floorf(max({a.x,b.x,c.x})));
        int y0=max(0,(int)ceilf(min({a.y,b.y,c.y}))),y1=min(H-1,(int)floorf(max({a.y,b.y,c.y})));
        if(x1<x0||y1<y0)continue;
        float ax=b.x-a.x,ay=b.y-a.y,bx=c.x-a.x,by=c.y-a.y, det=ax*by-ay*bx;
        if(fabs(det)<1e-6)continue;
        ax/=det;ay/=det;bx/=det;by/=det;
        for(int j=y0;j<=y1;j++){
            float u=(x0-a.x)*by-(j-a.y)*bx,v=(j-a.y)*ax-(x0-a.x)*ay;
            for(int i=x0;i<=x1;i++,u+=by,v-=ay){
                if(u<-.0001f||v<-.0001f||u+v>1.0001f)continue;
                float w=1-u-v;int idx=j*W+i;
                float d=a.z*w+b.z*u+c.z*v;
                if(d<=depth[idx])continue;
                depth[idx]=d;unsigned char* p=dst+idx*4;
                p[0]=clamp(a.b*w+b.b*u+c.b*v,0.f,255.f);
                p[1]=clamp(a.g*w+b.g*u+c.g*v,0.f,255.f);
                p[2]=clamp(a.r*w+b.r*u+c.r*v,0.f,255.f);
                p[3]=a.id;
            }
        }
    }
}
