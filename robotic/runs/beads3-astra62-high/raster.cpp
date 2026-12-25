#include <cmath>
#include <algorithm>
#include <vector>
#include <cstdint>

// Rasterize colored surface samples with a depth buffer. Each sample covers
// one small rounded voxel. The depth buffer is shared by both robot arms.
extern "C" void splat(int n,const float *point,const uint8_t *color,const double *R,const double *T,const double *intr,float size,int w,int h,uint8_t *im,float *depth){
    for(int i=0;i<n;i++){
        const float *p=point+3*i;
        float x=T[0]+R[0]*p[0]+R[1]*p[1]+R[2]*p[2];
        float y=T[1]+R[3]*p[0]+R[4]*p[1]+R[5]*p[2];
        float z=T[2]+R[6]*p[0]+R[7]*p[1]+R[8]*p[2];
        if(z<.04f)continue;
        float u=x/z*intr[0]+intr[2],v=y/z*intr[1]+intr[3];
        float rx=std::min(45.f,float(intr[0]*size/z)*std::sqrt(1+x*x/(z*z))+.3f);
        float ry=std::min(50.f,float(intr[1]*size/z)*std::sqrt(1+y*y/(z*z))+.3f);
        int xmin=std::max(0,int(std::ceil(u-rx))),xmax=std::min(w-1,int(std::floor(u+rx)));
        int ymin=std::max(0,int(std::ceil(v-ry))),ymax=std::min(h-1,int(std::floor(v+ry)));
        for(int j=ymin;j<=ymax;j++){
            float dy=(j-v)/ry,lim=1-dy*dy;
            for(int k=xmin;k<=xmax;k++){
                float dx=(k-u)/rx;
                if(dx*dx>lim)continue;
                int idx=j*w+k;if(z>=depth[idx])continue;depth[idx]=z;
                for(int c=0;c<3;c++) im[3*idx+c]=color[3*i+c];
            }
        }
    }
}
// Grain impostors use an ellipsoidal screen footprint and a spherical front
// surface. Grain-scale shading and the depth test are evaluated per sample.
extern "C" void grain_image(int n,const float *point,const float *radii,const uint8_t *col,const double *intr,float scale,int w,int h,uint8_t *im,float *depth){
    for(int i=0;i<n;i++){
        const float *p=point+3*i;float z=p[2],r=radii[i]*scale;
        if(z<.04f)continue;
        float u=p[0]/z*intr[0]+intr[2],v=p[1]/z*intr[1]+intr[3];
        float rx=intr[0]*r/z*std::sqrt(1+p[0]*p[0]/(z*z))+.18f;
        float ry=intr[1]*r/z*std::sqrt(1+p[1]*p[1]/(z*z))+.18f;
        int xmin=std::max(0,int(std::ceil(u-rx))),xmax=std::min(w-1,int(std::floor(u+rx)));
        int ymin=std::max(0,int(std::ceil(v-ry))),ymax=std::min(h-1,int(std::floor(v+ry)));
        unsigned hash=(i+1)*2654435761u;float fleck=(int(hash>>26)-31)*.0015f;
        for(int j=ymin;j<=ymax;j++)for(int k=xmin;k<=xmax;k++){
            float dx=(k-u)/rx,dy=(j-v)/ry,q=1-dx*dx-dy*dy;
            if(q<0)continue;
            float nz=std::sqrt(q),d=z-r*nz;int idx=j*w+k;
            if(d>=depth[idx])continue;
            depth[idx]=d;float light=.88f+.21f*std::max(0.f,float(dx*intr[4]+dy*intr[5]-nz*intr[6]))+fleck;
            for(int c=0;c<3;c++)im[3*idx+c]=std::clamp(int(light*col[3*i+c]+.5f),0,255);
        }
    }
}
extern "C" void triangles(int nf,const int *face,const float *verts,const uint8_t *color,int w,int h,uint8_t *im,float *depth){
    for(int i=0;i<nf;i++){
        int a=face[3*i],b=face[3*i+1],c=face[3*i+2];const float *p=verts+3*a,*q=verts+3*b,*r=verts+3*c;
        if(std::min({p[2],q[2],r[2]})<.035f)continue;
        int minx=std::max(0,int(std::ceil(std::min({p[0],q[0],r[0]})))),maxx=std::min(w-1,int(std::floor(std::max({p[0],q[0],r[0]}))));
        int miny=std::max(0,int(std::ceil(std::min({p[1],q[1],r[1]})))),maxy=std::min(h-1,int(std::floor(std::max({p[1],q[1],r[1]}))));
        float ax=q[0]-p[0],ay=q[1]-p[1],bx=r[0]-p[0],by=r[1]-p[1],det=ax*by-ay*bx;
        if(std::abs(det)<1.e-6f)continue;
        for(int y=miny;y<=maxy;y++)for(int x=minx;x<=maxx;x++){
            float dx=x-p[0],dy=y-p[1];float v=(dx*by-dy*bx)/det,wc=(ax*dy-ay*dx)/det,u=1-v-wc;
            if(std::min({u,v,wc})<-.00001f)continue;
            float z=1/(u/p[2]+v/q[2]+wc/r[2]);int j=y*w+x;if(z>=depth[j])continue;
            depth[j]=z;for(int k=0;k<3;k++)im[3*j+k]=std::clamp(int(u*color[3*a+k]+v*color[3*b+k]+wc*color[3*c+k]),0,255);
        }
    }
}
