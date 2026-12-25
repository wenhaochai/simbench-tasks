/* Perspective-correct triangle rasterization, with a common depth and object-ID buffer. */
#include <math.h>
#include <stdint.h>
#include <float.h>
void draw(int w,int h,int n,const float *vertices,const int32_t *faces,const float *uv,
          const float *colors,const int32_t *ids,const uint8_t *atlas,int tw,int th,
          float *depth,uint8_t *label,uint8_t *rgb,int paint,const int32_t *clip) {
    for(int i=0;i<n;i++) {
        const int32_t *face=faces+3*i;
        const float *a=vertices+3*face[0], *b=vertices+3*face[1], *c=vertices+3*face[2];
        if(a[2]<=0 || b[2]<=0 || c[2]<=0) continue;
        float x1=b[0]-a[0], y1=b[1]-a[1], x2=c[0]-a[0], y2=c[1]-a[1];
        float det=x1*y2-y1*x2;
        if(fabsf(det)<1e-7f)continue;
        if(fminf(a[0],fminf(b[0],c[0]))>clip[2] || fmaxf(a[0],fmaxf(b[0],c[0]))<clip[0] ||
           fminf(a[1],fminf(b[1],c[1]))>clip[3] || fmaxf(a[1],fmaxf(b[1],c[1]))<clip[1]) continue;
        int lx=fmaxf(clip[0],ceilf(fminf(a[0],fminf(b[0],c[0]))));
        int ly=fmaxf(clip[1],ceilf(fminf(a[1],fminf(b[1],c[1]))));
        int hx=fminf(clip[2],floorf(fmaxf(a[0],fmaxf(b[0],c[0]))));
        int hy=fminf(clip[3],floorf(fmaxf(a[1],fmaxf(b[1],c[1]))));
        const float *tex=uv+6*i,*color=colors+3*i;
        for(int y=ly;y<=hy;y++)for(int x=lx;x<=hx;x++) {
            float u=((x-a[0])*y2-(y-a[1])*x2)/det;
            float v=(x1*(y-a[1])-y1*(x-a[0]))/det, s=1-u-v;
            if(u<-.00001f || v<-.00001f || s<-.00001f)continue;
            float z=s*a[2]+u*b[2]+v*c[2]; int idx=y*w+x;
            if(z<depth[idx])continue;
            depth[idx]=z;label[idx]=ids[i];if(!paint)continue;
            if(tex[0]<0 || !atlas){for(int k=0;k<3;k++)rgb[3*idx+k]=(uint8_t)fminf(255,color[k]);continue;}
            float xx=(tex[0]*s*a[2]+tex[2]*u*b[2]+tex[4]*v*c[2])/z;
            float yy=(tex[1]*s*a[2]+tex[3]*u*b[2]+tex[5]*v*c[2])/z;
            xx=fmaxf(0,fminf(tw-1.001f,xx));yy=fmaxf(0,fminf(th-1.001f,yy));
            int ix=(int)xx,iy=(int)yy;xx-=ix;yy-=iy;
            const uint8_t *p=atlas+3*(iy*tw+ix);
            for(int k=0;k<3;k++) {
                float val=(p[k]*(1-xx)+p[3+k]*xx)*(1-yy)+(p[3*tw+k]*(1-xx)+p[3*tw+3+k]*xx)*yy;
                rgb[3*idx+k]=(uint8_t)fminf(255,val*color[k]);
            }
        }
    }
}
