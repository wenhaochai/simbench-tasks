/* Tiny software rasteriser: depth-tested triangles and shaded spheres (pinhole camera, inputs in camera coords). */
#include <math.h>
void tris(int n,const float *P /*n x 3 x 3*/,const float *col /*n x 3*/,const int *id,float f,int W,int H,float *z,unsigned char *rgb,int *ids){
    for(int t=0;t<n;t++){
        const float *q=P+9*t; float u[3],v[3],iz[3];
        if(q[2]<0.02f||q[5]<0.02f||q[8]<0.02f) continue;
        for(int k=0;k<3;k++){iz[k]=1.f/q[3*k+2];u[k]=f*q[3*k]*iz[k]+W/2;v[k]=f*q[3*k+1]*iz[k]+H/2;}
        float den=(v[1]-v[2])*(u[0]-u[2])+(u[2]-u[1])*(v[0]-v[2]); if(fabsf(den)<1e-9f) continue;
        float x0=fminf(u[0],fminf(u[1],u[2])),x1=fmaxf(u[0],fmaxf(u[1],u[2])),y0=fminf(v[0],fminf(v[1],v[2])),y1=fmaxf(v[0],fmaxf(v[1],v[2]));
        int a=x0<0?0:(int)x0,b=x1>W-1?W-1:(int)x1+1,c=y0<0?0:(int)y0,d=y1>H-1?H-1:(int)y1+1; if(b>W-1)b=W-1; if(d>H-1)d=H-1;
        for(int y=c;y<=d;y++)for(int x=a;x<=b;x++){
            float l0=((v[1]-v[2])*(x-u[2])+(u[2]-u[1])*(y-v[2]))/den, l1=((v[2]-v[0])*(x-u[2])+(u[0]-u[2])*(y-v[2]))/den, l2=1-l0-l1;
            if(l0<-1e-4f||l1<-1e-4f||l2<-1e-4f) continue;
            float dz=1.f/(l0*iz[0]+l1*iz[1]+l2*iz[2]); int p=y*W+x;
            if(dz<z[p]){z[p]=dz;ids[p]=id[t];for(int k=0;k<3;k++)rgb[3*p+k]=(unsigned char)col[3*t+k];}
        }
    }
}
void spheres(int n,const float *C /*n x 3*/,const float *col,float r,int id,const float *light,float f,int W,int H,float *z,unsigned char *rgb,int *ids){
    for(int i=0;i<n;i++){
        const float *c=C+3*i; if(c[2]<0.05f) continue;
        float u=f*c[0]/c[2]+W/2,v=f*c[1]/c[2]+H/2,R=f*r/c[2];
        int a=(int)floorf(u-R),b=(int)ceilf(u+R),d=(int)floorf(v-R),e=(int)ceilf(v+R);
        if(a<0)a=0; if(d<0)d=0; if(b>W-1)b=W-1; if(e>H-1)e=H-1;
        for(int y=d;y<=e;y++)for(int x=a;x<=b;x++){
            float sx=(x-u)/R,sy=(y-v)/R,s2=sx*sx+sy*sy; if(s2>1) continue;
            float nz=sqrtf(1-s2),dz=c[2]-r*nz; int p=y*W+x;
            if(dz<z[p]){
                z[p]=dz;ids[p]=id;
                float sh=sx*light[0]+sy*light[1]+nz*light[2]; if(sh<0)sh=0; sh=0.55f+0.55f*sh;
                for(int k=0;k<3;k++){float q=col[3*i+k]*sh;rgb[3*p+k]=q>255?255:(unsigned char)q;}
            }
        }
    }
}
