// Triangle rasteriser (z-buffer) used for masks and for the rendered videos. The band physics is in band.c
#include <math.h>
#include <string.h>
// V: per-vertex u,v,depth (already projected)  T: triangles  id: per-triangle label  C: per-vertex shaded rgb
void raster(int W,int H,int nt,const double*V,const int*T,const int*id,const float*C,float*zb,int*ib,float*cb){
  for(int t=0;t<nt;t++){
    const double*a=V+3*T[3*t],*b=V+3*T[3*t+1],*c=V+3*T[3*t+2];
    if(a[2]<.01||b[2]<.01||c[2]<.01) continue;
    double x0=fmin(a[0],fmin(b[0],c[0])),x1=fmax(a[0],fmax(b[0],c[0])),y0=fmin(a[1],fmin(b[1],c[1])),y1=fmax(a[1],fmax(b[1],c[1]));
    if(x1<0||y1<0||x0>W-1||y0>H-1) continue;
    int i0=x0<0?0:(int)ceil(x0),i1=x1>W-1?W-1:(int)floor(x1),j0=y0<0?0:(int)ceil(y0),j1=y1>H-1?H-1:(int)floor(y1);
    double A=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]); if(fabs(A)<1e-12) continue;
    for(int j=j0;j<=j1;j++)for(int i=i0;i<=i1;i++){
      double w1=((i-a[0])*(c[1]-a[1])-(j-a[1])*(c[0]-a[0]))/A,w2=((b[0]-a[0])*(j-a[1])-(b[1]-a[1])*(i-a[0]))/A,w0=1-w1-w2;
      if(w0<-1e-9||w1<-1e-9||w2<-1e-9) continue;
      double iz=w0/a[2]+w1/b[2]+w2/c[2],z=1/iz; int k=j*W+i;
      if(z<zb[k]){zb[k]=z;ib[k]=id[t];
        if(cb){double p0=w0/a[2]*z,p1=w1/b[2]*z,p2=w2/c[2]*z;for(int q=0;q<3;q++)cb[3*k+q]=p0*C[3*T[3*t]+q]+p1*C[3*T[3*t+1]+q]+p2*C[3*T[3*t+2]+q];}}
    }}
}
