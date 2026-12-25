// Small software rasteriser: z-buffered triangles with perspective-correct attributes.
#include <math.h>
#include <stdint.h>
// xyz: per vertex image x, image y, depth along camera axis (m). tri: vertex indices. Output: depth buffer, triangle id buffer, barycentrics
void raster(int nt, const double* v, const int32_t* tri, int W, int H, float* zb, int32_t* ib, float* bb){
  for(int t=0;t<nt;t++){
    const double *a=v+3*tri[3*t],*b=v+3*tri[3*t+1],*c=v+3*tri[3*t+2];
    if(a[2]<0.02||b[2]<0.02||c[2]<0.02) continue;
    double x0=fmin(a[0],fmin(b[0],c[0])),x1=fmax(a[0],fmax(b[0],c[0])),y0=fmin(a[1],fmin(b[1],c[1])),y1=fmax(a[1],fmax(b[1],c[1]));
    if(!(x1>=0&&y1>=0&&x0<W&&y0<H)) continue;
    int ix0=x0<0?0:(int)ceil(x0),ix1=x1>W-1?W-1:(int)floor(x1),iy0=y0<0?0:(int)ceil(y0),iy1=y1>H-1?H-1:(int)floor(y1);
    double A=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]); if(fabs(A)<1e-12) continue;
    double ia=1/a[2],ib_=1/b[2],ic=1/c[2];
    for(int y=iy0;y<=iy1;y++) for(int x=ix0;x<=ix1;x++){
      double w1=((x-a[0])*(c[1]-a[1])-(y-a[1])*(c[0]-a[0]))/A, w2=((b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]))/A, w0=1-w1-w2;
      if(w0<-1e-9||w1<-1e-9||w2<-1e-9) continue;
      double iz=w0*ia+w1*ib_+w2*ic; float z=(float)(1/iz); int k=y*W+x;
      if(z<zb[k]){ zb[k]=z; ib[k]=t; bb[3*k]=(float)(w0*ia*z); bb[3*k+1]=(float)(w1*ib_*z); bb[3*k+2]=(float)(w2*ic*z);}
    }
  }
}
