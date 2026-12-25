/* Small software renderer: z-buffered triangles (interpolated colour) and shaded spheres. */
#include <math.h>
#include <string.h>
/* v: nv x 3 (pixel u, pixel v, depth); c: nv x 3 colour; f: nt x 3; id: per triangle; W x H buffers: col float x3, z float, ids int */
void tris(int nt,const int*f,const float*v,const float*c,const int*id,int W,int H,float*col,float*zb,int*ib,float znear){
  for(int t=0;t<nt;t++){const float*a=v+3*f[3*t],*b=v+3*f[3*t+1],*d=v+3*f[3*t+2];
    if(a[2]<znear||b[2]<znear||d[2]<znear)continue;
    float mnx=fminf(a[0],fminf(b[0],d[0])),mxx=fmaxf(a[0],fmaxf(b[0],d[0])),mny=fminf(a[1],fminf(b[1],d[1])),mxy=fmaxf(a[1],fmaxf(b[1],d[1]));
    if(mxx<0||mxy<0||mnx>W-1||mny>H-1)continue;
    int x0=(int)fmaxf(0,ceilf(mnx)),x1=(int)fminf(W-1,floorf(mxx)),y0=(int)fmaxf(0,ceilf(mny)),y1=(int)fminf(H-1,floorf(mxy));
    float A=(b[0]-a[0])*(d[1]-a[1])-(b[1]-a[1])*(d[0]-a[0]);if(fabsf(A)<1e-9f)continue;float iA=1/A,ia=1/a[2],ibz=1/b[2],idz=1/d[2];
    const float*ca=c+3*f[3*t],*cb=c+3*f[3*t+1],*cd=c+3*f[3*t+2];
    for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
      float w1=((x-a[0])*(d[1]-a[1])-(y-a[1])*(d[0]-a[0]))*iA,w2=((b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]))*iA,w0=1-w1-w2;
      if(w0<-1e-5f||w1<-1e-5f||w2<-1e-5f)continue;float z=1/(w0*ia+w1*ibz+w2*idz);int p=y*W+x;
      if(z<zb[p]){zb[p]=z;ib[p]=id[t];for(int k=0;k<3;k++)col[3*p+k]=(w0*ca[k]*ia+w1*cb[k]*ibz+w2*cd[k]*idz)*z;}}}
}
/* s: n x 6 (u, v, depth, radius u px, radius v px, radius m); c: n x 3 colour; L: light direction in camera axes (right, down, forward) */
void spheres(int n,const float*s,const float*c,const float*L,int idv,int W,int H,float*col,float*zb,int*ib,float amb){
  for(int i=0;i<n;i++){const float*a=s+6*i;if(a[2]<=0.01f)continue;float ru=a[3],rv=a[4];
    int x0=(int)fmaxf(0,ceilf(a[0]-ru)),x1=(int)fminf(W-1,floorf(a[0]+ru)),y0=(int)fmaxf(0,ceilf(a[1]-rv)),y1=(int)fminf(H-1,floorf(a[1]+rv));
    for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){float nx=(x-a[0])/ru,ny=(y-a[1])/rv,q=nx*nx+ny*ny;if(q>1)continue;float nz=-sqrtf(1-q);
      float z=a[2]+nz*a[5];int p=y*W+x;if(z>=zb[p])continue;zb[p]=z;ib[p]=idv;
      float d=-(nx*L[0]+ny*L[1]+nz*L[2]);if(d<0)d=0;float h=d*d;h*=h;h*=h;h*=h;float e=amb+(1-amb)*d;for(int k=0;k<3;k++)col[3*p+k]=c[3*i+k]*e+55*h;}}
}
