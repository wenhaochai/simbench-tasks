/* tiny z-buffer rasteriser: z = depth, id = object class */
#include <math.h>
void tris(int W,int H,float*zb,float*rgb,unsigned char*id,int n,const double*p,const float*c,const unsigned char*ids){
  for(int t=0;t<n;t++){const double*a=p+9*t,*b=a+3,*d=a+6;if(a[2]<.03||b[2]<.03||d[2]<.03)continue;
    double A=(b[0]-a[0])*(d[1]-a[1])-(b[1]-a[1])*(d[0]-a[0]);if(fabs(A)<1e-9)continue;
    int x0=fmax(0,ceil(fmin(a[0],fmin(b[0],d[0])))),x1=fmin(W-1,floor(fmax(a[0],fmax(b[0],d[0]))));
    int y0=fmax(0,ceil(fmin(a[1],fmin(b[1],d[1])))),y1=fmin(H-1,floor(fmax(a[1],fmax(b[1],d[1]))));
    for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
      double w1=((x-a[0])*(d[1]-a[1])-(y-a[1])*(d[0]-a[0]))/A,w2=((b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]))/A,w0=1-w1-w2;
      if(w0<-1e-9||w1<-1e-9||w2<-1e-9)continue;
      float z=1/(w0/a[2]+w1/b[2]+w2/d[2]);int q=y*W+x;
      if(z<zb[q]){zb[q]=z;id[q]=ids[t];if(rgb)for(int k=0;k<3;k++)rgb[3*q+k]=w0*c[9*t+k]+w1*c[9*t+3+k]+w2*c[9*t+6+k];}}}
}
void beads(int W,int H,float*zb,float*rgb,unsigned char*id,int n,const double*p,const double*rx,const double*ry,double r,const float*c,int bid){
  for(int i=0;i<n;i++){double u=p[3*i],v=p[3*i+1],z=p[3*i+2];if(z<.03)continue;
    int x0=fmax(0,ceil(u-rx[i])),x1=fmin(W-1,floor(u+rx[i])),y0=fmax(0,ceil(v-ry[i])),y1=fmin(H-1,floor(v+ry[i]));
    for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){double a=(x-u)/rx[i],b=(y-v)/ry[i],q2=a*a+b*b;if(q2>1)continue;
      double h=sqrt(1-q2);float zz=z-r*h;int q=y*W+x;
      if(zz<zb[q]){zb[q]=zz;id[q]=bid;if(rgb){double s=.76+.34*(h*.8-a*.25-b*.45);double sp=pow(fmax(0,h*.85-a*.3-b*.4),24)*60;
        for(int k=0;k<3;k++)rgb[3*q+k]=fmin(255,c[3*i+k]*s+sp);}}}}
}
