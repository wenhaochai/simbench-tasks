// Small software renderer: triangles + ellipsoids into depth / id / normal buffers, usable from camera and from lamp.
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
typedef float F;
// cam: R(9) row major world->cam, t(3), f, cx, cy
static inline void xf(const F*c,const F*p,F*o){for(int i=0;i<3;i++)o[i]=c[3*i]*p[0]+c[3*i+1]*p[1]+c[3*i+2]*p[2]+c[9+i];}
void clear_buf(int W,int H,F*z,int*id){for(int i=0;i<W*H;i++){z[i]=1e9f;id[i]=-1;}}
// triangles, T: nt*9 world coordinates, ids tid
void tris(const F*c,int W,int H,int nt,const F*T,const int*tid,F*z,int*id){
  F f=c[12],cx=c[13],cy=c[14];
  for(int t=0;t<nt;t++){F v[4][3],in[8][3];int n=0;
    for(int k=0;k<3;k++)xf(c,T+9*t+3*k,v[k]);
    const F zn=.02f; // near clip
    for(int k=0;k<3;k++){F*a=v[k],*b=v[(k+1)%3];if(a[2]>zn)memcpy(in[n++],a,12);
      if((a[2]>zn)!=(b[2]>zn)){F u=(zn-a[2])/(b[2]-a[2]);for(int d=0;d<3;d++)in[n][d]=a[d]+u*(b[d]-a[d]);n++;}}
    for(int k=1;k+1<n;k++){F*q[3]={in[0],in[k],in[k+1]};F x[3],y[3],w[3];for(int d=0;d<3;d++){w[d]=1/q[d][2];x[d]=f*q[d][0]*w[d]+cx;y[d]=f*q[d][1]*w[d]+cy;}
      F A=(x[1]-x[0])*(y[2]-y[0])-(x[2]-x[0])*(y[1]-y[0]);if(fabsf(A)<1e-6f)continue;
      F mx=fminf(x[0],fminf(x[1],x[2])),Mx=fmaxf(x[0],fmaxf(x[1],x[2])),my=fminf(y[0],fminf(y[1],y[2])),My=fmaxf(y[0],fmaxf(y[1],y[2]));
      if(mx>W||Mx<0||my>H||My<0)continue;int x0=mx<0?0:(int)ceilf(mx-.001f),x1=Mx>W-1?W-1:(int)floorf(Mx+.001f),y0=my<0?0:(int)ceilf(my-.001f),y1=My>H-1?H-1:(int)floorf(My+.001f);F iA=1/A;
      F a0=(y[1]-y[2])*iA,b0=(x[2]-x[1])*iA,a1=(y[2]-y[0])*iA,b1=(x[0]-x[2])*iA;
      for(int j=y0;j<=y1;j++)for(int i=x0;i<=x1;i++){F l0=a0*(i-x[2])+b0*(j-y[2]),l1=a1*(i-x[2])+b1*(j-y[2]),l2=1-l0-l1;
        if(l0<-1e-4f||l1<-1e-4f||l2<-1e-4f)continue;F zz=1/(l0*w[0]+l1*w[1]+l2*w[2]);int p=j*W+i;if(zz<z[p]){z[p]=zz;id[p]=tid[t];}}}}}
// ellipsoids: centre x, quaternion q (wxyz), semi axes ax (n*3); nrm (W*H*3, may be NULL) gets the world normal
void ells(const F*c,int W,int H,int n,const F*x,const F*q,const F*ax,int id0,F*z,int*id,F*nrm){
  F f=c[12],cx=c[13],cy=c[14];
  for(int e=0;e<n;e++){F p[3];xf(c,x+3*e,p);if(p[2]<.03f)continue;const F*a=ax+3*e;F rm=fmaxf(a[0],fmaxf(a[1],a[2]));
    F u=f*p[0]/p[2]+cx,v=f*p[1]/p[2]+cy,r=f*rm/(p[2]-rm)*1.08f+.6f;if(u+r<0||u-r>W-1||v+r<0||v-r>H-1)continue;
    const F*Q=q+4*e;F w=Q[0],X=Q[1],Y=Q[2],Z=Q[3];
    F B[9]={1-2*(Y*Y+Z*Z),2*(X*Y-w*Z),2*(X*Z+w*Y),2*(X*Y+w*Z),1-2*(X*X+Z*Z),2*(Y*Z-w*X),2*(X*Z-w*Y),2*(Y*Z+w*X),1-2*(X*X+Y*Y)};
    // body axes in camera coordinates scaled by 1/semi axis : M*d_cam -> unit sphere space
    F M[9];for(int k=0;k<3;k++)for(int d=0;d<3;d++)M[3*k+d]=(c[3*d]*B[k]+c[3*d+1]*B[3+k]+c[3*d+2]*B[6+k])/a[k];
    F o[3];for(int k=0;k<3;k++)o[k]=-(M[3*k]*p[0]+M[3*k+1]*p[1]+M[3*k+2]*p[2]);F oo=o[0]*o[0]+o[1]*o[1]+o[2]*o[2]-1;
    int x0=(int)ceilf(u-r),x1=(int)floorf(u+r),y0=(int)ceilf(v-r),y1=(int)floorf(v+r);if(x0<0)x0=0;if(y0<0)y0=0;if(x1>W-1)x1=W-1;if(y1>H-1)y1=H-1;
    for(int j=y0;j<=y1;j++){F dy=(j-cy)/f;for(int i=x0;i<=x1;i++){F dx=(i-cx)/f;
      F d0=M[0]*dx+M[1]*dy+M[2],d1=M[3]*dx+M[4]*dy+M[5],d2=M[6]*dx+M[7]*dy+M[8];F A=d0*d0+d1*d1+d2*d2,Bb=o[0]*d0+o[1]*d1+o[2]*d2,D=Bb*Bb-A*oo;if(D<0)continue;
      F s=(-Bb-sqrtf(D))/A;int k=j*W+i;if(s<=0||s>=z[k])continue;z[k]=s;id[k]=id0+e;
      if(nrm){F h[3]={o[0]+s*d0,o[1]+s*d1,o[2]+s*d2};F g[3];for(int d=0;d<3;d++)g[d]=B[3*d]*h[0]/a[0]+B[3*d+1]*h[1]/a[1]+B[3*d+2]*h[2]/a[2];
        F l=1/sqrtf(g[0]*g[0]+g[1]*g[1]+g[2]*g[2]);for(int d=0;d<3;d++)nrm[3*k+d]=g[d]*l;}}}}}
// lamp visibility of every pixel: PCF lookup of the world point (from depth z) in the lamp depth map
void visib(const F*c,int W,int H,const F*z,const F*lc,int LW,int LH,const F*lz,F bias,F rad,F*out){
  F f=c[12],cx=c[13],cy=c[14];static const F px[12]={-.326f,-.840f,-.696f,-.203f,.962f,.473f,.519f,.185f,.507f,.896f,-.322f,-.792f},py[12]={-.406f,-.074f,.457f,.621f,-.195f,-.480f,.767f,-.893f,.064f,.412f,-.933f,-.598f};
  for(int j=0;j<H;j++)for(int i=0;i<W;i++){int k=j*W+i;if(z[k]>1e8f){out[k]=1;continue;}
    F q[3]={(i-cx)/f*z[k]-c[9],(j-cy)/f*z[k]-c[10],z[k]-c[11]},p[3];for(int d=0;d<3;d++)p[d]=c[d]*q[0]+c[3+d]*q[1]+c[6+d]*q[2];
    F l[3];xf(lc,p,l);if(l[2]<=0){out[k]=1;continue;}F u=lc[12]*l[0]/l[2]+lc[13],v=lc[12]*l[1]/l[2]+lc[14];
    F s=0;for(int a=0;a<12;a++){int x=(int)(u+px[a]*rad+.5f),y=(int)(v+py[a]*rad+.5f);if(x<0||y<0||x>=LW||y>=LH){s+=1;continue;}s+=lz[y*LW+x]>l[2]-bias;}
    out[k]=s/12;}}
// ambient openness from the depth buffer (fraction of neighbours not in front)
void openness(int W,int H,const F*z,F f,F R,F*out){
  static const F dx[16]={1,.92f,.7f,.38f,0,-.38f,-.7f,-.92f,-1,-.92f,-.7f,-.38f,0,.38f,.7f,.92f},dy[16]={0,.38f,.7f,.92f,1,.92f,.7f,.38f,0,-.38f,-.7f,-.92f,-1,-.92f,-.7f,-.38f};
  for(int j=0;j<H;j++)for(int i=0;i<W;i++){int k=j*W+i;if(z[k]>1e8f){out[k]=1;continue;}F r=f*R/z[k],s=0;
    for(int a=0;a<16;a++){F q=r*(a%2?1.f:.5f);int x=(int)(i+dx[a]*q+.5f),y=(int)(j+dy[a]*q+.5f);if(x<0||y<0||x>=W||y>=H){continue;}
      F d=(z[k]-z[y*W+x])/R; if(d>.05f&&d<4.f)s+=d>1?1.f/(d*d):d;}
    out[k]=1-s/16;}}
#define IND .32f
// final colours. Static surfaces take their colour from the first camera image ("plate", c0) where that image saw them;
// new shadows darken it. Everything else is albedo * (ambient + lamp). bl = black level of the camera.
static inline F toe(F x,F b){return x-b+b*expf(-2.f*x/b);}
void shade(const F*c,int W,int H,const F*z,const int*id,const F*nrm,const F*vis,const F*vis0,const F*open,const F*open0,
  const F*lp,int nt,const F*tn,const F*tc,const uint8_t*tstat,int id0,const F*pc,
  const F*c0,int W0,int H0,const F*z0,const F*plate,const uint8_t*known,int samecam,F amb,F bl,F*out){
  // light that neighbouring peas pass on: mean lamp light on the peas within ~9 mm (summed-area tables)
  int W1=W+1;double*S=calloc((size_t)2*W1*(H+1),sizeof(double)),*N=S+(size_t)W1*(H+1);
  for(int j=0;j<H;j++){double a=0,b=0;for(int i=0;i<W;i++){int k=j*W+i;if(id[k]>=id0){a+=vis[k];b+=1;}S[(j+1)*W1+i+1]=S[j*W1+i+1]+a;N[(j+1)*W1+i+1]=N[j*W1+i+1]+b;}}
  for(int j=0;j<H;j++)for(int i=0;i<W;i++){int k=j*W+i;F*o=out+3*k;
    if(id[k]<0){if(samecam){int u=i*W0/W,v=j*H0/H;for(int d=0;d<3;d++)o[d]=plate[3*(v*W0+u)+d];}else{F g=1-.45f*j/H;o[0]=.115f*g;o[1]=.108f*g;o[2]=.100f*g;}continue;}
    F q[3]={(i-c[13])/c[12]*z[k]-c[9],(j-c[14])/c[12]*z[k]-c[10],z[k]-c[11]},p[3];for(int d=0;d<3;d++)p[d]=c[d]*q[0]+c[3+d]*q[1]+c[6+d]*q[2];
    F l[3]={lp[0]-p[0],lp[1]-p[1],lp[2]-p[2]};F ll=sqrtf(l[0]*l[0]+l[1]*l[1]+l[2]*l[2]);for(int d=0;d<3;d++)l[d]/=ll;F fall=1.7f*1.7f/(ll*ll);
    F e[3];for(int d=0;d<3;d++)e[d]=-(c[d]*c[9]+c[3+d]*c[10]+c[6+d]*c[11])-p[d];F el=1/sqrtf(e[0]*e[0]+e[1]*e[1]+e[2]*e[2]);for(int d=0;d<3;d++)e[d]*=el;
    int pea=id[k]>=id0;const F*n=pea?nrm+3*k:tn+3*id[k];F s=(n[0]*e[0]+n[1]*e[1]+n[2]*e[2])<0?-1:1;F nl=s*(n[0]*l[0]+n[1]*l[1]+n[2]*l[2]);
    if(pea){ // wrapped light: peas are translucent and lit by their neighbours
      F w=(nl+.8f)/1.8f;w=w<0?0:w;const F*a=pc+3*(id[k]-id0);F op=open[k],am=p[1]<.040f&&p[2]<.08f?2.f:1.15f; /* the white box reflects more light than the red tray */
      F E=am*(.20f*(.5f+.5f*n[2]*s)+.05f)*op+.80f*vis[k]*w*fall*(.55f+.45f*op);
      int R=(int)(c[12]*.009f/z[k])+1,x0=i-R<0?0:i-R,y0=j-R<0?0:j-R,x1=i+R+1>W?W:i+R+1,y1=j+R+1>H?H:j+R+1;
      #define BX(A) (A[y1*W1+x1]-A[y0*W1+x1]-A[y1*W1+x0]+A[y0*W1+x0])
      F vb=BX(S)/(BX(N)+1e-9),in=IND*vb*vb*fall*(.5f+.5f*op);static const F tint[3]={.55f,.85f,1.1f};
      F h[3]={l[0]+e[0],l[1]+e[1],l[2]+e[2]};F hl=1/sqrtf(h[0]*h[0]+h[1]*h[1]+h[2]*h[2]);F sp=s*(n[0]*h[0]+n[1]*h[1]+n[2]*h[2])*hl;sp=sp>0?powf(sp,24):0;
      for(int d=0;d<3;d++)o[d]=toe(a[d]*(E+in*tint[d])+.05f*sp*vis[k]*op,bl);continue;}
    if(nl<0)nl=0;int t=id[k];
    if(tstat[t]==1){F r[3];xf(c0,p,r);if(r[2]>0){F u=c0[12]*r[0]/r[2]+c0[13],v=c0[12]*r[1]/r[2]+c0[14];int x=(int)floorf(u),y=(int)floorf(v);
      if(x>=0&&y>=0&&x<W0-1&&y<H0-1){int a=y*W0+x,b=(int)(v+.5f)*W0+(int)(u+.5f);if(known[b]&&(samecam||fabsf(z0[b]-r[2])<.008f)){F fu=u-x,fv=v-y;
        // ratio of the light with and without the moving things
        F E0=amb+nl*vis0[k]*fall,E1=amb+nl*vis[k]*fall;F q2=E1/E0,q3=(.35f+.65f*open[k])/(.35f+.65f*open0[k]);q2=(q2>1?1:q2)*(q3>1?1:q3);
        for(int d=0;d<3;d++){F L=(plate[3*a+d]*(1-fu)+plate[3*(a+1)+d]*fu)*(1-fv)+(plate[3*(a+W0)+d]*(1-fu)+plate[3*(a+W0+1)+d]*fu)*fv;o[d]=L+toe((L+bl)*q2,bl)-toe(L+bl,bl);}continue;}}}}
    F h[3]={l[0]+e[0],l[1]+e[1],l[2]+e[2]};F hl=1/sqrtf(h[0]*h[0]+h[1]*h[1]+h[2]*h[2]);F sp=s*(n[0]*h[0]+n[1]*h[1]+n[2]*h[2])*hl;sp=sp>0?powf(sp,12):0;
    F E=tstat[t]==2?.61f*(.7f+.3f*open[k])+.36f*nl*vis[k]*fall:(tstat[t]?amb:.45f)*(.6f+.4f*open[k])+nl*vis[k]*fall;for(int d=0;d<3;d++)o[d]=toe(tc[3*t+d]*(E+.25f*sp*vis[k]),bl);}
  free(S);}
// box filter s x s, black clip, gamma, to 8 bit
void finish(int W,int H,int s,const F*in,F gain,uint8_t*out){int w=W/s,h=H/s;static uint8_t lut[4097];static int ok;
  if(!ok){for(int i=0;i<=4096;i++)lut[i]=(uint8_t)(255*powf(i/4096.f,1/2.2f)+.5f);ok=1;}
  for(int j=0;j<h;j++)for(int i=0;i<w;i++)for(int d=0;d<3;d++){F a=0;for(int y=0;y<s;y++)for(int x=0;x<s;x++){F v=in[3*((j*s+y)*W+i*s+x)+d];a+=v<0?0:v>1.2f?1.2f:v;}
    a=a/(s*s)*gain;out[3*(j*w+i)+d]=lut[a>=1?4096:(int)(a*4096)];}}
