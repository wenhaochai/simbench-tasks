/* Software rasterizer: z-buffer with triangle index and perspective-correct barycentrics. */
#include <math.h>
#include <float.h>
/* p: nv*3 = pixel x, pixel y, depth (>0). tid[H*W] = triangle or -1, zb = depth, bc = 2 barycentrics (or NULL) */
void raster(const float*p,int nt,const int*T,int W,int H,int*tid,float*zb,float*bc,int id0){
  for(int t=0;t<nt;t++){const float*a=p+3*T[3*t],*b=p+3*T[3*t+1],*c=p+3*T[3*t+2];
    if(a[2]<=.03f||b[2]<=.03f||c[2]<=.03f)continue;
    float x0=fminf(a[0],fminf(b[0],c[0])),x1=fmaxf(a[0],fmaxf(b[0],c[0])),y0=fminf(a[1],fminf(b[1],c[1])),y1=fmaxf(a[1],fmaxf(b[1],c[1]));
    if(x1<0||y1<0||x0>W-1||y0>H-1)continue;
    int ix0=x0<0?0:(int)ceilf(x0),ix1=x1>W-1?W-1:(int)floorf(x1),iy0=y0<0?0:(int)ceilf(y0),iy1=y1>H-1?H-1:(int)floorf(y1);
    float A=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);if(fabsf(A)<1e-9f)continue;float iA=1/A;
    float ia=1/a[2],ib=1/b[2],ic=1/c[2];
    float db=(c[1]-a[1])*iA,dc=-(b[1]-a[1])*iA;
    for(int y=iy0;y<=iy1;y++){
      float u=((ix0-a[0])*(c[1]-a[1])-(y-a[1])*(c[0]-a[0]))*iA,v=((b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(ix0-a[0]))*iA;
      for(int x=ix0;x<=ix1;x++,u+=db,v+=dc){if(u<-1e-5f||v<-1e-5f||u+v>1.00001f)continue;
        float iz=ia+(ib-ia)*u+(ic-ia)*v,z=1/iz;int k=y*W+x;
        if(z<zb[k]){zb[k]=z;tid[k]=id0+t;if(bc){bc[2*k]=u*ib*z;bc[2*k+1]=v*ic*z;}}}}}
}
/* ---------------------------------------------------------------------------------------------------
 * Shading of a rasterized frame.  Corner attributes: pos/nrm (nt*3*3), uv of the towel (pixel in first.png).
 * mat[t]: 0 towel, >0 arm materials (alb: n*5 = b,g,r albedo, specular strength, exponent).
 * Table: base colour per pixel (tab) and world point per pixel (hit, hit[..2]<-9 = no table: base colour only).
 * Lamp: nl samples of an area light; shadow maps sm (nl*mh*mw) hold depth below the lamp.             */
typedef struct{int W,H,nl,mw,mh;float x0,y0,cell,zt,bias,a_table,a_towel,amb,d0;float eye[3];}Sh;
static float occl(const Sh*s,const float*L,const float*sm,float x,float y,float z,float bias,float ox,float oy){
  float c=0;for(int l=0;l<s->nl;l++){const float*p=L+3*l;float w=p[2]-z;if(w<.02f)continue;float k=(p[2]-s->zt)/w;
    float mx=(p[0]+(x-p[0])*k-s->x0)/s->cell+ox,my=(p[1]+(y-p[1])*k-s->y0)/s->cell+oy;int i=(int)floorf(mx),j=(int)floorf(my);
    if(i<0||j<0||i>=s->mw-1||j>=s->mh-1)continue;const float*m=sm+(long)l*s->mw*s->mh+(long)j*s->mw+i;float fx=mx-i,fy=my-j,t=w-bias;
    c+=(1-fy)*((1-fx)*(m[0]<t)+fx*(m[1]<t))+fy*((1-fx)*(m[s->mw]<t)+fx*(m[s->mw+1]<t));}
  return c/s->nl;}
static void tex(const float*T,int W,int H,float x,float y,float*o){
  if(x<0)x=0;if(y<0)y=0;if(x>W-1.001f)x=W-1.001f;if(y>H-1.001f)y=H-1.001f;int i=x,j=y;float a=x-i,b=y-j;const float*p=T+3*((long)j*W+i),*q=p+3*W;
  for(int c=0;c<3;c++)o[c]=(1-b)*((1-a)*p[c]+a*p[c+3])+b*((1-a)*q[c]+a*q[c+3]);}
void shade(const Sh*s,const int*tid,const float*bc,const float*pos,const float*nrm,const float*uv,const int*mat,const float*alb,
           const float*towtex,int tw,int th,const float*tab,const float*hit,const float*L,const float*sm,float*out){
  float Lc[3]={0,0,0};for(int l=0;l<s->nl;l++)for(int c=0;c<3;c++)Lc[c]+=L[3*l+c]/s->nl;
  /* the shadow lookup is shifted by a pattern of 2x2 pixels, averaged when the picture is scaled down */
  static const float OX[4]={-1.1f,.4f,-.4f,1.1f},OY[4]={-.4f,-1.1f,1.1f,.4f};static const float tint[3]={1.04f,.98f,.98f};
  for(long k=0;k<(long)s->W*s->H;k++){float*o=out+3*k;int t=tid[k];int q=(int)((k%s->W)&1)+2*(int)((k/s->W)&1);float ox=OX[q],oy=OY[q];
    if(t<0){const float*h=hit+3*k;float f=1;if(h[2]>-9)f=s->a_table*occl(s,L,sm,h[0],h[1],h[2],.004f,ox,oy);else f=0;for(int c=0;c<3;c++)o[c]=tab[3*k+c]*(1-f*tint[c]);continue;}
    float b1=bc[2*k],b2=bc[2*k+1],b0=1-b1-b2;const float*p=pos+9*(long)t,*n=nrm+9*(long)t;float P[3],N[3],V[3],D[3];
    for(int c=0;c<3;c++){P[c]=b0*p[c]+b1*p[3+c]+b2*p[6+c];N[c]=b0*n[c]+b1*n[3+c]+b2*n[6+c];V[c]=s->eye[c]-P[c];D[c]=Lc[c]-P[c];}
    float in=1/sqrtf(N[0]*N[0]+N[1]*N[1]+N[2]*N[2]+1e-20f),iv=1/sqrtf(V[0]*V[0]+V[1]*V[1]+V[2]*V[2]),id=1/sqrtf(D[0]*D[0]+D[1]*D[1]+D[2]*D[2]);
    float nv=0,nd=0;for(int c=0;c<3;c++){N[c]*=in;V[c]*=iv;D[c]*=id;nv+=N[c]*V[c];}
    if(nv<0){for(int c=0;c<3;c++)N[c]=-N[c];nv=-nv;}for(int c=0;c<3;c++)nd+=N[c]*D[c];
    float S=occl(s,L,sm,P[0]+N[0]*.002f,P[1]+N[1]*.002f,P[2]+N[2]*.002f,mat[t]==0?.004f:.006f,mat[t]==0?ox:0,mat[t]==0?oy:0);float d=nd>0?nd:0;
    if(mat[t]==0){const float*u=uv+6*(long)t;float c3[3];tex(towtex,tw,th,b0*u[0]+b1*u[2]+b2*u[4],b0*u[1]+b1*u[3]+b2*u[5],c3);
      float up=.5f+.5f*N[2];float f=s->amb*(.55f+.45f*up)+(1-s->amb)*d/s->d0*(1-s->a_towel*S);if(f>1.12f)f=1.12f;for(int c=0;c<3;c++)o[c]=c3[c]*f;}
    else{const float*a=alb+5*mat[t];float up=.5f+.5f*N[2];float f=.30f+.22f*up+.15f*nv+.45f*d*(1-.8f*S);
      float hx=0;{float h[3],m=0;for(int c=0;c<3;c++){h[c]=D[c]+V[c];m+=h[c]*h[c];}m=1/sqrtf(m+1e-12f);for(int c=0;c<3;c++)hx+=h[c]*m*N[c];}
      float sp=hx>0?a[3]*powf(hx,a[4])*(1-S):0;for(int c=0;c<3;c++)o[c]=a[c]*f+sp;}
  }
}
