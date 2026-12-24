// z-buffer rasteriser: spheres and triangles given in camera space, pinhole + one radial term
#include <cmath>
#include <algorithm>
extern "C"{
// id: >=0 sphere index, <=-2 triangle -(k+2), -1 nothing. nrm = camera-space normal; bary for texture
void r_spheres(int W,int H,const float*cam,int n,const float*c,const float*R,float*z,int*id,float*nrm){
  float f=cam[0],cx=cam[1],cy=cam[2],k1=cam[3];
  for(int i=0;i<n;i++){float Z=c[3*i+2];if(Z<0.02f)continue;float x=c[3*i]/Z,y=c[3*i+1]/Z,k=1+k1*(x*x+y*y);
    float u=cx+f*x*k,v=cy+f*y*k,r=f*R[i]/Z*k;
    int x0=std::max(0,(int)ceilf(u-r)),x1=std::min(W-1,(int)floorf(u+r)),y0=std::max(0,(int)ceilf(v-r)),y1=std::min(H-1,(int)floorf(v+r));
    for(int yy=y0;yy<=y1;yy++)for(int xx=x0;xx<=x1;xx++){float a=(xx-u)/r,b=(yy-v)/r,q=1-a*a-b*b;if(q<0)continue;q=sqrtf(q);
      float d=Z-R[i]*q;int p=yy*W+xx;if(d<z[p]){z[p]=d;id[p]=i;nrm[3*p]=a;nrm[3*p+1]=b;nrm[3*p+2]=-q;}}}
}
void r_tris(int W,int H,const float*cam,int n,const float*T,float*z,int*id,float*nrm){
  float f=cam[0],cx=cam[1],cy=cam[2],k1=cam[3];
  for(int t=0;t<n;t++){const float*P=T+9*t;float poly[8][3];int m=0;const float zn=0.03f;
    for(int i=0;i<3;i++){const float*a=P+3*i,*b=P+3*((i+1)%3);
      if(a[2]>zn){for(int c=0;c<3;c++)poly[m][c]=a[c];m++;}
      if((a[2]>zn)!=(b[2]>zn)){float s=(zn-a[2])/(b[2]-a[2]);for(int c=0;c<3;c++)poly[m][c]=a[c]+(b[c]-a[c])*s;m++;}}
    if(m<3)continue;
    float e1[3],e2[3];for(int c=0;c<3;c++){e1[c]=P[3+c]-P[c];e2[c]=P[6+c]-P[c];}
    float N[3]={e1[1]*e2[2]-e1[2]*e2[1],e1[2]*e2[0]-e1[0]*e2[2],e1[0]*e2[1]-e1[1]*e2[0]};float l=sqrtf(N[0]*N[0]+N[1]*N[1]+N[2]*N[2])+1e-20f;
    float s=(N[0]*P[0]+N[1]*P[1]+N[2]*P[2])>0?-1/l:1/l;for(int c=0;c<3;c++)N[c]*=s;
    float U[8],V[8],I[8];for(int i=0;i<m;i++){float x=poly[i][0]/poly[i][2],y=poly[i][1]/poly[i][2],k=1+k1*std::min(4.f,x*x+y*y);U[i]=cx+f*x*k;V[i]=cy+f*y*k;I[i]=1/poly[i][2];}
    for(int q=1;q+1<m;q++){float x0=U[0],y0=V[0],x1=U[q],y1=V[q],x2=U[q+1],y2=V[q+1];float D=(x1-x0)*(y2-y0)-(x2-x0)*(y1-y0);if(fabsf(D)<1e-9f)continue;
      int a0=std::max(0.f,ceilf(std::min(x0,std::min(x1,x2)))),a1=std::min((float)W-1,floorf(std::max(x0,std::max(x1,x2)))),b0=std::max(0.f,ceilf(std::min(y0,std::min(y1,y2)))),b1=std::min((float)H-1,floorf(std::max(y0,std::max(y1,y2))));
      for(int yy=b0;yy<=b1;yy++)for(int xx=a0;xx<=a1;xx++){float w1=((xx-x0)*(y2-y0)-(x2-x0)*(yy-y0))/D,w2=((x1-x0)*(yy-y0)-(xx-x0)*(y1-y0))/D,w0=1-w1-w2;
        if(w0<-1e-4f||w1<-1e-4f||w2<-1e-4f)continue;float d=1/(w0*I[0]+w1*I[q]+w2*I[q+1]);int p=yy*W+xx;
        if(d<z[p]){z[p]=d;id[p]=-(t+2);for(int c=0;c<3;c++)nrm[3*p+c]=N[c];}}}}
}
}
// Shading with a point light and shadow maps. cam: f,cx,cy,k1, pos(3), R(9, row major world->camera)
// mode per triangle: 0 = own colour, 1 = take the background picture (only darkened by moving shadows), 2 = board texture
static inline float tap(const float*sm,int S,const float*L,const float*X,float bias){ // L: f,c,pos3,R9
  float d[3]={X[0]-L[2],X[1]-L[3],X[2]-L[4]},q[3];for(int k=0;k<3;k++)q[k]=L[5+3*k]*d[0]+L[6+3*k]*d[1]+L[7+3*k]*d[2];
  float u=L[1]+L[0]*q[0]/q[2]-.5f,v=L[1]+L[0]*q[1]/q[2]-.5f;int i=(int)floorf(u),j=(int)floorf(v);if(i<0||j<0||i>=S-1||j>=S-1)return 1;
  float a=u-i,b=v-j,z=q[2]-bias;const float*p=sm+j*S+i;
  return (1-b)*((1-a)*(p[0]>z)+a*(p[1]>z))+b*((1-a)*(p[S]>z)+a*(p[S+1]>z));}
extern "C" void shade(int W,int H,const float*cam,const float*z,const int*id,const float*nrm,const float*colS,const float*colT,const int*modeT,
  int S,const float*L,const float*smAll,const float*smDyn,const float*smStat,const float*bg,int TW,int TH,const float*tex,const float*tp,float shBg,float amb,const float*sky,float*out){
  float f=cam[0],cx=cam[1],cy=cam[2],k1=cam[3];const float*P=cam+4,*R=cam+7;
  for(int y=0;y<H;y++)for(int x=0;x<W;x++){int p=y*W+x;float*o=out+3*p;int i=id[p];
    if(i==-1){for(int c=0;c<3;c++)o[c]=bg?bg[3*p+c]:sky[c]*(1.f-.35f*y/H);continue;}
    float a=(x-cx)/f,b=(y-cy)/f,r=a*a+b*b,k=1+k1*r;k=1+k1*r/(k*k);a/=k;b/=k;float c0[3]={a*z[p],b*z[p],z[p]},X[3],N[3];
    for(int q=0;q<3;q++){X[q]=P[q]+R[q]*c0[0]+R[3+q]*c0[1]+R[6+q]*c0[2];N[q]=R[q]*nrm[3*p]+R[3+q]*nrm[3*p+1]+R[6+q]*nrm[3*p+2];}
    int m=i>=0?0:modeT[-i-2];
    if(m==1&&bg){float s=tap(smDyn,S,L,X,.004f);if(s<1)s=std::max(s,1-tap(smStat,S,L,X,.006f)); // already dark in the picture
     s=shBg+(1-shBg)*s;for(int c=0;c<3;c++)o[c]=bg[3*p+c]*s;continue;}
    float l[3]={L[2]-X[0],L[3]-X[1],L[4]-X[2]};float n=sqrtf(l[0]*l[0]+l[1]*l[1]+l[2]*l[2]);float d=(l[0]*N[0]+l[1]*N[1]+l[2]*N[2])/n;
    float s=d>0?tap(smAll,S,L,X,i>=0?.0025f:.003f)*d:0;
    const float*al=i>=0?colS+3*i:colT+3*(-i-2);float t3[3];
    if(m==2){float u=(X[0]-tp[0])*tp[2],v=(X[1]-tp[1])*tp[2];int ui=(int)u,vi=(int)v;if(ui>=0&&vi>=0&&ui<TW&&vi<TH){al=tex+3*(vi*TW+ui);}}
    if(i>=0)s=s*.65f+(d>0&&s>.45f*d?.32f:0); // peas are flatter than spheres: softer shading
    float am=amb*(.75f+.25f*N[2]);
    for(int c=0;c<3;c++)o[c]=al[c]*(am+(1-amb)*s);}
}
