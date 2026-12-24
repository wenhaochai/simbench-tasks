/* Small software renderer: z-buffer triangles and ellipsoids, shadow map of one lamp, projective photo texture. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
typedef struct { int w,h; float f,cx,cy; float R[9],C[3]; float *z; int32_t *id; float *nrm; float *alb; } View;
View* rv_new(int w,int h,int color){View*v=calloc(1,sizeof(View));v->w=w;v->h=h;v->z=malloc(4*(size_t)w*h);v->id=malloc(4*(size_t)w*h);if(color){v->nrm=malloc(12*(size_t)w*h);v->alb=malloc(12*(size_t)w*h);}return v;}
void rv_free(View*v){free(v->z);free(v->id);free(v->nrm);free(v->alb);free(v);}
void rv_cam(View*v,float f,float cx,float cy,const float*R,const float*C){v->f=f;v->cx=cx;v->cy=cy;memcpy(v->R,R,36);memcpy(v->C,C,12);}
void rv_clear(View*v){size_t n=(size_t)v->w*v->h;for(size_t i=0;i<n;i++){v->z[i]=1e9f;v->id[i]=-1;}}
void rv_copy(View*d,const View*s){size_t n=(size_t)s->w*s->h;memcpy(d->z,s->z,4*n);memcpy(d->id,s->id,4*n);if(s->alb&&d->alb){memcpy(d->nrm,s->nrm,12*n);memcpy(d->alb,s->alb,12*n);}}
static void tocam(const View*v,const float*X,float*c){float a=X[0]-v->C[0],b=X[1]-v->C[1],d=X[2]-v->C[2];const float*R=v->R;c[0]=R[0]*a+R[1]*b+R[2]*d;c[1]=R[3]*a+R[4]*b+R[5]*d;c[2]=R[6]*a+R[7]*b+R[8]*d;}
static void tri1(View*v,const float p[3][3],const float*nw,const float*col,int id){ /* p in camera space, all z>near */
  float x[3],y[3],iz[3]; for(int k=0;k<3;k++){iz[k]=1/p[k][2];x[k]=v->f*p[k][0]*iz[k]+v->cx;y[k]=v->f*p[k][1]*iz[k]+v->cy;}
  float ar=(x[1]-x[0])*(y[2]-y[0])-(x[2]-x[0])*(y[1]-y[0]); if(fabsf(ar)<1e-9f)return; float ia=1/ar;
  float mnx=fminf(x[0],fminf(x[1],x[2])),mxx=fmaxf(x[0],fmaxf(x[1],x[2])),mny=fminf(y[0],fminf(y[1],y[2])),mxy=fmaxf(y[0],fmaxf(y[1],y[2]));
  if(mxx<0||mxy<0||mnx>v->w||mny>v->h)return; int x0=mnx<0?0:(int)mnx,x1=mxx>v->w-1?v->w-1:(int)mxx+1,y0=mny<0?0:(int)mny,y1=mxy>v->h-1?v->h-1:(int)mxy+1; if(x1>v->w-1)x1=v->w-1; if(y1>v->h-1)y1=v->h-1;
  for(int j=y0;j<=y1;j++)for(int i=x0;i<=x1;i++){ float px=i,py=j; float b0=((x[1]-px)*(y[2]-py)-(x[2]-px)*(y[1]-py))*ia,b1=((x[2]-px)*(y[0]-py)-(x[0]-px)*(y[2]-py))*ia,b2=1-b0-b1; if(b0<0||b1<0||b2<0)continue;
    float z=1/(b0*iz[0]+b1*iz[1]+b2*iz[2]); size_t q=(size_t)j*v->w+i; if(z<v->z[q]){v->z[q]=z;v->id[q]=id; if(v->alb){memcpy(v->nrm+3*q,nw,12);memcpy(v->alb+3*q,col,12);}} }
}
void rv_tris(View*v,int n,const float*T,const float*col,const int*id){ const float zn=0.02f;
  for(int t=0;t<n;t++){const float*p=T+9*t; float c[3][3]; for(int k=0;k<3;k++)tocam(v,p+3*k,c[k]);
    float a[3]={p[3]-p[0],p[4]-p[1],p[5]-p[2]},b[3]={p[6]-p[0],p[7]-p[1],p[8]-p[2]}; float nn[3]={a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]}; float l=sqrtf(nn[0]*nn[0]+nn[1]*nn[1]+nn[2]*nn[2])+1e-20f; for(int k=0;k<3;k++)nn[k]/=l;
    if(nn[0]*(v->C[0]-p[0])+nn[1]*(v->C[1]-p[1])+nn[2]*(v->C[2]-p[2])<0)for(int k=0;k<3;k++)nn[k]=-nn[k];
    float q[5][3]; int m=0; for(int k=0;k<3;k++){const float*A=c[k],*B=c[(k+1)%3]; int ia=A[2]>zn,ib=B[2]>zn; if(ia){memcpy(q[m++],A,12);} if(ia!=ib){float s=(zn-A[2])/(B[2]-A[2]); for(int e=0;e<3;e++)q[m][e]=A[e]+s*(B[e]-A[e]); q[m][2]=zn+1e-6f; m++;}}
    for(int k=1;k+1<m;k++){float r[3][3];memcpy(r[0],q[0],12);memcpy(r[1],q[k],12);memcpy(r[2],q[k+1],12);tri1(v,r,nn,col+3*t,id[t]);} }
}
/* ellipsoids: centre X, orientation Q (3x3 rows = body axes in world), semi axes A */
void rv_ell(View*v,int n,const float*X,const float*Q,const float*A,const float*col,int id0){
  for(int e=0;e<n;e++){ float c[3]; tocam(v,X+3*e,c); if(c[2]<0.03f)continue; float amax=fmaxf(A[3*e],fmaxf(A[3*e+1],A[3*e+2])); float rp=v->f*amax/(c[2]-amax)+1; float ux=v->f*c[0]/c[2]+v->cx,uy=v->f*c[1]/c[2]+v->cy; if(ux+rp<0||uy+rp<0||ux-rp>v->w||uy-rp>v->h)continue;
    float M[9]; for(int a=0;a<3;a++){const float*ax=Q+9*e+3*a; float s=1/A[3*e+a]; for(int k=0;k<3;k++)M[3*a+k]=s*(ax[0]*v->R[3*k]+ax[1]*v->R[3*k+1]+ax[2]*v->R[3*k+2]);} /* M maps camera vectors to the unit ball */
    float w[3]; for(int a=0;a<3;a++)w[a]=M[3*a]*c[0]+M[3*a+1]*c[1]+M[3*a+2]*c[2]; float ww=w[0]*w[0]+w[1]*w[1]+w[2]*w[2]-1;
    int x0=(int)(ux-rp),x1=(int)(ux+rp)+1,y0=(int)(uy-rp),y1=(int)(uy+rp)+1; if(x0<0)x0=0; if(y0<0)y0=0; if(x1>v->w-1)x1=v->w-1; if(y1>v->h-1)y1=v->h-1; float fi=1/v->f;
    for(int j=y0;j<=y1;j++){float dy=(j-v->cy)*fi; for(int i=x0;i<=x1;i++){float dx=(i-v->cx)*fi; float u[3]={M[0]*dx+M[1]*dy+M[2],M[3]*dx+M[4]*dy+M[5],M[6]*dx+M[7]*dy+M[8]}; float uw=u[0]*w[0]+u[1]*w[1]+u[2]*w[2],uu=u[0]*u[0]+u[1]*u[1]+u[2]*u[2]; float D=uw*uw-uu*ww; if(D<0)continue; float t=(uw-sqrtf(D))/uu; size_t q=(size_t)j*v->w+i; if(t<=0||t>=v->z[q])continue;
      v->z[q]=t; v->id[q]=id0+e; if(v->alb){ float s[3]={t*u[0]-w[0],t*u[1]-w[1],t*u[2]-w[2]}; float nc[3]; for(int k=0;k<3;k++)nc[k]=M[k]*s[0]+M[3+k]*s[1]+M[6+k]*s[2]; float l=1/sqrtf(nc[0]*nc[0]+nc[1]*nc[1]+nc[2]*nc[2]); float*N=v->nrm+3*q; for(int k=0;k<3;k++)N[k]=l*(v->R[k]*nc[0]+v->R[3+k]*nc[1]+v->R[6+k]*nc[2]); memcpy(v->alb+3*q,col+3*e,12);} } } }
}
static float shade_lookup(const View*s,const float*X,float bias,int pcf){ if(!s)return 1; float c[3]; tocam(s,X,c); if(c[2]<0.05f)return 1; float x=s->f*c[0]/c[2]+s->cx,y=s->f*c[1]/c[2]+s->cy; int xi=(int)(x+0.5f),yi=(int)(y+0.5f); int hit=0,cnt=0; for(int a=-pcf;a<=pcf;a++)for(int b=-pcf;b<=pcf;b++){int u=xi+a,w=yi+b; if(u<0||w<0||u>=s->w||w>=s->h){cnt++;hit++;continue;} cnt++; if(s->z[(size_t)w*s->w+u]+bias>c[2])hit++;} return (float)hit/cnt; }
/* deferred shading. photo: first frame (bgr float 0..1, wxh pw,ph) seen by camera pf,pcx,pcy,pR,pC with depth map pz (view of the static scene at frame 0).
   kind[id]: 0 = lit material; 1 = photo texture where the first frame shows the point, else albedo; 2 = board: photo with the objects painted out (btex); 3 = as 1 without the depth test (same camera).  shD: lamp depth map now (all bodies), shS: lamp depth map of the static bodies only */
void rv_shade(View*v,float*out,const View*photo,const float*ptex,const float*btex,const uint8_t*pok,const uint8_t*kind,int nkind,const View*shD,const View*shS,const float*L,float amb,float dif,float dark,const float*bg){
  int W=v->w; for(int j=0;j<v->h;j++)for(int i=0;i<W;i++){ size_t q=(size_t)j*W+i; int id=v->id[q]; float*o=out+3*q; if(id<0){memcpy(o,bg,12);continue;}
    float z=v->z[q]; float c[3]={(i-v->cx)/v->f*z,(j-v->cy)/v->f*z,z}; float X[3]; for(int k=0;k<3;k++)X[k]=v->C[k]+v->R[k]*c[0]+v->R[3+k]*c[1]+v->R[6+k]*c[2];
    const float*N=v->nrm+3*q; float l[3]={L[0]-X[0],L[1]-X[1],L[2]-X[2]}; float ll=1/sqrtf(l[0]*l[0]+l[1]*l[1]+l[2]*l[2]); for(int k=0;k<3;k++)l[k]*=ll; float nl=N[0]*l[0]+N[1]*l[1]+N[2]*l[2];
    int kd=id<nkind?kind[id]:0; float a[3]; memcpy(a,v->alb+3*q,12);
    if(kd){ int ok=0; const float*tx=kd==2?btex:ptex; float t[3]={0,0,0}; float pc[3]; tocam(photo,X,pc); if(pc[2]>0.02f){float x=photo->f*pc[0]/pc[2]+photo->cx,y=photo->f*pc[1]/pc[2]+photo->cy; if(x>=0&&y>=0&&x<photo->w-1.001f&&y<photo->h-1.001f){int xi=x,yi=y; size_t p=(size_t)yi*photo->w+xi; float dz=photo->z[p]-pc[2]; if(kd==2||((kd==3||fabsf(dz)<0.006f)&&pok[p]&&pok[p+1]&&pok[p+photo->w]&&pok[p+photo->w+1])){float u=x-xi,w=y-yi; for(int k=0;k<3;k++)t[k]=(1-u)*(1-w)*tx[3*p+k]+u*(1-w)*tx[3*p+3+k]+(1-u)*w*tx[3*(p+photo->w)+k]+u*w*tx[3*(p+photo->w)+3+k]; ok=1;}}}
      float sd=shade_lookup(shD,X,0.004f,1); 
      if(ok){ float ss=sd>=1?1:shade_lookup(shS,X,0.004f,1); float r=(dark+(1-dark)*sd)/(dark+(1-dark)*ss); if(r>1)r=1; if(kd!=2){float g=(nl-0.10f)/0.25f; g=g<0?0:(g>1?1:g); r=1-g*(1-r);} for(int k=0;k<3;k++)o[k]=t[k]*r; }
      else { float g=(nl-0.10f)/0.25f; g=g<0?0:(g>1?1:g); float s=0.80f+0.05f*N[2]+0.15f*g*sd-0.28f*g*(1-sd); for(int k=0;k<3;k++)o[k]=a[k]*s; }
    } else if(id<10){ /* still bodies without photo */ float sd=shade_lookup(shD,X,0.005f,1); float g=(nl-0.10f)/0.25f; g=g<0?0:(g>1?1:g); float s=0.66f+0.10f*N[2]+0.06f*N[0]-0.04f*N[1]+0.24f*g*sd*(nl>0?nl:0); for(int k=0;k<3;k++)o[k]=a[k]*s;
    } else if(id>=1000){ /* peas: soft wrapped light */
      float sd=shade_lookup(shD,X,0.0045f,1); float wr=(nl+1.2f)/2.2f; if(wr<0)wr=0; static const float ta[3]={0.44f,0.82f,0.93f},td[3]={1.65f,1.21f,1.09f}; /* light in the shade is warmer (bgr) */ float am=(0.57f+0.06f*nl)*(0.66f+0.34f*N[2]),di=0.52f*wr*sd; for(int k=0;k<3;k++)o[k]=a[k]*(am*ta[k]+di*td[k]);
    } else { float sd=nl>0?shade_lookup(shD,X,0.0015f+0.002f*(1-nl),1):0; float V[3]={v->C[0]-X[0],v->C[1]-X[1],v->C[2]-X[2]}; float vl=1/sqrtf(V[0]*V[0]+V[1]*V[1]+V[2]*V[2]); float h[3]; float hl=0; for(int k=0;k<3;k++){h[k]=l[k]+V[k]*vl;hl+=h[k]*h[k];} hl=1/sqrtf(hl+1e-9f); float nh=(N[0]*h[0]+N[1]*h[1]+N[2]*h[2])*hl; float sp=nh>0?powf(nh,24)*0.10f*sd:0; float up=0.75f+0.25f*N[2]; float s=amb*up+dif*(nl>0?nl:0)*sd; for(int k=0;k<3;k++)o[k]=a[k]*s+sp; } }
}
/* mean over f x f blocks, clip, to uint8 */
void rv_down(const float*in,int w,int h,int f,uint8_t*out){int W=w/f,H=h/f;for(int j=0;j<H;j++)for(int i=0;i<W;i++)for(int k=0;k<3;k++){float s=0;for(int a=0;a<f;a++)for(int b=0;b<f;b++)s+=in[3*((size_t)(j*f+a)*w+i*f+b)+k];s=s/(f*f)*255.f+0.5f;out[3*((size_t)j*W+i)+k]=s<0?0:(s>255?255:(uint8_t)s);}}
const int32_t* rv_id(View*v){return v->id;} const float* rv_z(View*v){return v->z;} const float* rv_alb(View*v){return v->alb;}
