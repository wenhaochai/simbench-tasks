/* Discrete element method for dried peas: soft spheres with linear normal spring-dashpot,
   Cundall-Strack tangential friction springs, Coulomb limit, rolling resistance, gravity.
   Static bodies: board plane, box and tray (tapered rounded cups, two sided).  Moving body: the scoop
   (thin triangle shell) whose pose is prescribed by the robot; it acts on peas only through contact. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif
typedef float R;
#define NF 8
#define MAXH (3+NF)
#define NH 6 /* floats of history per contact: tangential spring (3), rolling spring (3) */
typedef struct { R sm,gt,kr,cr,wg,wq,wt; } Law;
typedef struct { R cx,cy,c,s,zf,zr,ax,ay,tp,cr,th,cphi,sphi,mu; R bx,by; } Cup; /* th: wall thickness */
typedef struct {
  int n; R *x,*v,*w,*f,*t,*rad,*m,*iI; R *qt; R *hs; /* qt: orientation quaternions; hs: n*MAXH*3 history for static/scoop */
  uint8_t *awake; int *still; int *act; int nact;
  int np,cap; int *pi,*pj; R *ph; int np2; int *qi,*qj; R *qh; /* active and frozen pairs */
  int *head,*nxt; int cap2;
  R cs;
  R kn,kt,zeta,zetat,mupp,mus,mur,murs,g,zb,mub; Cup cup[2]; double dt; int nreb;
  R tri[NF][9],pl[NF][4]; int nf; R sth; /* scoop faces in hand frame, half thickness */
  int *sc; int nsc; uint8_t *near,*stat; int step; R rmax; Law law; R vs,vw; int nst; double fz[2]; long stat_act,stat_pairs; R sdamp;
} D;
#define ST 16 /* one cache line per pea: x v w f t radius */
#define A3(p,i) ((p)+ST*(size_t)(i))
#define AH(p,i) ((p)+NH*(size_t)(i))
static inline void hz(R*h){for(int k=0;k<NH;k++)h[k]=0;}
static inline R dot(const R*a,const R*b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
D* dem_new(int n,const float*x,const float*rad,float rho,const double*P){
  D*d=calloc(1,sizeof(D)); d->n=n; 
  { R*b=aligned_alloc(64,64*(size_t)n); memset(b,0,64*(size_t)n); d->x=b;d->v=b+3;d->w=b+6;d->f=b+9;d->t=b+12; for(int i=0;i<n;i++){memcpy(b+ST*(size_t)i,x+3*i,12);b[ST*(size_t)i+15]=rad[i];} }d->rad=malloc(4*n);d->m=malloc(4*n);d->iI=malloc(4*n);
  d->hs=calloc((size_t)n*MAXH*NH,4); d->qt=calloc(4*n,4); for(int i=0;i<n;i++)d->qt[4*i]=1; d->awake=malloc(n); d->still=calloc(n,4); d->act=malloc(4*n); d->near=calloc(n,1); d->stat=malloc(n); memset(d->stat,7,n); d->sc=malloc(4*n);
  memcpy(d->rad,rad,4*n); memset(d->awake,1,n);
  for(int i=0;i<n;i++){R r=rad[i]; d->m[i]=rho*4.18879f*r*r*r; d->iI[i]=1.f/(0.4f*d->m[i]*r*r); if(r>d->rmax)d->rmax=r;}
  { double sr=0,sm=0; for(int i=0;i<n;i++){sr+=rad[i];sm+=d->m[i];} d->law.wq=sr/n; d->law.wt=sm/n; }
  d->cap=n*14; d->pi=malloc(4*d->cap);d->pj=malloc(4*d->cap);d->ph=calloc((size_t)d->cap*NH,4); d->qi=malloc(4*d->cap);d->qj=malloc(4*d->cap);d->qh=calloc((size_t)d->cap*NH,4);
  d->head=malloc(4*n); d->nxt=malloc(4*d->cap*2);
  int k=0; d->dt=P[k++]; d->kn=P[k++]; d->kt=P[k++]; d->zeta=P[k++]; d->zetat=P[k++]; d->mupp=P[k++]; d->mus=P[k++]; d->mur=P[k++]; d->murs=P[k++]; d->g=P[k++]; d->zb=P[k++]; d->mub=P[k++]; d->nreb=(int)P[k++]; d->vs=P[k++]; d->vw=P[k++]; d->nst=(int)P[k++]; d->sth=P[k++];
  { Law*l=&d->law; R r=l->wq,m=l->wt; l->sm=2*d->zeta*sqrtf(0.5f*m*d->kn); l->gt=2*d->zetat*sqrtf(0.5f*m*d->kt); l->kr=0.5f*d->kt*r*r; l->cr=0.25f*sqrtf(l->kr*0.5f*0.4f*m*r*r); l->wg=l->cr; }
  d->cs=2*d->rmax+0.0012f; 
  d->nact=n; for(int i=0;i<n;i++)d->act[i]=i; d->step=0;
  return d;
}
void dem_free(D*d){free(d->x);free(d->rad);free(d->m);free(d->iI);free(d->hs);free(d->qt);free(d->awake);free(d->still);free(d->act);free(d->near);free(d->stat);free(d->sc);free(d->pi);free(d->pj);free(d->ph);free(d->qi);free(d->qj);free(d->qh);free(d->head);free(d->nxt);free(d);}
void dem_cup(D*d,int k,const double*q){Cup*c=&d->cup[k]; c->cx=q[0];c->cy=q[1];c->c=cos(q[2]);c->s=sin(q[2]);c->zf=q[3];c->zr=q[4];c->ax=q[5];c->ay=q[6];c->tp=q[7];c->cr=q[8];c->th=q[9];c->mu=q[10]; R h=sqrtf(1+c->tp*c->tp); c->cphi=1/h;c->sphi=c->tp/h; R m=0.03f; c->bx=c->ax+m;c->by=c->ay+m;}
void dem_scoop(D*d,int nf,const double*t){d->nf=nf; for(int i=0;i<nf*9;i++)d->tri[i/9][i%9]=t[i];
  R c[3]={0,0,0}; for(int f=0;f<nf;f++)for(int k=0;k<9;k++)c[k%3]+=d->tri[f][k]/(3*nf);
  for(int f=0;f<nf;f++){const R*q=d->tri[f]; R a[3],b[3]; for(int k=0;k<3;k++){a[k]=q[3+k]-q[k];b[k]=q[6+k]-q[k];} R*n=d->pl[f]; n[0]=a[1]*b[2]-a[2]*b[1];n[1]=a[2]*b[0]-a[0]*b[2];n[2]=a[0]*b[1]-a[1]*b[0]; R l=sqrtf(dot(n,n)); for(int k=0;k<3;k++)n[k]/=l; n[3]=-dot(n,q); if(dot(n,c)+n[3]<0)for(int k=0;k<4;k++)n[k]=-n[k];}}
void dem_get(D*d,float*x,float*v,float*w,uint8_t*a){for(int i=0;i<d->n;i++){memcpy(x+3*i,A3(d->x,i),12); if(v)memcpy(v+3*i,A3(d->v,i),12); if(w)memcpy(w+3*i,A3(d->w,i),12);} if(a)memcpy(a,d->awake,d->n);}
void dem_quat(D*d,float*q){memcpy(q,d->qt,16*d->n);}
void dem_soften(D*d,double q){ d->kn*=q; d->kt*=q; d->dt/=sqrt(q); Law*l=&d->law; l->sm*=sqrt(q); l->gt*=sqrt(q); l->kr*=q; l->cr*=sqrt(q); }
double dem_dt(D*d){return d->dt;}
void dem_wake(D*d){memset(d->awake,1,d->n);memset(d->still,0,4*d->n);d->step=0;}
void dem_stat(D*d,double*o){o[0]=d->nact;o[1]=d->np;o[2]=d->stat_act;o[3]=d->stat_pairs;}
static inline int ci(R a,int n){int i=(int)a; if(a<0)i=0; if(i>=n)i=n-1; return i;}
/* closest point on triangle (Ericson) */
static void cpt(const R*p,const R*a,const R*b,const R*c,R*o){
  R ab[3],ac[3],ap[3]; for(int k=0;k<3;k++){ab[k]=b[k]-a[k];ac[k]=c[k]-a[k];ap[k]=p[k]-a[k];}
  R d1=dot(ab,ap),d2=dot(ac,ap); if(d1<=0&&d2<=0){memcpy(o,a,12);return;}
  R bp[3]; for(int k=0;k<3;k++)bp[k]=p[k]-b[k]; R d3=dot(ab,bp),d4=dot(ac,bp); if(d3>=0&&d4<=d3){memcpy(o,b,12);return;}
  R vc=d1*d4-d3*d2; if(vc<=0&&d1>=0&&d3<=0){R v=d1/(d1-d3);for(int k=0;k<3;k++)o[k]=a[k]+v*ab[k];return;}
  R cp[3]; for(int k=0;k<3;k++)cp[k]=p[k]-c[k]; R d5=dot(ab,cp),d6=dot(ac,cp); if(d6>=0&&d5<=d6){memcpy(o,c,12);return;}
  R vb=d5*d2-d1*d6; if(vb<=0&&d2>=0&&d6<=0){R w=d2/(d2-d6);for(int k=0;k<3;k++)o[k]=a[k]+w*ac[k];return;}
  R va=d3*d6-d5*d4; if(va<=0&&(d4-d3)>=0&&(d5-d6)>=0){R w=(d4-d3)/((d4-d3)+(d5-d6));for(int k=0;k<3;k++)o[k]=b[k]+w*(c[k]-b[k]);return;}
  R dn=1/(va+vb+vc),v=vb*dn,w=vc*dn; for(int k=0;k<3;k++)o[k]=a[k]+ab[k]*v+ac[k]*w;
}
/* contact of particle i with a surface: overlap de>0, normal n (towards the particle), surface velocity vs */
static inline void wall(D*d,int i,R de,const R*n,const R*vs,R mu,R*h){
  R*v=A3(d->v,i),*w=A3(d->w,i),*f=A3(d->f,i),*t=A3(d->t,i); R r=d->rad[i],m=d->m[i],dt=d->dt;
  R kn=2*d->kn,kt=2*d->kt; /* a wall contact is stiffer, as one sphere deforms */
  R vr[3]={v[0]-vs[0]-r*(w[1]*n[2]-w[2]*n[1]),v[1]-vs[1]-r*(w[2]*n[0]-w[0]*n[2]),v[2]-vs[2]-r*(w[0]*n[1]-w[1]*n[0])};
  R vn=dot(vr,n); R sq=sqrtf(m*kn); R fn=kn*de-2*d->zeta*sq*vn; if(fn<0)fn=0;
  R hn=dot(h,n); R ft[3]; R gt=2*d->zetat*sqrtf(m*kt);
  for(int k=0;k<3;k++){R vt=vr[k]-vn*n[k]; h[k]+=vt*dt-hn*n[k]; ft[k]=-kt*h[k]-gt*vt;}
  R f2=dot(ft,ft),lim=mu*fn; if(f2>lim*lim){R s=lim/(sqrtf(f2)+1e-20f); for(int k=0;k<3;k++){ft[k]*=s; h[k]=-ft[k]/kt;}}
  for(int k=0;k<3;k++)f[k]+=fn*n[k]+ft[k];
  /* torque: (-r n) x ft ; rolling resistance */
  t[0]-=r*(n[1]*ft[2]-n[2]*ft[1]); t[1]-=r*(n[2]*ft[0]-n[0]*ft[2]); t[2]-=r*(n[0]*ft[1]-n[1]*ft[0]);
  R kr=0.5f*kt*r*r,cr=0.25f*sqrtf(kr/d->iI[i]); R M[3]; R*q=h+3; for(int k=0;k<3;k++){q[k]+=w[k]*dt; M[k]=-kr*q[k]-cr*w[k];}
  R m2=dot(M,M),ml=d->murs*r*fn; if(m2>ml*ml){R s=ml/(sqrtf(m2)+1e-20f); for(int k=0;k<3;k++){M[k]*=s;q[k]=-M[k]/kr;}} for(int k=0;k<3;k++)t[k]+=M[k];
}
static inline void cupc(D*d,int i,Cup*c,int kc,int*in){
  R*x=A3(d->x,i); R dx=x[0]-c->cx,dy=x[1]-c->cy; R px=c->c*dx+c->s*dy,py=-c->s*dx+c->c*dy; 
  if(fabsf(px)>c->bx||fabsf(py)>c->by)return; R r=d->rad[i],z=x[2]; if(z>c->zr+r)return;
  R*h=AH(d->hs,i*MAXH),*h1=h+NH; static const R v0[3]={0,0,0};
  R zz=z>c->zr?c->zr:(z<c->zf?c->zf:z); R sh=c->tp*(c->zr-zz); R hx=c->ax-sh,hy=c->ay-sh,cr=c->cr-0.5f*sh; if(cr<0.004f)cr=0.004f;
  R qx=fabsf(px)-(hx-cr),qy=fabsf(py)-(hy-cr); R nx,ny,ds; 
  if(qx>0&&qy>0){R l=sqrtf(qx*qx+qy*qy)+1e-12f; ds=l-cr; nx=qx/l;ny=qy/l;} else if(qx>qy){ds=qx-cr;nx=1;ny=0;} else {ds=qy-cr;nx=0;ny=1;}
  if(px<0)nx=-nx; if(py<0)ny=-ny; R wx=c->c*nx-c->s*ny,wy=c->s*nx+c->c*ny; /* outward horizontal normal, world */
  if(ds<0.5f*c->th){ *in=1; /* inside the cavity */
    R de=c->zf+r-z; if(de>0){R n[3]={0,0,1}; wall(d,i,de,n,v0,c->mu,h);} else hz(h);
    if(z<=c->zr){ R dist=-ds*c->cphi; de=r-dist; if(de>0){R n[3]={-wx*c->cphi,-wy*c->cphi,c->sphi}; wall(d,i,de,n,v0,c->mu,h1);} else hz(h1); }
    else { R dz=z-c->zr,l=sqrtf(ds*ds+dz*dz)+1e-12f; de=r-l; if(de>0){R s=-ds/l; R n[3]={-wx*s,-wy*s,dz/l}; wall(d,i,de,n,v0,c->mu,h1);} else hz(h1); }
  } else { R d2=ds-c->th; 
    if(z<=c->zr){ R de=r-d2*c->cphi; if(de>0){R n[3]={wx*c->cphi,wy*c->cphi,-c->sphi}; wall(d,i,de,n,v0,c->mu,h1);} else hz(h1); }
    else { R dz=z-c->zr; R e=d2<0?0:d2; R l=sqrtf(e*e+dz*dz)+1e-12f,de=r-l; if(de>0){R n[3]={wx*e/l,wy*e/l,dz/l}; wall(d,i,de,n,v0,c->mu,h1);} else hz(h1); }
  }
}
static int cupnear(const Cup*c,const R*x,R reach){ /* 1 if any surface of the cup may be touched */
  R dx=x[0]-c->cx,dy=x[1]-c->cy; R px=fabsf(c->c*dx+c->s*dy),py=fabsf(-c->s*dx+c->c*dy); if(px>c->bx+reach||py>c->by+reach||x[2]>c->zr+reach)return 0;
  if(x[2]<c->zf+reach)return 1; R sh=c->tp*(c->zr-x[2]); if(sh<0)sh=0; sh+=c->tp*reach; R hx=c->ax-sh-reach,hy=c->ay-sh-reach; if(px<hx-c->cr&&py<hy)return 0; if(px<hx&&py<hy-c->cr)return 0; return 1; }
static void addpair(D*d,int i,int j,const int*head,const int*nxt,const int*oi,const int*oj,const R*oh,int no,const int*fi,const int*fj,const R*fh){
  int a=i<j?i:j,b=i<j?j:i; if(d->np>=d->cap)return; int k=d->np++; d->pi[k]=a;d->pj[k]=b; R*h=AH(d->ph,k); hz(h);
  for(int e=head[a];e>=0;e=nxt[e]){ if(e<no){ if(oj[e]==b){memcpy(h,oh+NH*e,4*NH);break;} } else { if(fj[e-no]==b){memcpy(h,fh+NH*(e-no),4*NH);break;} } }
}
static void rebuild(D*d,const R*Rw,const R*pw,R sp){ /* sp: bound for scoop speed */
  int n=d->n; R T=d->nreb*d->dt; 
  /* wake up: a sleeping pea next to a moving one */
  for(int k=0;k<d->np;k++){int i=d->pi[k],j=d->pj[k]; if(d->awake[i]==d->awake[j])continue; int a=d->awake[i]?i:j,b=d->awake[i]?j:i; if(d->still[a]==0){R*xa=A3(d->x,a),*xb=A3(d->x,b);R q[3]={xa[0]-xb[0],xa[1]-xb[1],xa[2]-xb[2]};R rr=d->rad[a]+d->rad[b]+0.0004f; if(dot(q,q)<rr*rr){d->awake[b]=2;}}}
  for(int i=0;i<n;i++)if(d->awake[i]==2){d->awake[i]=1;d->still[i]=0;}
  /* scoop: candidates; bounding box of the faces */
  R lo[3]={9,9,9},hi[3]={-9,-9,-9}; for(int f=0;f<d->nf;f++)for(int q=0;q<3;q++){const R*c=d->tri[f]+3*q; for(int k=0;k<3;k++){R u=Rw[3*k]*c[0]+Rw[3*k+1]*c[1]+Rw[3*k+2]*c[2]+pw[k]; if(u<lo[k])lo[k]=u; if(u>hi[k])hi[k]=u;}}
  d->nsc=0; R mg=d->rmax+d->sth+0.0015f+sp*T*1.2f;
  for(int i=0;i<n;i++){R*x=A3(d->x,i); d->near[i]=0; if(x[0]<lo[0]-0.03f||x[0]>hi[0]+0.03f||x[1]<lo[1]-0.03f||x[1]>hi[1]+0.03f||x[2]<lo[2]-0.03f||x[2]>hi[2]+0.03f)continue;
    R q[3]={x[0]-pw[0],x[1]-pw[1],x[2]-pw[2]}; R l[3]={Rw[0]*q[0]+Rw[3]*q[1]+Rw[6]*q[2],Rw[1]*q[0]+Rw[4]*q[1]+Rw[7]*q[2],Rw[2]*q[0]+Rw[5]*q[1]+Rw[8]*q[2]};
    if(sp>0.001f&&l[2]<0.035f){int ins=1; for(int f=0;f<d->nf&&ins;f++)if(dot(d->pl[f],l)+d->pl[f][3]<-0.004f)ins=0; if(ins){d->awake[i]=1;d->still[i]=0;}} /* peas carried by a moving scoop never sleep */
    R*v=A3(d->v,i); R m2=mg+sqrtf(dot(v,v))*T*1.2f; int hit=0;
    for(int f=0;f<d->nf;f++){R o[3]; cpt(l,d->tri[f],d->tri[f]+3,d->tri[f]+6,o); R e[3]={l[0]-o[0],l[1]-o[1],l[2]-o[2]}; if(dot(e,e)<m2*m2)hit|=1<<f; else hz(AH(d->hs,i*MAXH+3+f));}
    if(hit){ if(!d->awake[i]&&sp>0.001f){d->awake[i]=1;d->still[i]=0;} d->near[i]=hit; d->sc[d->nsc++]=i; } }
  /* active list */
  d->nact=0; for(int i=0;i<n;i++)if(d->awake[i]){d->act[d->nact++]=i; const R*x=A3(d->x,i),*v=A3(d->v,i); R rc=d->rad[i]+0.0012f+sqrtf(dot(v,v))*T*1.25f; int a=cupnear(&d->cup[0],x,rc),b=cupnear(&d->cup[1],x,rc),c=x[2]<d->zb+rc; d->stat[i]=a|b<<1|c<<2; if(!a&&!b){hz(AH(d->hs,i*MAXH));hz(AH(d->hs,i*MAXH+1));} if(!c)hz(AH(d->hs,i*MAXH+2));}
  /* history chains over old active + frozen pairs, then swap */
  static int *oi=0,*oj=0,*fi=0,*fj=0;static R*oh=0,*fh=0;static int capo=0; if(capo<d->cap){capo=d->cap; free(oi);free(oj);free(fi);free(fj);free(oh);free(fh); oi=malloc(4*capo);oj=malloc(4*capo);fi=malloc(4*capo);fj=malloc(4*capo);oh=malloc(4*NH*(size_t)capo);fh=malloc(4*NH*(size_t)capo);}
  int no=0; for(int k=0;k<d->np;k++){R*h=AH(d->ph,k); if(h[0]!=0||h[1]!=0||h[2]!=0||h[3]!=0||h[4]!=0||h[5]!=0){oi[no]=d->pi[k];oj[no]=d->pj[k];memcpy(oh+NH*(size_t)no,h,4*NH);no++;}}
  int nq=d->np2; memcpy(fi,d->qi,4*nq);memcpy(fj,d->qj,4*nq);memcpy(fh,d->qh,4*NH*(size_t)nq);
  for(int i=0;i<n;i++)d->head[i]=-1; d->np2=0;
  for(int e=0;e<no;e++){int a=oi[e]; if(!d->awake[a]&&!d->awake[oj[e]]){int k=d->np2++;d->qi[k]=a;d->qj[k]=oj[e];memcpy(AH(d->qh,k),oh+NH*(size_t)e,4*NH);} else {d->nxt[e]=d->head[a];d->head[a]=e;}}
  for(int e=0;e<nq;e++){int a=fi[e]; if(!d->awake[a]&&!d->awake[fj[e]]){int k=d->np2++;d->qi[k]=a;d->qj[k]=fj[e];memcpy(AH(d->qh,k),fh+NH*(size_t)e,4*NH);} else {d->nxt[no+e]=d->head[a];d->head[a]=no+e;}}
  /* grid over the box around the awake peas; positions sorted by cell */
  static R *sx=0,*sy=0,*sz=0,*ss=0; static int *sid=0,*cst=0,*pc=0; static int capn=0,capc=0; if(capn<n+16){capn=n+16; free(sx);free(sy);free(sz);free(ss);free(sid);free(pc); sx=malloc(4*capn);sy=malloc(4*capn);sz=malloc(4*capn);ss=malloc(4*capn);sid=malloc(4*capn);pc=malloc(4*capn);}
  d->np=0; if(!d->nact)return; const R s0=0.0005f,smax=0.02f; R bl[3]={9,9,9},bh[3]={-9,-9,-9}; for(int q=0;q<d->nact;q++){const R*x=A3(d->x,d->act[q]); for(int k=0;k<3;k++){if(x[k]<bl[k])bl[k]=x[k]; if(x[k]>bh[k])bh[k]=x[k];}}
  R cs=d->cs; int g3[3]; for(int k=0;k<3;k++){bl[k]-=cs*1.01f+2*smax;bh[k]+=cs*1.01f+2*smax;} for(;;){ double t=1; for(int k=0;k<3;k++){g3[k]=(int)((bh[k]-bl[k])/cs)+1;t*=g3[k];} if(t<400000)break; cs*=1.3f; }
  int gx=g3[0],gy=g3[1],gz=g3[2],nc=gx*gy*gz; R ic=1/cs; if(capc<nc+2){capc=nc+2;free(cst);cst=malloc(4*(size_t)capc);} memset(cst,0,4*(size_t)(nc+2));
  for(int i=0;i<n;i++){const R*x=A3(d->x,i); if(x[0]<bl[0]||x[1]<bl[1]||x[2]<bl[2]||x[0]>=bh[0]||x[1]>=bh[1]||x[2]>=bh[2]){pc[i]=-1;continue;} int c=(ci((x[2]-bl[2])*ic,gz)*gy+ci((x[1]-bl[1])*ic,gy))*gx+ci((x[0]-bl[0])*ic,gx); pc[i]=c; cst[c+2]++;}
  for(int c=0;c<nc;c++)cst[c+2]+=cst[c+1];
  for(int i=0;i<n;i++)if(pc[i]>=0){int k=cst[pc[i]+1]++; const R*x=A3(d->x,i); sx[k]=x[0];sy[k]=x[1];sz[k]=x[2];sid[k]=i; R sj=0; if(d->awake[i]){const R*v=A3(d->v,i); sj=sqrtf(dot(v,v))*T*1.25f; if(sj<s0)sj=s0; if(sj>smax)sj=smax;} ss[k]=sj;}
  for(int q=0;q<d->nact;q++){int i=d->act[q]; const R*x=A3(d->x,i),*v=A3(d->v,i); R si=sqrtf(dot(v,v))*T*1.25f; if(si<s0)si=s0; if(si>smax)si=smax; const R need=d->rad[i]+d->rmax+2*si,n2=need*need;
    int x0=ci((x[0]-need-bl[0])*ic,gx),x1=ci((x[0]+need-bl[0])*ic,gx),y0=ci((x[1]-need-bl[1])*ic,gy),y1=ci((x[1]+need-bl[1])*ic,gy),z0=ci((x[2]-need-bl[2])*ic,gz),z1=ci((x[2]+need-bl[2])*ic,gz);
    for(int a=z0;a<=z1;a++)for(int b=y0;b<=y1;b++){ int r0=(a*gy+b)*gx; int k=cst[r0+x0],ke=cst[r0+x1+1];
#ifdef __AVX2__
      const __m256 X=_mm256_set1_ps(x[0]),Y=_mm256_set1_ps(x[1]),Z=_mm256_set1_ps(x[2]),N2=_mm256_set1_ps(n2);
      for(;k<ke;k+=8){ __m256 e0=_mm256_sub_ps(_mm256_loadu_ps(sx+k),X),e1=_mm256_sub_ps(_mm256_loadu_ps(sy+k),Y),e2=_mm256_sub_ps(_mm256_loadu_ps(sz+k),Z); int hm=_mm256_movemask_ps(_mm256_cmp_ps(_mm256_fmadd_ps(e0,e0,_mm256_fmadd_ps(e1,e1,_mm256_mul_ps(e2,e2))),N2,_CMP_LT_OQ)); if(ke-k<8)hm&=(1<<(ke-k))-1;
        while(hm){ int h=k+__builtin_ctz(hm); hm&=hm-1;
#else
      for(;k<ke;k++){ { int h=k; { R e0=sx[k]-x[0],e1=sy[k]-x[1],e2=sz[k]-x[2]; if(e0*e0+e1*e1+e2*e2>=n2)continue; }
#endif
          int j=sid[h]; if(j==i)continue; R sj=ss[h]; if(sj>si||(sj==si&&j<i))continue; R e[3]={x[0]-sx[h],x[1]-sy[h],x[2]-sz[h]}; R c2=d->rad[i]+d->rad[j]+si+sj; if(dot(e,e)<c2*c2)addpair(d,i,j,d->head,d->nxt,oi,oj,oh,no,fi,fj,fh); } }
    } }
}
static void pairs_scalar(D*d,int k0){ const R kn=d->kn,kt=d->kt,dt=d->dt; const Law law=d->law; const R ikt=1/kt,ikr=1/law.kr;
    for(int k=k0;k<d->np;k++){int i=d->pi[k],j=d->pj[k]; R*x=A3(d->x,i),*y=A3(d->x,j); R e0=x[0]-y[0],e1=x[1]-y[1],e2=x[2]-y[2]; R d2=e0*e0+e1*e1+e2*e2; const R ri=x[15],rj=y[15],rr=ri+rj; R*h=AH(d->ph,k);
      if(d2>=rr*rr){if(h[0]!=0||h[3]!=0)hz(h);continue;}
      R l=sqrtf(d2)+1e-12f,il=1/l,n0=e0*il,n1=e1*il,n2=e2*il,de=rr-l; R*v=A3(d->v,i),*u2=A3(d->v,j),*w=A3(d->w,i),*z=A3(d->w,j);
      R s0=ri*w[0]+rj*z[0],s1=ri*w[1]+rj*z[1],s2=ri*w[2]+rj*z[2];
      R v0=v[0]-u2[0]-(s1*n2-s2*n1),v1=v[1]-u2[1]-(s2*n0-s0*n2),v2=v[2]-u2[2]-(s0*n1-s1*n0); R vn=v0*n0+v1*n1+v2*n2;
      R fn=kn*de-law.sm*vn; if(fn<0)fn=0;
      const R gt=law.gt; R hn=h[0]*n0+h[1]*n1+h[2]*n2; R t0=v0-vn*n0,t1=v1-vn*n1,t2=v2-vn*n2;
      h[0]+=t0*dt-hn*n0;h[1]+=t1*dt-hn*n1;h[2]+=t2*dt-hn*n2; R f0=-kt*h[0]-gt*t0,f1=-kt*h[1]-gt*t1,f2=-kt*h[2]-gt*t2;
      R q2=f0*f0+f1*f1+f2*f2,lim=d->mupp*fn; if(q2>lim*lim){R c=lim/(sqrtf(q2)+1e-20f);f0*=c;f1*=c;f2*=c;h[0]=-f0*ikt;h[1]=-f1*ikt;h[2]=-f2*ikt;}
      R*fi=A3(d->f,i),*fj=A3(d->f,j),*ti=A3(d->t,i),*tj=A3(d->t,j); R F0=fn*n0+f0,F1=fn*n1+f1,F2=fn*n2+f2; fi[0]+=F0;fi[1]+=F1;fi[2]+=F2;fj[0]-=F0;fj[1]-=F1;fj[2]-=F2;
      R c0=n1*f2-n2*f1,c1=n2*f0-n0*f2,c2=n0*f1-n1*f0; ti[0]-=ri*c0;ti[1]-=ri*c1;ti[2]-=ri*c2;tj[0]-=rj*c0;tj[1]-=rj*c1;tj[2]-=rj*c2;
      const R re=0.5f*rr,kr=law.kr,cr=law.cr; R r0=w[0]-z[0],r1=w[1]-z[1],r2=w[2]-z[2]; h[3]+=r0*dt;h[4]+=r1*dt;h[5]+=r2*dt; R m0=-kr*h[3]-cr*r0,m1=-kr*h[4]-cr*r1,m2=-kr*h[5]-cr*r2;
      R mm=m0*m0+m1*m1+m2*m2,ml=d->mur*re*fn; if(mm>ml*ml){R c=ml/(sqrtf(mm)+1e-20f);m0*=c;m1*=c;m2*=c;h[3]=-m0*ikr;h[4]=-m1*ikr;h[5]=-m2*ikr;} ti[0]+=m0;ti[1]+=m1;ti[2]+=m2;tj[0]-=m0;tj[1]-=m1;tj[2]-=m2;
    }
}
#ifdef __AVX2__
#define V __m256
#define S1(a) _mm256_set1_ps(a)
static inline void tr8(V*r){ /* 8x8 transpose */
  V a0=_mm256_unpacklo_ps(r[0],r[1]),a1=_mm256_unpackhi_ps(r[0],r[1]),a2=_mm256_unpacklo_ps(r[2],r[3]),a3=_mm256_unpackhi_ps(r[2],r[3]),a4=_mm256_unpacklo_ps(r[4],r[5]),a5=_mm256_unpackhi_ps(r[4],r[5]),a6=_mm256_unpacklo_ps(r[6],r[7]),a7=_mm256_unpackhi_ps(r[6],r[7]);
  V b0=_mm256_shuffle_ps(a0,a2,0x44),b1=_mm256_shuffle_ps(a0,a2,0xEE),b2=_mm256_shuffle_ps(a1,a3,0x44),b3=_mm256_shuffle_ps(a1,a3,0xEE),b4=_mm256_shuffle_ps(a4,a6,0x44),b5=_mm256_shuffle_ps(a4,a6,0xEE),b6=_mm256_shuffle_ps(a5,a7,0x44),b7=_mm256_shuffle_ps(a5,a7,0xEE);
  r[0]=_mm256_permute2f128_ps(b0,b4,0x20);r[1]=_mm256_permute2f128_ps(b1,b5,0x20);r[2]=_mm256_permute2f128_ps(b2,b6,0x20);r[3]=_mm256_permute2f128_ps(b3,b7,0x20);r[4]=_mm256_permute2f128_ps(b0,b4,0x31);r[5]=_mm256_permute2f128_ps(b1,b5,0x31);r[6]=_mm256_permute2f128_ps(b2,b6,0x31);r[7]=_mm256_permute2f128_ps(b3,b7,0x31); }
/* same law as pairs_scalar, eight pairs at a time */
static void pairs(D*d){ const V kn=S1(d->kn),kt=S1(d->kt),dt=S1(d->dt),sm=S1(d->law.sm),gt=S1(d->law.gt),kr=S1(d->law.kr),cr=S1(d->law.cr),ikt=S1(1/d->kt),ikr=S1(1/d->law.kr),mu=S1(d->mupp),mur=S1(0.5f*d->mur),one=S1(1),zero=_mm256_setzero_ps(),eps=S1(1e-24f);
  R*B=d->x; int k=0; for(;k+8<=d->np;k+=8){ const int*pi=d->pi+k,*pj=d->pj+k; V a[8],b[8],c[8],e[8]; for(int q=0;q<8;q++){const R*u=B+ST*(size_t)pi[q],*w=B+ST*(size_t)pj[q]; a[q]=_mm256_load_ps(u);b[q]=_mm256_load_ps(w);c[q]=_mm256_load_ps(u+8);e[q]=_mm256_load_ps(w+8);}
    tr8(a);tr8(b); V wi2,wj2,ri,rj; { V t[8]; memcpy(t,c,sizeof t); tr8(t); wi2=t[0];ri=t[7]; memcpy(t,e,sizeof t); tr8(t); wj2=t[0];rj=t[7]; }
    V e0=_mm256_sub_ps(a[0],b[0]),e1=_mm256_sub_ps(a[1],b[1]),e2=_mm256_sub_ps(a[2],b[2]); V d2=_mm256_fmadd_ps(e0,e0,_mm256_fmadd_ps(e1,e1,_mm256_mul_ps(e2,e2))); V rr=_mm256_add_ps(ri,rj); V m=_mm256_cmp_ps(d2,_mm256_mul_ps(rr,rr),_CMP_LT_OQ); int mb=_mm256_movemask_ps(m);
    R*H=AH(d->ph,k); if(!mb){memset(H,0,8*NH*4);continue;}
    V h[8]; for(int q=0;q<6;q++)h[q]=_mm256_set_ps(H[42+q],H[36+q],H[30+q],H[24+q],H[18+q],H[12+q],H[6+q],H[q]);
    V l=_mm256_sqrt_ps(_mm256_add_ps(d2,eps)),il=_mm256_div_ps(one,l),n0=_mm256_mul_ps(e0,il),n1=_mm256_mul_ps(e1,il),n2=_mm256_mul_ps(e2,il),de=_mm256_sub_ps(rr,l);
    V s0=_mm256_fmadd_ps(ri,a[6],_mm256_mul_ps(rj,b[6])),s1=_mm256_fmadd_ps(ri,a[7],_mm256_mul_ps(rj,b[7])),s2=_mm256_fmadd_ps(ri,wi2,_mm256_mul_ps(rj,wj2));
    V v0=_mm256_sub_ps(_mm256_sub_ps(a[3],b[3]),_mm256_fmsub_ps(s1,n2,_mm256_mul_ps(s2,n1))),v1=_mm256_sub_ps(_mm256_sub_ps(a[4],b[4]),_mm256_fmsub_ps(s2,n0,_mm256_mul_ps(s0,n2))),v2=_mm256_sub_ps(_mm256_sub_ps(a[5],b[5]),_mm256_fmsub_ps(s0,n1,_mm256_mul_ps(s1,n0)));
    V vn=_mm256_fmadd_ps(v0,n0,_mm256_fmadd_ps(v1,n1,_mm256_mul_ps(v2,n2))); V fn=_mm256_max_ps(zero,_mm256_fnmadd_ps(sm,vn,_mm256_mul_ps(kn,de))); fn=_mm256_and_ps(fn,m);
    V hn=_mm256_fmadd_ps(h[0],n0,_mm256_fmadd_ps(h[1],n1,_mm256_mul_ps(h[2],n2))); V t0=_mm256_fnmadd_ps(vn,n0,v0),t1=_mm256_fnmadd_ps(vn,n1,v1),t2=_mm256_fnmadd_ps(vn,n2,v2);
    h[0]=_mm256_add_ps(h[0],_mm256_fmsub_ps(t0,dt,_mm256_mul_ps(hn,n0)));h[1]=_mm256_add_ps(h[1],_mm256_fmsub_ps(t1,dt,_mm256_mul_ps(hn,n1)));h[2]=_mm256_add_ps(h[2],_mm256_fmsub_ps(t2,dt,_mm256_mul_ps(hn,n2)));
#define NEG(x) _mm256_sub_ps(zero,x)
    V f0=NEG(_mm256_fmadd_ps(kt,h[0],_mm256_mul_ps(gt,t0))),f1=NEG(_mm256_fmadd_ps(kt,h[1],_mm256_mul_ps(gt,t1))),f2=NEG(_mm256_fmadd_ps(kt,h[2],_mm256_mul_ps(gt,t2)));
    V q2=_mm256_fmadd_ps(f0,f0,_mm256_fmadd_ps(f1,f1,_mm256_mul_ps(f2,f2))),lim=_mm256_mul_ps(mu,fn); V sl=_mm256_cmp_ps(q2,_mm256_mul_ps(lim,lim),_CMP_GT_OQ); V sc=_mm256_blendv_ps(one,_mm256_div_ps(lim,_mm256_sqrt_ps(_mm256_add_ps(q2,eps))),sl);
    f0=_mm256_mul_ps(f0,sc);f1=_mm256_mul_ps(f1,sc);f2=_mm256_mul_ps(f2,sc); h[0]=_mm256_blendv_ps(h[0],NEG(_mm256_mul_ps(f0,ikt)),sl);h[1]=_mm256_blendv_ps(h[1],NEG(_mm256_mul_ps(f1,ikt)),sl);h[2]=_mm256_blendv_ps(h[2],NEG(_mm256_mul_ps(f2,ikt)),sl);
    V F0=_mm256_fmadd_ps(fn,n0,f0),F1=_mm256_fmadd_ps(fn,n1,f1),F2=_mm256_fmadd_ps(fn,n2,f2); V c0=_mm256_fmsub_ps(n1,f2,_mm256_mul_ps(n2,f1)),c1=_mm256_fmsub_ps(n2,f0,_mm256_mul_ps(n0,f2)),c2=_mm256_fmsub_ps(n0,f1,_mm256_mul_ps(n1,f0));
    V r0=_mm256_sub_ps(a[6],b[6]),r1=_mm256_sub_ps(a[7],b[7]),r2=_mm256_sub_ps(wi2,wj2); h[3]=_mm256_fmadd_ps(r0,dt,h[3]);h[4]=_mm256_fmadd_ps(r1,dt,h[4]);h[5]=_mm256_fmadd_ps(r2,dt,h[5]);
    V m0=NEG(_mm256_fmadd_ps(kr,h[3],_mm256_mul_ps(cr,r0))),m1=NEG(_mm256_fmadd_ps(kr,h[4],_mm256_mul_ps(cr,r1))),m2=NEG(_mm256_fmadd_ps(kr,h[5],_mm256_mul_ps(cr,r2))); V mm=_mm256_fmadd_ps(m0,m0,_mm256_fmadd_ps(m1,m1,_mm256_mul_ps(m2,m2))),ml=_mm256_mul_ps(_mm256_mul_ps(mur,rr),fn);
    sl=_mm256_cmp_ps(mm,_mm256_mul_ps(ml,ml),_CMP_GT_OQ); sc=_mm256_blendv_ps(one,_mm256_div_ps(ml,_mm256_sqrt_ps(_mm256_add_ps(mm,S1(1e-34f)))),sl); m0=_mm256_mul_ps(m0,sc);m1=_mm256_mul_ps(m1,sc);m2=_mm256_mul_ps(m2,sc); h[3]=_mm256_blendv_ps(h[3],NEG(_mm256_mul_ps(m0,ikr)),sl);h[4]=_mm256_blendv_ps(h[4],NEG(_mm256_mul_ps(m1,ikr)),sl);h[5]=_mm256_blendv_ps(h[5],NEG(_mm256_mul_ps(m2,ikr)),sl);
    { R T[8][8] __attribute__((aligned(32))); V z[8]; for(int q=0;q<6;q++)z[q]=_mm256_and_ps(h[q],m); z[6]=z[7]=zero; tr8(z); for(int q=0;q<8;q++)_mm256_store_ps(T[q],z[q]); for(int q=0;q<8;q++)memcpy(H+NH*q,T[q],4*NH); }
    F0=_mm256_and_ps(F0,m);F1=_mm256_and_ps(F1,m);F2=_mm256_and_ps(F2,m);c0=_mm256_and_ps(c0,m);c1=_mm256_and_ps(c1,m);c2=_mm256_and_ps(c2,m);m0=_mm256_and_ps(m0,m);m1=_mm256_and_ps(m1,m);m2=_mm256_and_ps(m2,m);
    V A[8]={zero,F0,F1,F2,_mm256_fnmadd_ps(ri,c0,m0),_mm256_fnmadd_ps(ri,c1,m1),_mm256_fnmadd_ps(ri,c2,m2),zero},G[8]={zero,F0,F1,F2,_mm256_fmadd_ps(rj,c0,m0),_mm256_fmadd_ps(rj,c1,m1),_mm256_fmadd_ps(rj,c2,m2),zero}; tr8(A);tr8(G);
    for(int q=0;q<8;q++)if(mb>>q&1){R*u=B+ST*(size_t)pi[q]+8,*w=B+ST*(size_t)pj[q]+8; _mm256_store_ps(u,_mm256_add_ps(_mm256_load_ps(u),A[q])); _mm256_store_ps(w,_mm256_sub_ps(_mm256_load_ps(w),G[q]));}
  } pairs_scalar(d,k); }
#else
static void pairs(D*d){pairs_scalar(d,0);}
#endif
/* pose: (nstep/sub+1) x 12 (row-major R, p), sub steps between two poses, linear in between */
void dem_run(D*d,int nstep,const double*pose,int sub){
  R dt=d->dt; const R g=d->g;
  for(int s=0;s<nstep;s++){
    int k0=s/sub; double u=(double)(s%sub)/sub; const double*a=pose+12*k0,*b=a+12; R Rw[9],pw[3],Rd[9],pd[3]; double it=1.0/(sub*dt); R sp=0;
    for(int k=0;k<9;k++){Rw[k]=a[k]+(b[k]-a[k])*u; Rd[k]=(b[k]-a[k])*it;} for(int k=0;k<3;k++){pw[k]=a[9+k]+(b[9+k]-a[9+k])*u; pd[k]=(b[9+k]-a[9+k])*it;}
    if(d->step%d->nreb==0){ for(int f=0;f<d->nf;f++)for(int q=0;q<3;q++){const R*c=d->tri[f]+3*q; R vv[3]; for(int k=0;k<3;k++)vv[k]=Rd[3*k]*c[0]+Rd[3*k+1]*c[1]+Rd[3*k+2]*c[2]+pd[k]; R l=sqrtf(dot(vv,vv)); if(l>sp)sp=l;} rebuild(d,Rw,pw,sp); }
    d->step++; d->stat_act+=d->nact; d->stat_pairs+=d->np;
    for(int q=0;q<d->nact;q++){int i=d->act[q];R*f=A3(d->f,i),*t=A3(d->t,i);f[0]=f[1]=0;f[2]=-d->m[i]*g;t[0]=t[1]=t[2]=0;}
    /* pea - pea */
    pairs(d);
    /* pea - static bodies */
    static const R v0[3]={0,0,0};
    for(int q=0;q<d->nact;q++){int i=d->act[q]; const int fl=d->stat[i]; if(!fl)continue; int in=0; if(fl&1)cupc(d,i,&d->cup[0],0,&in); if(!in&&fl&2)cupc(d,i,&d->cup[1],1,&in); if(!in&&fl&4){R de=d->zb+d->rad[i]-d->x[ST*(size_t)i+2]; if(de>0){R nn[3]={0,0,1}; wall(d,i,de,nn,v0,d->mub,AH(d->hs,i*MAXH+2));}}}
    /* pea - scoop */
    for(int q=0;q<d->nsc;q++){int i=d->sc[q]; if(!d->awake[i])continue; R*x=A3(d->x,i); R e[3]={x[0]-pw[0],x[1]-pw[1],x[2]-pw[2]}; R lc[3]={Rw[0]*e[0]+Rw[3]*e[1]+Rw[6]*e[2],Rw[1]*e[0]+Rw[4]*e[1]+Rw[7]*e[2],Rw[2]*e[0]+Rw[5]*e[1]+Rw[8]*e[2]};
      R un[NF][3];int nu=0; R rr=d->rad[i]+d->sth;
      for(int f=0;f<d->nf;f++){if(!(d->near[i]>>f&1))continue; R o[3]; cpt(lc,d->tri[f],d->tri[f]+3,d->tri[f]+6,o); R c[3]={lc[0]-o[0],lc[1]-o[1],lc[2]-o[2]}; R d2=dot(c,c); R*h=AH(d->hs,i*MAXH+3+f); if(d2>=rr*rr){hz(h);continue;}
        R l=sqrtf(d2)+1e-9f; R nl[3]={c[0]/l,c[1]/l,c[2]/l}; int dup=0; for(int k=0;k<nu;k++)if(dot(un[k],nl)>0.985f)dup=1; if(dup){hz(h);continue;} memcpy(un[nu++],nl,12);
        R nw[3],vs[3]; for(int k=0;k<3;k++){nw[k]=Rw[3*k]*nl[0]+Rw[3*k+1]*nl[1]+Rw[3*k+2]*nl[2]; vs[k]=Rd[3*k]*o[0]+Rd[3*k+1]*o[1]+Rd[3*k+2]*o[2]+pd[k];}
        wall(d,i,rr-l,nw,vs,d->mus,h); } }
    /* integrate */
    R vs2=d->vs*d->vs; int last=(d->step%d->nreb==0);
    for(int q=0;q<d->nact;q++){int i=d->act[q]; R*x=A3(d->x,i),*v=A3(d->v,i),*w=A3(d->w,i),*f=A3(d->f,i),*t=A3(d->t,i); R im=dt/d->m[i],iw=dt*d->iI[i];
      for(int k=0;k<3;k++){v[k]+=im*f[k];w[k]+=iw*t[k];x[k]+=dt*v[k];}
      if(last){ R*u=d->qt+4*i; R hh=0.5f*dt*d->nreb; R a=u[0],b=u[1],c=u[2],e2=u[3]; u[0]+=hh*(-w[0]*b-w[1]*c-w[2]*e2);u[1]+=hh*(w[0]*a+w[1]*e2-w[2]*c);u[2]+=hh*(w[1]*a+w[2]*b-w[0]*e2);u[3]+=hh*(w[2]*a+w[0]*c-w[1]*b); R nq=1/sqrtf(u[0]*u[0]+u[1]*u[1]+u[2]*u[2]+u[3]*u[3]); for(int k=0;k<4;k++)u[k]*=nq;
        R e=dot(v,v)+0.25f*d->rad[i]*d->rad[i]*dot(w,w); if(e<vs2){ if(++d->still[i]>d->nst){d->awake[i]=0; for(int k=0;k<3;k++)v[k]=w[k]=0;} } else if(e>d->vw*d->vw) d->still[i]=0; else if(d->still[i]>0) d->still[i]--; } }
  }
}
