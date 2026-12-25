// Discrete element simulation of dried peas (rigid clumps of 1..3 spheres).
// Forces: gravity, contact (linear spring + dashpot), Coulomb friction with
// tangential spring history, optional rolling resistance.  Walls are convex
// planar polygons (box, tray, table: fixed; scoop: moves with the robot).
// Resting peas are put to sleep and woken by moving neighbours (speed only).
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
typedef double R;
// single simulation per process at a time (work buffers in rebuild() are static)
#define MAXV 40
#define MAXW 160
#define MAXC 10
#define NS 1     // spheres per pea (constant, so that the divisions below vanish)
#define CAP 40   // pair slots per sphere (partners with a higher index)
typedef struct {R kn,gn,gt,mu,mur;} Mat;            // pair material
typedef struct {int nv,mov,mat;R p[MAXV][3],n[3],c[3],rad;R en[MAXV][3];R half;} Wall;
typedef struct {
  int n,ns,N; R r[3],off[3][3],m,I,Rb,dt,g; Mat pp,pw[8];
  R *x,*v,*w,*q,*f,*t; // n*3 (q n*4)
  R *sx,*arm;          // sphere centre and arm, N*3
  uint8_t *sleep,*wakeme; int *calm;
  // sphere pair list
  int np; int *pj; float *hist; uint8_t *kind; int *act; int nact; int *cnt; // pair k of sphere i sits at i*CAP+k
  int nw; Wall w0[MAXW]; Wall wc[MAXW];
  int *wn,*wid; float *wh;  // per sphere candidates N*MAXC
  R vs,ws; int calmN; R T,skin; int nreb; double ncon; int *cellh,*nextc; R *sr;
  R Fw[8][3]; R tcur; int nawake; int *al; uint8_t *cellf;
  R mt[12],mv[3],mw[3];
} Sim;
static inline R dot(const R*a,const R*b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
static inline void cross(const R*a,const R*b,R*c){R x=a[1]*b[2]-a[2]*b[1],y=a[2]*b[0]-a[0]*b[2],z=a[0]*b[1]-a[1]*b[0];c[0]=x;c[1]=y;c[2]=z;}
static void rotq(const R*q,const R*a,R*o){ // q = w,x,y,z
  R t[3],u[3]={q[1],q[2],q[3]};cross(u,a,t);t[0]*=2;t[1]*=2;t[2]*=2;R c[3];cross(u,t,c);
  for(int k=0;k<3;k++)o[k]=a[k]+q[0]*t[k]+c[k];}
static void spheres(Sim*s,int i){for(int k=0;k<NS;k++){int a=(i*NS+k)*3;R o[3];rotq(s->q+4*i,s->off[k],o);
  for(int d=0;d<3;d++){s->arm[a+d]=o[d];s->sx[a+d]=s->x[3*i+d]+o[d];}}}
Sim*dem_new(int n,int ns,const R*rad,const R*off,R m,R I,R dt,const R*pp,const R*pw,int nmat){
  Sim*s=calloc(1,sizeof(Sim));s->n=n;s->ns=ns;s->N=n*ns;s->m=m;s->I=I;s->dt=dt;s->g=9.81;
  for(int k=0;k<ns;k++){s->r[k]=rad[k];for(int d=0;d<3;d++)s->off[k][d]=off[3*k+d];R b=rad[k]+sqrt(dot(off+3*k,off+3*k));if(b>s->Rb)s->Rb=b;}
  memcpy(&s->pp,pp,sizeof(Mat));for(int k=0;k<nmat;k++)memcpy(&s->pw[k],pw+5*k,sizeof(Mat));
  s->x=calloc(3*n,8);s->v=calloc(3*n,8);s->w=calloc(3*n,8);s->q=calloc(4*n,8);s->f=calloc(3*n,8);s->t=calloc(3*n,8);
  s->sx=calloc(3*s->N,8);s->arm=calloc(3*s->N,8);s->sleep=calloc(n,1);s->wakeme=calloc(n,1);s->calm=calloc(n,4);s->al=calloc(n,4);
  {size_t c=(size_t)s->N*CAP;s->pj=malloc(4*c);s->hist=calloc(c,24);s->kind=calloc(c,1);s->act=malloc(4*c);s->cnt=calloc(s->N,4);}s->nreb=0;
  s->wn=calloc(s->N,4);s->wid=calloc(s->N*MAXC,4);s->wh=calloc((size_t)s->N*MAXC,24);
  s->vs=.008;s->ws=3;s->calmN=100;s->T=.004;s->skin=.0008;return s;}
void dem_free(Sim*s){free(s->x);free(s->v);free(s->w);free(s->q);free(s->f);free(s->t);free(s->sx);free(s->arm);free(s->sleep);free(s->wakeme);free(s->calm);free(s->pj);free(s->hist);free(s->kind);free(s->act);free(s->cnt);free(s->wn);free(s->wid);free(s->wh);free(s);}
void dem_opts(Sim*s,R vs,R ws,int calmN,R T,R skin){s->vs=vs;s->ws=ws;s->calmN=calmN;s->T=T;s->skin=skin;}
int dem_wall(Sim*s,const R*p,int nv,int mov,int mat,R half){
  Wall*w=&s->w0[s->nw];w->nv=nv;w->mov=mov;w->mat=mat;w->half=half;for(int i=0;i<nv;i++)for(int d=0;d<3;d++)w->p[i][d]=p[3*i+d];
  s->wc[s->nw]=*w;return s->nw++;}
static void wfin(Wall*w){R c[3]={0,0,0};for(int i=0;i<w->nv;i++)for(int d=0;d<3;d++)c[d]+=w->p[i][d]/w->nv;
  R n[3]={0,0,0};for(int i=0;i<w->nv;i++){R a[3],b[3],x[3];int j=(i+1)%w->nv;for(int d=0;d<3;d++){a[d]=w->p[i][d]-c[d];b[d]=w->p[j][d]-c[d];}cross(a,b,x);for(int d=0;d<3;d++)n[d]+=x[d];}
  R l=sqrt(dot(n,n));for(int d=0;d<3;d++){w->n[d]=n[d]/l;w->c[d]=c[d];}w->rad=0;
  for(int i=0;i<w->nv;i++){int j=(i+1)%w->nv;R e[3],a[3];for(int d=0;d<3;d++){e[d]=w->p[j][d]-w->p[i][d];a[d]=w->p[i][d]-c[d];}
    cross(w->n,e,w->en[i]);R q=sqrt(dot(a,a));if(q>w->rad)w->rad=q;}}  // en points inwards
static void pose(Sim*s,const R*M,const R*v,const R*w){memcpy(s->mt,M,96);memcpy(s->mv,v,24);memcpy(s->mw,w,24);
  for(int k=0;k<s->nw;k++)if(s->w0[k].mov){Wall*a=&s->w0[k],*b=&s->wc[k];b->nv=a->nv;b->mov=1;b->mat=a->mat;b->half=a->half;
    for(int i=0;i<a->nv;i++)for(int d=0;d<3;d++)b->p[i][d]=M[3*d]*a->p[i][0]+M[3*d+1]*a->p[i][1]+M[3*d+2]*a->p[i][2]+M[9+d];wfin(b);}}
// closest point of polygon to c
static void closest(const Wall*w,const R*c,R*o){
  R a[3]={c[0]-w->c[0],c[1]-w->c[1],c[2]-w->c[2]};R h=dot(a,w->n);R p[3];for(int d=0;d<3;d++)p[d]=c[d]-h*w->n[d];
  int in=1;for(int i=0;i<w->nv&&in;i++){R b[3]={p[0]-w->p[i][0],p[1]-w->p[i][1],p[2]-w->p[i][2]};if(dot(b,w->en[i])<0)in=0;}
  if(in){memcpy(o,p,24);return;}
  R best=1e9;for(int i=0;i<w->nv;i++){int j=(i+1)%w->nv;R e[3],b[3];for(int d=0;d<3;d++){e[d]=w->p[j][d]-w->p[i][d];b[d]=c[d]-w->p[i][d];}
    R u=dot(b,e)/dot(e,e);u=u<0?0:u>1?1:u;R z[3],dd=0;for(int d=0;d<3;d++){z[d]=w->p[i][d]+u*e[d];dd+=(z[d]-c[d])*(z[d]-c[d]);}
    if(dd<best){best=dd;memcpy(o,z,24);}}}
static void rebuild(Sim*s){
  const int ns=NS;int N=s->N;
  R rm=0;for(int k=0;k<ns;k++)if(s->r[k]>rm)rm=s->r[k];
  R lo[3]={1e9,1e9,1e9},hi[3]={-1e9,-1e9,-1e9};
  for(int i=0;i<N;i++)for(int d=0;d<3;d++){R a=s->sx[3*i+d];if(a<lo[d])lo[d]=a;if(a>hi[d])hi[d]=a;}
  R T=s->T,cs=2*rm+s->skin+1.05*T;R ic=1/cs;int nc[3];for(int d=0;d<3;d++)nc[d]=(int)((hi[d]-lo[d])*ic)+1; // the cell margin covers relative speeds up to ~1 m/s
  size_t tot=(size_t)nc[0]*nc[1]*nc[2];static int*head,*tmp;static size_t hc;static int*cell,*order;static float*px;static int nn;static uint8_t*fl;
  if(tot+1>hc){free(head);free(tmp);free(fl);hc=tot*2+1;head=malloc(4*hc);tmp=malloc(4*hc);fl=malloc(hc);}
  if(N>nn){free(cell);free(order);free(px);nn=N;cell=malloc(4*N);order=malloc(4*N);px=malloc(16*(size_t)N+64);}
  memset(head,0,4*(tot+1));
  for(int i=0;i<N;i++){const R*x=s->sx+3*i;cell[i]=((int)((x[0]-lo[0])*ic)*nc[1]+(int)((x[1]-lo[1])*ic))*nc[2]+(int)((x[2]-lo[2])*ic);head[cell[i]+1]++;}
  for(size_t c=0;c<tot;c++)head[c+1]+=head[c];memcpy(tmp,head,4*(tot+1));
  for(int i=0;i<N;i++){int k=tmp[cell[i]]++;order[k]=i;}
  float*X=px,*Y=px+N,*Z=px+2*(size_t)N,*SP=px+3*(size_t)N;for(int k=0;k<N;k++){const R*x=s->sx+3*order[k];X[k]=x[0]-lo[0];Y[k]=x[1]-lo[1];Z[k]=x[2]-lo[2];const R*u=s->v+3*(order[k]/ns);SP[k]=T*sqrt(dot(u,u));}
  // cells whose neighbourhood holds an awake body; elsewhere the old list is still right
  memset(fl,s->nreb?0:1,tot);
  if(s->nreb)for(int z=0;z<s->nawake;z++)for(int k=0;k<ns;k++){R*x=s->sx+3*(s->al[z]*ns+k);int c[3];for(int d=0;d<3;d++)c[d]=(int)((x[d]-lo[d])*ic);
    for(int a=c[0]-1;a<=c[0]+1;a++)if(a>=0&&a<nc[0])for(int b=c[1]-1;b<=c[1]+1;b++)if(b>=0&&b<nc[1])for(int e=c[2]-1;e<=c[2]+1;e++)if(e>=0&&e<nc[2])fl[(a*nc[1]+b)*nc[2]+e]=1;}
  s->nact=0;
  for(int i=0;i<N;i++){
    if(!fl[cell[i]])continue;
    int bi=i/ns;R*vi=s->v+3*bi;int np=i*CAP,end=np+CAP,on=s->cnt[i];int opj[CAP];float oh[CAP*6];uint8_t okd[CAP]; // old entries of i: source of the contact histories
    memcpy(opj,s->pj+np,4*on);memcpy(oh,s->hist+6*(size_t)np,24*on);memcpy(okd,s->kind+np,on);
    const R*xx=s->sx+3*i;float x0=xx[0]-lo[0],x1=xx[1]-lo[1],x2=xx[2]-lo[2];int sl=s->sleep[bi];
    int c0=(int)((xx[0]-lo[0])*ic),c1=(int)((xx[1]-lo[1])*ic),c2=(int)((xx[2]-lo[2])*ic);
    int e0=c2>0?c2-1:0,e1=c2+1<nc[2]?c2+1:c2;float cm=cs*cs,ci=2*rm+s->skin+T*sqrt(dot(vi,vi))+1e-6;
    for(int a=c0-1;a<=c0+1;a++)if(a>=0&&a<nc[0])for(int b=c1-1;b<=c1+1;b++)if(b>=0&&b<nc[1]){
      int base=(a*nc[1]+b)*nc[2],k0=head[base+e0],k1=head[base+e1+1];float dd[64];int keep[64],id[64],ni=0;if(k1-k0>64)k1=k0+64;int m=k1-k0;
      // distance test with an upper bound of the approach speed, then the exact test for the few that remain
      for(int k=0;k<m;k++){float dx=X[k0+k]-x0,dy=Y[k0+k]-x1,dz=Z[k0+k]-x2,l=ci+SP[k0+k];dd[k]=dx*dx+dy*dy+dz*dz;keep[k]=(dd[k]<=l*l)&(order[k0+k]>i);}
      for(int k=0;k<m;k++){id[ni]=k;ni+=keep[k];}
      for(int u=0;u<ni;u++){int k=id[u];if(dd[k]>cm)continue;int j=order[k0+k];int bj=j/ns;if(bj==bi)continue;
        R c=s->r[i%ns]+s->r[j%ns]+s->skin;
        if(!(sl&&s->sleep[bj])){R*vj=s->v+3*bj;R a0=vi[0]-vj[0],a1=vi[1]-vj[1],a2=vi[2]-vj[2];R v2=a0*a0+a1*a1+a2*a2;if(v2>1e-4)c+=sqrt(v2)*T;s->act[s->nact]=np;}
        if(dd[k]>c*c||np>=end)continue;if(!(sl&&s->sleep[bj]))s->nact++;
        s->pj[np]=j;float*h=s->hist+6*(size_t)np;memset(h,0,24);s->kind[np]=0;
        for(int o=0;o<on;o++)if(opj[o]==j){memcpy(h,oh+6*o,24);s->kind[np]=okd[o];break;}
        np++;}}
    s->np+=np-i*CAP-on;s->cnt[i]=np-i*CAP;
  }
  // walls
  for(int z=0;z<s->nawake;z++)for(int ks=0;ks<ns;ks++){int bi=s->al[z],i=bi*ns+ks;R*x=s->sx+3*i,*v=s->v+3*bi;int*id=s->wid+i*MAXC;float*h=s->wh+(size_t)6*i*MAXC;
    int oid[MAXC],on=s->wn[i];float ohh[MAXC*6];memcpy(oid,id,4*on);memcpy(ohh,h,24*on);int c=0;
    for(int k=0;k<s->nw&&c<MAXC;k++){Wall*w=&s->wc[k];R a[3]={x[0]-w->c[0],x[1]-w->c[1],x[2]-w->c[2]};
      R u[3]={v[0],v[1],v[2]};if(w->mov){R rv[3],ar[3]={x[0]-s->mt[9],x[1]-s->mt[10],x[2]-s->mt[11]};cross(s->mw,ar,rv);for(int d=0;d<3;d++)u[d]-=s->mv[d]+rv[d];}
      R mg=s->r[i%ns]+w->half+s->skin+sqrt(dot(u,u))*T;R nd=dot(a,w->n);if(fabs(nd)>mg)continue;if(dot(a,a)>(w->rad+mg)*(w->rad+mg))continue;
      R o[3];closest(w,x,o);R dd=(o[0]-x[0])*(o[0]-x[0])+(o[1]-x[1])*(o[1]-x[1])+(o[2]-x[2])*(o[2]-x[2]);if(dd>mg*mg)continue;
      id[c]=k;memset(h+6*c,0,24);for(int q=0;q<on;q++)if(oid[q]==k){memcpy(h+6*c,ohh+6*q,24);break;}c++;}
    s->wn[i]=c;}
  s->nreb++;}
// contact force. n from j to i, pen>0; vr = v_i-v_j at contact; returns force on i in F and rolling torque on i
static inline R law(const Mat*m,R meff,R ri,R pen,const R*n,const R*vr,const R*wr,float*h,R dt,R*F,R*Tq){
  R vn=dot(vr,n);R fn=m->kn*pen-m->gn*meff*vn;if(fn<0)fn=0;
  R vt[3];R hn=h[0]*n[0]+h[1]*n[1]+h[2]*n[2];R xi[3],ft[3],l2=0;R kt=m->kn*(2./7.)*2;
  for(int d=0;d<3;d++){vt[d]=vr[d]-vn*n[d];xi[d]=h[d]-hn*n[d]+vt[d]*dt;ft[d]=-kt*xi[d]-m->gt*meff*vt[d];l2+=ft[d]*ft[d];}
  R lim=m->mu*fn;if(l2>lim*lim){R q=l2>0?lim/sqrt(l2):0;for(int d=0;d<3;d++){ft[d]*=q;xi[d]=-(ft[d]+m->gt*meff*vt[d])/kt;}
    R a=dot(xi,xi)*kt*kt;if(a>lim*lim){a=lim/sqrt(a);for(int d=0;d<3;d++)xi[d]*=a;}}
  for(int d=0;d<3;d++){h[d]=xi[d];F[d]=fn*n[d]+ft[d];}
  if(m->mur>0){ // elastic-plastic rolling spring
    R wn=dot(wr,n);R kr=kt*ri*ri*.5;R th[3],l=0;R tn=h[3]*n[0]+h[4]*n[1]+h[5]*n[2];
    for(int d=0;d<3;d++){th[d]=h[3+d]-tn*n[d]+(wr[d]-wn*n[d])*dt;l+=th[d]*th[d];}
    R L=m->mur*ri*fn;l=sqrt(l)*kr;if(l>L&&l>0)for(int d=0;d<3;d++)th[d]*=L/l;
    R cr=.3*2*sqrt(kr*.4*meff*2*ri*ri);
    for(int d=0;d<3;d++){h[3+d]=th[d];Tq[d]=-kr*th[d]-(l>L?0:cr*(wr[d]-wn*n[d]));}
  }else Tq[0]=Tq[1]=Tq[2]=0;
  return fn;}
#define BL 16
#define V(l) for(int l=0;l<BL;l++)
// one block of touching sphere pairs (same law as law(), written so that the compiler vectorises it)
static void block(Sim*s,int m,const int*bp,const int*si,const int*sj,float bn[3][BL],const float*bd){
  const int ns=NS;const float dt=s->dt,meff=.5*s->m,kn=s->pp.kn,gn=s->pp.gn*meff,gt=s->pp.gt*meff,mu=s->pp.mu,mur=s->pp.mur,ri=s->r[0],kt=kn*(4.f/7.f),kr=kt*ri*ri*.5f;
  const float cr=.3f*2*sqrtf(kr*.4f*meff*2*ri*ri);
  float ai[3][BL],aj[3][BL],vi[3][BL],vj[3][BL],wi[3][BL],wj[3][BL],h[6][BL],Ri[BL],Rj[BL],d2[BL];
  float n[3][BL],fn[BL],F[3][BL],Q[3][BL],vr[3][BL],wr[3][BL],Ti[3][BL],Tj[3][BL];
  V(l){int q=l<m?l:0;d2[l]=bd[q];int i=si[q],j=sj[q],a=i/ns,b=j/ns;const float*hh=s->hist+6*(size_t)bp[q];Ri[l]=s->r[i%ns];Rj[l]=s->r[j%ns];
    for(int k=0;k<3;k++){n[k][l]=bn[k][q];ai[k][l]=NS>1?s->arm[3*i+k]:0;aj[k][l]=NS>1?s->arm[3*j+k]:0;vi[k][l]=s->v[3*a+k];vj[k][l]=s->v[3*b+k];wi[k][l]=s->w[3*a+k];wj[k][l]=s->w[3*b+k];}
    for(int k=0;k<6;k++)h[k][l]=hh[k];}
  V(l){float d=sqrtf(d2[l]),id=1/d,pen=Ri[l]+Rj[l]-d;float n0=n[0][l]*id,n1=n[1][l]*id,n2=n[2][l]*id;
    float hi=Ri[l]-.5f*pen,hj=Rj[l]-.5f*pen;
    float a0=ai[0][l]-n0*hi,a1=ai[1][l]-n1*hi,a2=ai[2][l]-n2*hi,b0=aj[0][l]+n0*hj,b1=aj[1][l]+n1*hj,b2=aj[2][l]+n2*hj;
    float v0=vi[0][l]-vj[0][l]+wi[1][l]*a2-wi[2][l]*a1-wj[1][l]*b2+wj[2][l]*b1;
    float v1=vi[1][l]-vj[1][l]+wi[2][l]*a0-wi[0][l]*a2-wj[2][l]*b0+wj[0][l]*b2;
    float v2=vi[2][l]-vj[2][l]+wi[0][l]*a1-wi[1][l]*a0-wj[0][l]*b1+wj[1][l]*b0;
    float w0=wi[0][l]-wj[0][l],w1=wi[1][l]-wj[1][l],w2=wi[2][l]-wj[2][l];
    float vn=v0*n0+v1*n1+v2*n2,f=kn*pen-gn*vn;f=f>0?f:0;
    float hn=h[0][l]*n0+h[1][l]*n1+h[2][l]*n2;v0-=vn*n0;v1-=vn*n1;v2-=vn*n2;
    float x0=h[0][l]-hn*n0+v0*dt,x1=h[1][l]-hn*n1+v1*dt,x2=h[2][l]-hn*n2+v2*dt;
    float t0=-kt*x0-gt*v0,t1=-kt*x1-gt*v1,t2=-kt*x2-gt*v2;float lim=mu*f,l2=t0*t0+t1*t1+t2*t2;
    float q=lim/sqrtf(l2+1e-24f),sl=q<1?1.f:0.f;q=q<1?q:1;t0*=q;t1*=q;t2*=q;
    float ik=1/kt;float y0=-(t0+gt*v0)*ik,y1=-(t1+gt*v1)*ik,y2=-(t2+gt*v2)*ik;float yy=y0*y0+y1*y1+y2*y2,c=lim*ik/sqrtf(yy+1e-30f);c=c<1?c:1;
    h[0][l]=sl*y0*c+(1-sl)*x0;h[1][l]=sl*y1*c+(1-sl)*x1;h[2][l]=sl*y2*c+(1-sl)*x2;
    float wn=w0*n0+w1*n1+w2*n2,tn=h[3][l]*n0+h[4][l]*n1+h[5][l]*n2;w0-=wn*n0;w1-=wn*n1;w2-=wn*n2;
    float r0=h[3][l]-tn*n0+w0*dt,r1=h[4][l]-tn*n1+w1*dt,r2=h[5][l]-tn*n2+w2*dt;float L=mur*ri*f,e=L/(kr*sqrtf(r0*r0+r1*r1+r2*r2)+1e-24f),o=e<1?0.f:1.f;e=e<1?e:1;
    r0*=e;r1*=e;r2*=e;h[3][l]=r0;h[4][l]=r1;h[5][l]=r2;float z=mur>0?1.f:0.f;
    Q[0][l]=z*(-kr*r0-o*cr*w0);Q[1][l]=z*(-kr*r1-o*cr*w1);Q[2][l]=z*(-kr*r2-o*cr*w2);
    float f0=f*n0+t0,f1=f*n1+t1,f2=f*n2+t2;F[0][l]=f0;F[1][l]=f1;F[2][l]=f2;
    Ti[0][l]=a1*f2-a2*f1+Q[0][l];Ti[1][l]=a2*f0-a0*f2+Q[1][l];Ti[2][l]=a0*f1-a1*f0+Q[2][l];
    Tj[0][l]=b1*f2-b2*f1+Q[0][l];Tj[1][l]=b2*f0-b0*f2+Q[1][l];Tj[2][l]=b0*f1-b1*f0+Q[2][l];}
  R lim=2*s->vs;lim*=lim;
  for(int l=0;l<m;l++){int a=si[l]/ns,b=sj[l]/ns;float*hh=s->hist+6*(size_t)bp[l];for(int k=0;k<6;k++)hh[k]=h[k][l];
    for(int k=0;k<3;k++){s->f[3*a+k]+=F[k][l];s->f[3*b+k]-=F[k][l];s->t[3*a+k]+=Ti[k][l];s->t[3*b+k]-=Tj[k][l];}
    if(s->sleep[a]!=s->sleep[b]){int aw=s->sleep[a]?b:a,z=s->sleep[a]?a:b;R*v=s->v+3*aw;if(dot(v,v)>lim)s->wakeme[z]=1;}}
}
static void step(Sim*s){
  const int ns=NS;R dt=s->dt;
  // forces are zeroed in integrate()
  int bp[BL],bi_[BL],bj_[BL],m=0;float bn[3][BL],bd[BL];
  const R*sx=s->sx;const int*pj=s->pj;
  for(int a=0;a<s->nact;a++){int p=s->act[a],i=p/CAP,j=pj[p];const R*xi=sx+3*i,*xj=sx+3*j;
    float d0=xi[0]-xj[0],d1=xi[1]-xj[1],d2=xi[2]-xj[2];float dd=d0*d0+d1*d1+d2*d2,rr=s->r[i%ns]+s->r[j%ns];
    if(dd>=rr*rr){if(s->kind[p]){if(s->kind[p]==1){memset(s->hist+6*(size_t)p,0,24);s->kind[p]=2;}
        if(dd>(rr+2e-4f)*(rr+2e-4f)){s->kind[p]=0;int a=i/ns,b=j/ns;if(s->sleep[a])s->wakeme[a]=1;if(s->sleep[b])s->wakeme[b]=1;}}continue;} // a sleeper that lost a neighbour wakes up
    s->kind[p]=1;bp[m]=p;bi_[m]=i;bj_[m]=j;bn[0][m]=d0;bn[1][m]=d1;bn[2][m]=d2;bd[m]=dd;
    if(++m==BL){block(s,m,bp,bi_,bj_,bn,bd);m=0;}}
  if(m)block(s,m,bp,bi_,bj_,bn,bd);
  for(int z=0;z<s->nawake;z++){int b=s->al[z];
    for(int k=0;k<ns;k++){int i=b*ns+k;R*x=s->sx+3*i;int cn=s->wn[i];R seen[MAXC][3];int nsn=0;
      for(int c=0;c<cn;c++){int id=s->wid[i*MAXC+c];Wall*w=&s->wc[id];float*h=s->wh+6*((size_t)i*MAXC+c);
        R rr=s->r[k]+w->half;R a0[3]={x[0]-w->c[0],x[1]-w->c[1],x[2]-w->c[2]};if(fabs(dot(a0,w->n))>=rr){h[0]=h[1]=h[2]=h[3]=h[4]=h[5]=0;continue;}
        R o[3];closest(w,x,o);R dv[3]={x[0]-o[0],x[1]-o[1],x[2]-o[2]};R d2=dot(dv,dv);
        if(d2>=rr*rr||d2<1e-18){memset(h,0,24);continue;}
        int dup=0;for(int q=0;q<nsn;q++){R e=fabs(seen[q][0]-o[0])+fabs(seen[q][1]-o[1])+fabs(seen[q][2]-o[2]);if(e<2e-4)dup=1;}
        if(dup)continue;memcpy(seen[nsn++],o,24);
        R d=sqrt(d2),nn[3]={dv[0]/d,dv[1]/d,dv[2]/d},pen=rr-d;R ai[3];for(int q=0;q<3;q++)ai[q]=s->arm[3*i+q]-nn[q]*(s->r[k]-.5*pen);
        R ci[3],vr[3],wr[3];cross(s->w+3*b,ai,ci);for(int q=0;q<3;q++){vr[q]=s->v[3*b+q]+ci[q];wr[q]=s->w[3*b+q];}
        if(w->mov){R ar[3]={o[0]-s->mt[9],o[1]-s->mt[10],o[2]-s->mt[11]},rv[3];cross(s->mw,ar,rv);for(int q=0;q<3;q++){vr[q]-=s->mv[q]+rv[q];wr[q]-=s->mw[q];}}
        R F[3],Q[3];law(&s->pw[w->mat],s->m,s->r[0],pen,nn,vr,wr,h,dt,F,Q);
        R ti[3];cross(ai,F,ti);for(int q=0;q<3;q++){s->f[3*b+q]+=F[q];s->t[3*b+q]+=ti[q]+Q[q];s->Fw[w->mat][q]-=F[q];}
      }}}
  R im=dt/s->m,iI=dt/s->I;R vs2=s->vs*s->vs,ws2=s->ws*s->ws;
  for(int z=0;z<s->nawake;z++){int b=s->al[z];R*f=s->f+3*b,*t=s->t+3*b;
    R*v=s->v+3*b,*w=s->w+3*b,*x=s->x+3*b,*q=s->q+4*b;v[2]-=s->g*dt;
    for(int d=0;d<3;d++){v[d]+=f[d]*im;w[d]+=t[d]*iI;x[d]+=v[d]*dt;f[d]=t[d]=0;}
    R h=.5*dt;R a=q[0],b1=q[1],c=q[2],e=q[3];
    q[0]-=h*(w[0]*b1+w[1]*c+w[2]*e);q[1]+=h*(w[0]*a+w[1]*e-w[2]*c);q[2]+=h*(w[1]*a+w[2]*b1-w[0]*e);q[3]+=h*(w[2]*a+w[0]*c-w[1]*b1);
    R l=1/sqrt(q[0]*q[0]+q[1]*q[1]+q[2]*q[2]+q[3]*q[3]);for(int d=0;d<4;d++)q[d]*=l;
    if(NS==1){for(int d=0;d<3;d++)s->sx[3*b+d]=x[d];}else spheres(s,b);
    if(dot(v,v)<vs2&&dot(w,w)<ws2)s->calm[b]++;else s->calm[b]=0;
    if(x[2]<-.3)s->calm[b]=1<<20;}
  s->ncon+=s->nact;}
void dem_init(Sim*s,const R*x,const R*q){memcpy(s->x,x,24*s->n);memcpy(s->q,q,32*s->n);for(int i=0;i<s->n;i++)spheres(s,i);for(int k=0;k<s->nw;k++)wfin(&s->wc[k]);}
void dem_sleep(Sim*s,int on){for(int i=0;i<s->n;i++){s->sleep[i]=on;s->calm[i]=0;}}
// run nsub blocks; each block has K steps and moves the scoop from pose M[b] to M[b+1] (3x3 row major + t)
void dem_run(Sim*s,const R*M,int nb,int K){
  for(int b=0;b<nb;b++){const R*A=M+12*b,*B=M+12*(b+1);R T=K*s->dt,v[3],w[3];for(int d=0;d<3;d++)v[d]=(B[9+d]-A[9+d])/T;
    // rotation rate from skew part of (B-A)A^T
    R S[3][3];for(int i=0;i<3;i++)for(int j=0;j<3;j++){S[i][j]=0;for(int k=0;k<3;k++)S[i][j]+=(B[3*i+k]-A[3*i+k])*.5*(A[3*j+k]+B[3*j+k]);}
    w[0]=.5*(S[2][1]-S[1][2])/T;w[1]=.5*(S[0][2]-S[2][0])/T;w[2]=.5*(S[1][0]-S[0][1])/T;
    R mvd=dot(v,v)+.01*dot(w,w);int moving=mvd>1e-10;
    R P[12];pose(s,A,v,w);
    // wake what the moving scoop is about to touch
    R blo[3]={1e9,1e9,1e9},bhi[3]={-1e9,-1e9,-1e9};
    if(moving)for(int k=0;k<s->nw;k++)if(s->wc[k].mov)for(int i=0;i<s->wc[k].nv;i++)for(int d=0;d<3;d++){R a=s->wc[k].p[i][d];if(a-.006<blo[d])blo[d]=a-.006;if(a+.006>bhi[d])bhi[d]=a+.006;}
    if(moving)for(int i=0;i<s->n;i++)if(s->sleep[i]&&s->x[3*i]>blo[0]&&s->x[3*i]<bhi[0]&&s->x[3*i+1]>blo[1]&&s->x[3*i+1]<bhi[1]&&s->x[3*i+2]>blo[2]&&s->x[3*i+2]<bhi[2])for(int k=0;k<s->nw;k++){Wall*W=&s->wc[k];if(!W->mov)continue;R a[3]={s->x[3*i]-W->c[0],s->x[3*i+1]-W->c[1],s->x[3*i+2]-W->c[2]};R g=s->Rb+W->half+.0012;
      if(fabs(dot(a,W->n))>g||dot(a,a)>(W->rad+g)*(W->rad+g))continue;R o[3];closest(W,s->x+3*i,o);R z=0;for(int d=0;d<3;d++)z+=(o[d]-s->x[3*i+d])*(o[d]-s->x[3*i+d]);if(z<g*g){s->sleep[i]=0;s->calm[i]=0;break;}}
    for(int i=0;i<s->n;i++){if(s->sleep[i]){if(s->wakeme[i]&&s->x[3*i+2]>-.2){s->sleep[i]=0;s->calm[i]=0;}}
      else if(s->calm[i]>s->calmN){s->sleep[i]=1;for(int d=0;d<3;d++)s->v[3*i+d]=s->w[3*i+d]=0;}s->wakeme[i]=0;s->f[3*i]=s->f[3*i+1]=s->f[3*i+2]=s->t[3*i]=s->t[3*i+1]=s->t[3*i+2]=0;}
    int na=0;for(int i=0;i<s->n;i++)if(!s->sleep[i])s->al[na++]=i;
    int skip=!na&&!s->nawake&&!moving&&s->nreb;s->nawake=na;if(skip){s->tcur+=T;continue;}
    if(na||!s->nreb)rebuild(s);else s->nact=0;
    for(int k=0;k<K;k++){R u=(R)k/K;for(int d=0;d<12;d++)P[d]=A[d]*(1-u)+B[d]*u;if(!na)break;if(moving)pose(s,P,v,w);step(s);}
    s->tcur+=T;}}
void dem_get(Sim*s,float*x,float*q,uint8_t*sl){for(int i=0;i<3*s->n;i++)x[i]=s->x[i];for(int i=0;i<4*s->n;i++)q[i]=s->q[i];if(sl)memcpy(sl,s->sleep,s->n);}
void dem_getd(Sim*s,R*x,R*v,R*q){memcpy(x,s->x,24*s->n);memcpy(v,s->v,24*s->n);memcpy(q,s->q,32*s->n);}
void dem_stat(Sim*s,double*o){o[0]=s->np;o[1]=s->nact;o[2]=s->nawake;o[3]=s->nreb;for(int k=0;k<8;k++){o[4+k]=s->Fw[k][2];s->Fw[k][0]=s->Fw[k][1]=s->Fw[k][2]=0;}}
