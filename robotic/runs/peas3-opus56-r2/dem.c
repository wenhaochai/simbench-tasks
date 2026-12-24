/* Discrete element simulation of dried peas (soft spheres).
   Forces: gravity, normal spring+dashpot, Coulomb friction with tangential spring history,
   rolling resistance (peas are split halves, not round) and air-free flight.  Bodies: fixed thin polygons (box, tray,
   table) and the scoop, thin polygons that move with the recorded hand.  Nothing else moves a pea.
   Peas at rest are put to sleep and wake when something near them moves. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
typedef double R;
#define MAXN 20000
#define MAXV 16
#define MAXP 64
#define NB 24      /* pair slots per pea */
#define PB 10      /* polygon slots per pea */
typedef struct {int n; R v[MAXV][3]; R nrm[3]; int moving; R c[3]; R en[MAXV][3],ed[MAXV];} Poly; /* en,ed: inward normals of the edges */
static int N; static R rad,mass,inert;
static R x[MAXN][3],v[MAXN][3],w[MAXN][3],f[MAXN][3],t[MAXN][3],x0[MAXN][3];
static int nn[MAXN],nj[MAXN][NB],on[MAXN],onj[NB]; static R h[MAXN][NB][6],oh[NB][6];
static int pn[MAXN],pj[MAXN][PB]; static R ph[MAXN][PB][6];
static int timer[MAXN],act[MAXN],nact,mark[MAXN];
static Poly P[MAXP]; static int NP; static R loc[MAXP][MAXV][3];
static R kn=150,kt=100,kr,gn,gt,gr,muP,muW,mrP,mrW,dt=3e-4;
static R Rs[9],ps[3],vs[3],ws[3];     /* scoop pose and velocity */
static int force_build=1; static R travel=0;
#define SKIN (rad*0.5)
static inline R dot(const R*a,const R*b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
static inline void cross(const R*a,const R*b,R*c){c[0]=a[1]*b[2]-a[2]*b[1];c[1]=a[2]*b[0]-a[0]*b[2];c[2]=a[0]*b[1]-a[1]*b[0];}

void dem_init(int n,const R*pos,R radius,R m,const R*par){
  N=n;rad=radius;mass=m;inert=0.6*m*rad*rad; /* a little above a sphere: damps grain noise, keeps the time step large */
  kn=par[0];muP=par[1];muW=par[2];mrP=par[3];mrW=par[4];R e=par[5];dt=par[6];
  kt=0.4*kn; kr=0.1*kn*rad*rad;
  R le=log(e),b=-le/sqrt(M_PI*M_PI+le*le);
  gn=2*b*sqrt(kn*mass*0.5); gt=0.25*gn; gr=0.2*2*sqrt(kr*inert);
  for(int i=0;i<n;i++)for(int k=0;k<3;k++){x[i][k]=pos[3*i+k];v[i][k]=w[i][k]=0;}
  memset(nn,0,sizeof nn);memset(pn,0,sizeof pn);
  for(int i=0;i<n;i++)timer[i]=400;
  force_build=1;NP=0;
}
void dem_poly(int n,const R*vv,int moving){
  Poly*p=&P[NP];p->n=n;p->moving=moving;
  for(int i=0;i<n;i++)for(int k=0;k<3;k++)loc[NP][i][k]=p->v[i][k]=vv[3*i+k];
  NP++;
}
static void prep(Poly*p){
  R a[3],b[3];for(int k=0;k<3;k++){a[k]=p->v[1][k]-p->v[0][k];b[k]=p->v[2][k]-p->v[0][k];p->c[k]=0;}
  cross(a,b,p->nrm);R l=sqrt(dot(p->nrm,p->nrm));for(int k=0;k<3;k++)p->nrm[k]/=l;
  for(int i=0;i<p->n;i++)for(int k=0;k<3;k++)p->c[k]+=p->v[i][k]/p->n;
  for(int i=0;i<p->n;i++){const R*A=p->v[i],*B=p->v[(i+1)%p->n];R e[3]={B[0]-A[0],B[1]-A[1],B[2]-A[2]};cross(p->nrm,e,p->en[i]);p->ed[i]=dot(p->en[i],A);}
}
static void pose(const R*T){ /* 3x3 row-major + pos */
  memcpy(Rs,T,sizeof Rs);memcpy(ps,T+9,sizeof ps);
  for(int q=0;q<NP;q++)if(P[q].moving){
    for(int i=0;i<P[q].n;i++)for(int k=0;k<3;k++)
      P[q].v[i][k]=ps[k]+Rs[3*k]*loc[q][i][0]+Rs[3*k+1]*loc[q][i][1]+Rs[3*k+2]*loc[q][i][2];
    prep(&P[q]);}
}
/* closest point of a convex polygon to a; returns distance, d = a-closest */
static R closest(const Poly*p,const R*a,R*d,R lim){
  R r[3]={a[0]-p->v[0][0],a[1]-p->v[0][1],a[2]-p->v[0][2]};
  R s=dot(r,p->nrm);if(fabs(s)>=lim)return 1e9;int in=1;R best=1e30;R bd[3]={0,0,0};
  for(int i=0;i<p->n;i++){
    if(dot(p->en[i],a)<p->ed[i]){in=0;
      const R*A=p->v[i],*B=p->v[(i+1)%p->n];
      R e[3]={B[0]-A[0],B[1]-A[1],B[2]-A[2]},q[3]={a[0]-A[0],a[1]-A[1],a[2]-A[2]};
      R u=dot(q,e)/dot(e,e);u=u<0?0:u>1?1:u;
      R g[3]={q[0]-u*e[0],q[1]-u*e[1],q[2]-u*e[2]};R l=dot(g,g);
      if(l<best){best=l;memcpy(bd,g,sizeof bd);}
    }
  }
  if(in){for(int k=0;k<3;k++)d[k]=s*p->nrm[k];return fabs(s);}
  memcpy(d,bd,sizeof bd);return sqrt(best);
}
static int *head,*nxt;static int hx,hy,hz;
static int ci[MAXN][3];static char*flag;static int gcap=0;
/* refresh the lists of near pairs; only around peas that moved since the last time */
static void build(void){
  R lo[3]={1e9,1e9,1e9},hi[3]={-1e9,-1e9,-1e9};
  for(int i=0;i<N;i++)for(int k=0;k<3;k++){if(x[i][k]<lo[k])lo[k]=x[i][k];if(x[i][k]>hi[k])hi[k]=x[i][k];}
  R cs=2*rad+SKIN;R rc2=cs*cs;
  hx=(hi[0]-lo[0])/cs+1;hy=(hi[1]-lo[1])/cs+1;hz=(hi[2]-lo[2])/cs+1;
  int nc=hx*hy*hz;if(nc>gcap){gcap=2*nc;head=realloc(head,sizeof(int)*gcap);flag=realloc(flag,gcap);}
  if(!nxt)nxt=malloc(sizeof(int)*MAXN);
  memset(head,-1,sizeof(int)*nc);memset(flag,0,nc);
  for(int i=N-1;i>=0;i--){for(int k=0;k<3;k++)ci[i][k]=(x[i][k]-lo[k])/cs;
    int c=(ci[i][2]*hy+ci[i][1])*hx+ci[i][0];nxt[i]=head[c];head[c]=i;
    if(force_build||x[i][0]!=x0[i][0]||x[i][1]!=x0[i][1]||x[i][2]!=x0[i][2]){
      if(!flag[c]){flag[c]=1;}}
    for(int k=0;k<3;k++)x0[i][k]=x[i][k];}
  for(int i=0;i<N;i++){
    int need=0;
    for(int c=ci[i][2]-1;c<=ci[i][2]+1&&!need;c++)if(c>=0&&c<hz)
    for(int b=ci[i][1]-1;b<=ci[i][1]+1&&!need;b++)if(b>=0&&b<hy)
    for(int a=ci[i][0]-1;a<=ci[i][0]+1;a++)if(a>=0&&a<hx&&flag[(c*hy+b)*hx+a]){need=1;break;}
    if(!need)continue;
    int m=nn[i];memcpy(onj,nj[i],sizeof(int)*m);memcpy(oh,h[i],sizeof(R)*6*m);int k2=0;
    for(int c=ci[i][2]-1;c<=ci[i][2]+1;c++)if(c>=0&&c<hz)
    for(int b=ci[i][1]-1;b<=ci[i][1]+1;b++)if(b>=0&&b<hy)
    for(int a=ci[i][0]-1;a<=ci[i][0]+1;a++)if(a>=0&&a<hx)
      for(int j=head[(c*hy+b)*hx+a];j>=0;j=nxt[j])if(j>i){
        R d[3]={x[i][0]-x[j][0],x[i][1]-x[j][1],x[i][2]-x[j][2]};
        if(dot(d,d)<rc2&&k2<NB){
          nj[i][k2]=j;memset(h[i][k2],0,sizeof(R)*6);
          for(int q=0;q<m;q++)if(onj[q]==j){memcpy(h[i][k2],oh[q],sizeof(R)*6);break;}
          k2++;}
      }
    nn[i]=k2;
  }
}
/* lists of near polygons: scoop faces (moving) and fixed ones */
static void build_poly(int moving){
  for(int i=0;i<N;i++){
    if(!force_build&&!(timer[i]>0||moving))continue;
    if(moving&&!force_build){R g[3]={x[i][0]-ps[0],x[i][1]-ps[1],x[i][2]-ps[2]};if(dot(g,g)>0.05&&pn[i]==0)continue;}
    int m=pn[i],k2=0;int oj[PB];static R o2[PB][6];memcpy(oj,pj[i],sizeof(int)*m);memcpy(o2,ph[i],sizeof(R)*6*m);
    if(!force_build)for(int s=0;s<m;s++)if(P[oj[s]].moving!=moving){pj[i][k2]=oj[s];memcpy(ph[i][k2++],o2[s],sizeof(R)*6);}
    for(int q=0;q<NP;q++){R d[3];if(!force_build&&P[q].moving!=moving)continue;
      if(closest(&P[q],x[i],d,rad+SKIN)<rad+SKIN&&k2<PB){pj[i][k2]=q;memset(ph[i][k2],0,sizeof(R)*6);
        for(int s=0;s<m;s++)if(oj[s]==q){memcpy(ph[i][k2],o2[s],sizeof(R)*6);break;}
        k2++;}}
    pn[i]=k2;
  }
}
/* contact force; n from B to A, returns fn; adds force Fo on A, torque-force on both */
static inline void contact(const R*n,R del,const R*va,const R*wa,const R*vb,const R*wb,R rb,R mu,R mr,R*H,R*F,R*Ta,R*Tb){
  R sw[3]={rad*wa[0]+rb*wb[0],rad*wa[1]+rb*wb[1],rad*wa[2]+rb*wb[2]},cr[3];cross(sw,n,cr);
  /* velocity of A surface relative to B surface: va-vb + wa x(-rad n) - wb x(rb n) */
  R u[3]={va[0]-vb[0]-cr[0],va[1]-vb[1]-cr[1],va[2]-vb[2]-cr[2]};
  R un=dot(u,n);R fn=kn*del-gn*un;if(fn<0)fn=0;
  R hn=dot(H,n);R ft[3];
  for(int k=0;k<3;k++){H[k]+=-hn*n[k]+(u[k]-un*n[k])*dt;ft[k]=-kt*H[k]-gt*(u[k]-un*n[k]);}
  R l2=dot(ft,ft),cap=mu*fn;
  if(l2>cap*cap){R s=cap/sqrt(l2);for(int k=0;k<3;k++){ft[k]*=s;H[k]=-(ft[k])/kt;}}
  for(int k=0;k<3;k++)F[k]=fn*n[k]+ft[k];
  R tq[3];cross(n,ft,tq);
  R*G=H+3;R tr[3];
  for(int k=0;k<3;k++){R r=wa[k]-wb[k];G[k]+=r*dt;tr[k]=-kr*G[k]-gr*r;}
  l2=dot(tr,tr);cap=mr*rad*fn;
  if(l2>cap*cap){R s=cap/sqrt(l2);for(int k=0;k<3;k++){tr[k]*=s;G[k]=-tr[k]/kr;}}
  for(int k=0;k<3;k++){Ta[k]=-rad*tq[k]+tr[k];Tb[k]=-rb*tq[k]-tr[k];}
}
static int near_scoop(int i){
  R g[3]={x[i][0]-ps[0],x[i][1]-ps[1],x[i][2]-ps[2]};if(dot(g,g)>0.04)return 0;
  for(int k=0;k<pn[i];k++)if(P[pj[i][k]].moving)return 1;
  R c[3];for(int k=0;k<3;k++)c[k]=ps[k]+Rs[3*k]*0.06+Rs[3*k+2]*-0.05; /* a point inside the scoop */
  R up=Rs[2]*g[0]+Rs[5]*g[1]+Rs[8]*g[2];if(up>0.03)return 0;
  for(int q=0;q<NP;q++)if(P[q].moving){R*n=P[q].nrm,*a=P[q].v[0];
    R s=(x[i][0]-a[0])*n[0]+(x[i][1]-a[1])*n[1]+(x[i][2]-a[2])*n[2],s2=(c[0]-a[0])*n[0]+(c[1]-a[1])*n[1]+(c[2]-a[2])*n[2];
    if(s*s2<0)return 0;}
  return 1;
}
static int *pa,*pk,npair=0,cap=0;
static void activity(R sv){
  R vt2=16e-6;  /* (4 mm/s)^2 */
  memset(mark,0,sizeof(int)*N);
  for(int i=0;i<N;i++){
    R s=dot(v[i],v[i])+rad*rad*dot(w[i],w[i])*0.5;int m=s>vt2&&timer[i]>0;
if(sv>2e-4&&!m)m=near_scoop(i); /* carried or touched by the moving scoop */
    if(m)mark[i]=1;
  }
  for(int i=0;i<N;i++)for(int k=0;k<nn[i];k++){int j=nj[i][k];
    if(mark[i]==1&&!mark[j])mark[j]=2;else if(mark[j]==1&&!mark[i])mark[i]=2;}
  nact=0;
  for(int i=0;i<N;i++){
    if(mark[i])timer[i]=300;else if(timer[i]>0)timer[i]-=10;
    if(timer[i]>0)act[nact++]=i;else{for(int k=0;k<3;k++)v[i][k]=w[i][k]=0;}
  }
  npair=0;
  for(int i=0;i<N;i++){int ai=timer[i]>0;
    if(npair+NB>cap){cap=2*cap+100000;pa=realloc(pa,cap*sizeof(int));pk=realloc(pk,cap*sizeof(int));}
    for(int k=0;k<nn[i];k++)if(ai||timer[nj[i][k]]>0){pa[npair]=i;pk[npair++]=k;}}
}
static long stepno=0;
/* poses: (np,12) at spacing Tp seconds; runs from pose a to pose a+1 .. b */
int dem_run(const R*T,int a,int b,R Tp){
  int sub=(int)ceil(Tp/dt-1e-9);R dt0=dt;dt=Tp/sub;
  for(int q=0;q<NP;q++)prep(&P[q]);
  for(int s=a;s<b;s++){
    const R*A=T+12*s,*B=T+12*(s+1);R cur[12];
    for(int k=0;k<3;k++)vs[k]=(B[9+k]-A[9+k])/Tp;
    /* angular velocity from skew(dR A^T) */
    R D[9];for(int i=0;i<3;i++)for(int j=0;j<3;j++){D[3*i+j]=0;for(int k=0;k<3;k++)D[3*i+j]+=(B[3*i+k]-A[3*i+k])*(A[3*j+k]+B[3*j+k])*0.5;}
    ws[0]=(D[7]-D[5])*0.5/Tp;ws[1]=(D[2]-D[6])*0.5/Tp;ws[2]=(D[3]-D[1])*0.5/Tp;
    R sv=sqrt(dot(vs,vs))+0.15*sqrt(dot(ws,ws));
    for(int u=0;u<sub;u++){
      R q=(u+1.0)/sub;for(int k=0;k<12;k++)cur[k]=A[k]+q*(B[k]-A[k]);
      pose(cur);travel+=sv*dt;
      if(stepno%10==0||force_build){
        R mx=0;for(int c=0;c<nact;c++){int i=act[c];R d[3]={x[i][0]-x0[i][0],x[i][1]-x0[i][1],x[i][2]-x0[i][2]};R l=dot(d,d);if(l>mx)mx=l;}
        int full=force_build||2*sqrt(mx)>0.7*SKIN;
        if(full){build();build_poly(0);}
        if(full||sqrt(mx)+travel>0.7*SKIN){build_poly(1);travel=0;}
        force_build=0;
        activity(sv);
      }
      stepno++;
      for(int c=0;c<nact;c++){int i=act[c];f[i][0]=f[i][1]=0;f[i][2]=-9.81*mass;t[i][0]=t[i][1]=t[i][2]=0;}
      R F[3],Ta[3],Tb[3],d[3],n[3];
      for(int c0=0;c0<npair;c0++){int i=pa[c0],k=pk[c0],j=nj[i][k];
          d[0]=x[i][0]-x[j][0];d[1]=x[i][1]-x[j][1];d[2]=x[i][2]-x[j][2];R l=dot(d,d);
          if(l>=4*rad*rad){if(h[i][k][0]!=0||h[i][k][4]!=0||h[i][k][3]!=0)memset(h[i][k],0,sizeof(R)*6);continue;}
          l=sqrt(l);R il=1/(l+1e-12);n[0]=d[0]*il;n[1]=d[1]*il;n[2]=d[2]*il;
          contact(n,2*rad-l,v[i],w[i],v[j],w[j],rad,muP,mrP,h[i][k],F,Ta,Tb);
          for(int c=0;c<3;c++){f[i][c]+=F[c];f[j][c]-=F[c];t[i][c]+=Ta[c];t[j][c]+=Tb[c];}
      }
      for(int c0=0;c0<nact;c0++){int i=act[c0];
        for(int k=0;k<pn[i];k++){const Poly*p=&P[pj[i][k]];
          R l=closest(p,x[i],d,rad);if(l>=rad){memset(ph[i][k],0,sizeof(R)*6);continue;}
          R il=1/(l+1e-12);n[0]=d[0]*il;n[1]=d[1]*il;n[2]=d[2]*il;
          R vw[3]={0,0,0},ww[3]={0,0,0};
          if(p->moving){R r[3]={x[i][0]-d[0]-ps[0],x[i][1]-d[1]-ps[1],x[i][2]-d[2]-ps[2]};cross(ws,r,vw);for(int c=0;c<3;c++){vw[c]+=vs[c];ww[c]=ws[c];}}
          contact(n,rad-l,v[i],w[i],vw,ww,0,muW,mrW,ph[i][k],F,Ta,Tb);
          for(int c=0;c<3;c++){f[i][c]+=F[c];t[i][c]+=Ta[c];}
        }
      }
      for(int c=0;c<nact;c++){int i=act[c];
        for(int k=0;k<3;k++){v[i][k]+=f[i][k]/mass*dt;w[i][k]+=t[i][k]/inert*dt;x[i][k]+=v[i][k]*dt;}
        if(x[i][2]<-0.5){x[i][2]=-0.5;v[i][0]=v[i][1]=v[i][2]=0;}
      }
    }
  }
  dt=dt0;return nact;
}
void dem_get(R*out){memcpy(out,x,sizeof(R)*3*N);}
void dem_getv(R*out){memcpy(out,v,sizeof(R)*3*N);}

/* ---------- z-buffer drawing (no physics) ---------- */
/* cam: R(9 row-major) t(3) f k1 cx cy. zb: inverse of nothing, plain depth. */
void ras_spheres(int n,const R*X,R r,const R*c,int W,int H,float*zb,int*id,int id0){
  for(int i=0;i<n;i++){const R*p=X+3*i;R q[3];
    for(int k=0;k<3;k++)q[k]=c[3*k]*p[0]+c[3*k+1]*p[1]+c[3*k+2]*p[2]+c[9+k];
    if(q[2]<0.03)continue;R a=q[0]/q[2],b=q[1]/q[2],s=1+c[13]*(a*a+b*b);
    R u=a*s*c[12]+c[14],vv=b*s*c[12]+c[15],pr=r*c[12]/q[2];
    int u0=ceil(u-pr),u1=floor(u+pr),v0=ceil(vv-pr),v1=floor(vv+pr);
    if(u0<0)u0=0;if(v0<0)v0=0;if(u1>=W)u1=W-1;if(v1>=H)v1=H-1;
    for(int y=v0;y<=v1;y++)for(int z=u0;z<=u1;z++){R e=((z-u)*(z-u)+(y-vv)*(y-vv))/(pr*pr);if(e>1)continue;
      float dd=q[2]-r*sqrt(1-e);if(dd<zb[y*W+z]){zb[y*W+z]=dd;id[y*W+z]=id0+i;}}
  }}
void ras_tris(int n,const R*X,const int*ids,const R*c,int W,int H,float*zb,int*id){
  for(int i=0;i<n;i++){R s[3][3];int bad=0;
    for(int a=0;a<3;a++){const R*p=X+9*i+3*a;R q[3];for(int k=0;k<3;k++)q[k]=c[3*k]*p[0]+c[3*k+1]*p[1]+c[3*k+2]*p[2]+c[9+k];
      if(q[2]<0.03){bad=1;break;}R g=q[0]/q[2],b=q[1]/q[2],m=1+c[13]*(g*g+b*b);s[a][0]=g*m*c[12]+c[14];s[a][1]=b*m*c[12]+c[15];s[a][2]=1/q[2];}
    if(bad)continue;
    R A=(s[1][0]-s[0][0])*(s[2][1]-s[0][1])-(s[2][0]-s[0][0])*(s[1][1]-s[0][1]);if(fabs(A)<1e-9)continue;
    R mnx=fmin(s[0][0],fmin(s[1][0],s[2][0])),mxx=fmax(s[0][0],fmax(s[1][0],s[2][0])),mny=fmin(s[0][1],fmin(s[1][1],s[2][1])),mxy=fmax(s[0][1],fmax(s[1][1],s[2][1]));
    if(mxx<0||mxy<0||mnx>W||mny>H)continue;
    int u0=fmax(0,ceil(mnx)),u1=fmin(W-1,floor(mxx)),v0=fmax(0,ceil(mny)),v1=fmin(H-1,floor(mxy));
    for(int y=v0;y<=v1;y++)for(int z=u0;z<=u1;z++){
      R b1=((z-s[0][0])*(s[2][1]-s[0][1])-(s[2][0]-s[0][0])*(y-s[0][1]))/A,b2=((s[1][0]-s[0][0])*(y-s[0][1])-(z-s[0][0])*(s[1][1]-s[0][1]))/A;
      if(b1<-1e-9||b2<-1e-9||b1+b2>1+1e-9)continue;
      float dd=1/(s[0][2]+b1*(s[1][2]-s[0][2])+b2*(s[2][2]-s[0][2]));
      if(dd<zb[y*W+z]){zb[y*W+z]=dd;id[y*W+z]=ids[i];}}
  }}
