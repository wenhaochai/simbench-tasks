/* Bead + brush simulator core and a small z-buffer rasteriser.
 *
 * simulate(): 3-D discrete element method.
 *   beads   : spheres with gravity, penalty normal contact + damping, Coulomb friction
 *             (bead-bead, bead-table, bead-bristle, bead-ferrule).
 *   bristles: each brush is a grid of tines. A tine hangs from a root point that is fixed in the
 *             recorded hand; its tip is a compliant point: bending spring to the straight rest
 *             position, viscous damping, chord not longer than the bristle, contact and Coulomb
 *             friction with the table, reaction forces from the beads it touches.
 *   The robot motion only moves the tine roots / ferrule. Beads move by contact forces only.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum {P_ZT,P_G,P_M,P_KN,P_ZETA,P_MUBB,P_MUBT,P_MUTI,P_KTB,P_KTINE,P_CTINE,P_MUTIP,P_RTINE,P_RFER,P_DT,P_VSLEEP,P_VHC,P_KC,P_KRAD,P_KAPPA,P_LAY,NPRM};

static inline double clampd(double a,double lo,double hi){return a<lo?lo:(a>hi?hi:a);}

/* neighbour lists on a uniform grid */
typedef struct {int n,*head,*next,nx,ny,cells; double x0,y0,cs; int *start,*list,cap; double *xb;} NL;

static void build(NL*g,int n,const double*x,double rc,double rmax2){
  double lx=1e9,ly=1e9,hx=-1e9,hy=-1e9;
  for(int i=0;i<n;i++){double a=x[3*i],b=x[3*i+1]; if(a<lx)lx=a; if(a>hx)hx=a; if(b<ly)ly=b; if(b>hy)hy=b;}
  const double cap=1.2; if(lx<-cap)lx=-cap; if(ly<-cap)ly=-cap; if(hx>cap)hx=cap; if(hy>cap)hy=cap; g->cs=rc; g->x0=lx-rc; g->y0=ly-rc; int nx=(int)((hx-lx)/rc)+3,ny=(int)((hy-ly)/rc)+3;
  if(nx<3)nx=3; if(ny<3)ny=3;
  if(nx*ny+1>g->cells){g->cells=nx*ny+1; free(g->head); g->head=malloc(sizeof(int)*g->cells);} g->nx=nx; g->ny=ny;
  int*cs=g->head,*cell=g->next,*ord=g->next+n; double*sx=g->xb+3*n; memset(cs,0,sizeof(int)*(nx*ny+1));
  for(int i=0;i<n;i++){ int cx=(int)((x[3*i]-g->x0)/rc),cy=(int)((x[3*i+1]-g->y0)/rc); if(cx<1)cx=1; if(cx>nx-2)cx=nx-2; if(cy<1)cy=1; if(cy>ny-2)cy=ny-2; cell[i]=cy*nx+cx; cs[cell[i]+1]++; }
  for(int c=0;c<nx*ny;c++)cs[c+1]+=cs[c];
  for(int i=n-1;i>=0;i--){int k=--cs[cell[i]+1]; ord[k]=i; sx[3*k]=x[3*i]; sx[3*k+1]=x[3*i+1]; sx[3*k+2]=x[3*i+2];}
  /* now cs[c+1] is the start of cell c and cs[c+2] its end */
  int m=0;
  for(int i=0;i<n;i++){ g->start[i]=m; if(m+400>g->cap){g->cap*=2; g->list=realloc(g->list,sizeof(int)*g->cap);} int c=cell[i]; const double X=x[3*i],Y=x[3*i+1],Z=x[3*i+2]; int*L=g->list; const int m0=m;
    for(int dy=-1;dy<=1;dy++){ int k0=cs[c+dy*nx-1+1],k1=c+dy*nx+3<=nx*ny?cs[c+dy*nx+3]:n;
      for(int k=k0;k<k1;k++){ double a=X-sx[3*k],b=Y-sx[3*k+1],d=Z-sx[3*k+2]; L[m]=ord[k]; m+=(a*a+b*b+d*d<rmax2)&(ord[k]!=i)&(m-m0<390); } } }
  g->start[n]=m; memcpy(g->xb,x,sizeof(double)*3*n);
}

/* top,root,tip: (nf, na, nw*nr, 3); tine index = row*nw + column */
/* Hunt-Crossley damping coefficient k*overlap/v_hc, bounded for the explicit step */
static inline double damp(double c,double lo,double hi){return c<lo?lo:(c>hi?hi:c);}
static inline double segd2(const double*A,const double*B,const double*X){
  double e[3]={B[0]-A[0],B[1]-A[1],B[2]-A[2]},q[3]={X[0]-A[0],X[1]-A[1],X[2]-A[2]},u=clampd((q[0]*e[0]+q[1]*e[1]+q[2]*e[2])/(e[0]*e[0]+e[1]*e[1]+e[2]*e[2]+1e-15),0,1),d2=0;
  for(int d=0;d<3;d++){double y=q[d]-u*e[d]; d2+=y*y;} return d2; }
int simulate(const double*p,int nf,double tf,int n,const double*x0,const double*rad,int na,int nw,int nr,
             const double*top,const double*root,const double*tip,double*outx,double*outtip,double*stats){
  const double zt=p[P_ZT],G=p[P_G],kn=p[P_KN],mubb=p[P_MUBB],mubt=p[P_MUBT],muti=p[P_MUTI],ktb=p[P_KTB],kt=p[P_KTINE],ct=p[P_CTINE],mutip=p[P_MUTIP],rti=p[P_RTINE],rfe=p[P_RFER];
  int ns=(int)ceil(tf/p[P_DT]-1e-9); const double dt=tf/ns; int nt=nw*nr,NT=na*nt;
  double *x=malloc(sizeof(double)*3*n),*v=calloc(3*n,sizeof(double)),*f=malloc(sizeof(double)*3*n),*Ca=calloc(n,sizeof(double)),*m=malloc(sizeof(double)*n);
  double *T=malloc(sizeof(double)*3*NT),*Tv=calloc(3*NT,sizeof(double)),*Tf=calloc(3*NT,sizeof(double)),*Tk=calloc(NT,sizeof(double));
  double *A=malloc(sizeof(double)*3*NT),*B=malloc(sizeof(double)*3*NT),*C=malloc(sizeof(double)*3*NT),*M=malloc(sizeof(double)*3*NT),*Av=malloc(sizeof(double)*3*NT),*SG=malloc(sizeof(double)*24*NT),*Df=calloc(3*NT,sizeof(double));
  int *aw=malloc(sizeof(int)*n); double rmax=0,r0=0; memcpy(x,x0,sizeof(double)*3*n);
  for(int i=0;i<n;i++){aw[i]=1; if(rad[i]>rmax)rmax=rad[i]; r0+=rad[i]/n;}
  for(int i=0;i<n;i++){double q=rad[i]/r0; m[i]=p[P_M]*q*q*q;}
  const double kc=p[P_KC],krad=p[P_KRAD],kappa=p[P_KAPPA],lay=p[P_LAY],m0=p[P_M],ihc=1/p[P_VHC],cmx=.25*m0/dt,cn=2*p[P_ZETA]*sqrt(kn*m0*.5),ctn=2*p[P_ZETA]*sqrt(ktb*m0),gt=.1*m0/dt,vs=p[P_VSLEEP]; const int slp=(int)(.03/dt);
  double skin=1.0*r0,rc=2*rmax+skin; NL g; memset(&g,0,sizeof g); g.next=malloc(sizeof(int)*2*n); g.start=malloc(sizeof(int)*(n+1)); g.cap=16*n+4096; g.list=malloc(sizeof(int)*g.cap); g.xb=malloc(sizeof(double)*6*n);
  const int maxp=n*nr; int*pi_=malloc(sizeof(int)*na*maxp),*pr_=malloc(sizeof(int)*na*maxp),npr[8];
  build(&g,n,x,rc,rc*rc); memcpy(T,tip,sizeof(double)*3*NT); long work=0,nb=0; int bad=0;
  for(int i=0;i<n;i++)aw[i]=slp;
  for(int fr=0;fr<nf;fr++){
    memcpy(outx+(size_t)fr*3*n,x,sizeof(double)*3*n); memcpy(outtip+(size_t)fr*3*NT,T,sizeof(double)*3*NT);
    if(fr==nf-1)break;
    const double*t0=top+(size_t)fr*3*NT,*t1=t0+3*NT,*q0=root+(size_t)fr*3*NT,*q1=q0+3*NT,*s0=tip+(size_t)fr*3*NT,*s1=s0+3*NT;
    /* an arm whose brush stays well above the beads during this frame needs no contact search */
    int near[8]; double zmaxb=zt; for(int i=0;i<n;i++) if(x[3*i+2]+rad[i]>zmaxb)zmaxb=x[3*i+2]+rad[i];
    for(int a=0;a<na;a++){double lo=1e9; for(int k=a*nt;k<(a+1)*nt;k++){lo=fmin(lo,fmin(fmin(s0[3*k+2],s1[3*k+2]),fmin(q0[3*k+2],q1[3*k+2]))); lo=fmin(lo,T[3*k+2]);} near[a]=lo<zmaxb+.012;}
    for(int a=0;a<na;a++)npr[a]=-1;
    int anynear=0; for(int a=0;a<na;a++)anynear|=near[a];
    for(int s=0;s<ns;s++){
      double w=(s+1.)/ns; int awake=0; for(int i=0;i<n;i++)awake+=aw[i]>0;
      if(!anynear){ if(!awake){ for(int k=0;k<3*NT;k++){T[k]=s1[k];} break; } }
      /* --- bristles --- */
      for(int a=0;a<na;a++){
        if(!near[a]){ for(int k=3*a*nt;k<3*(a+1)*nt;k++){T[k]=s0[k]+(s1[k]-s0[k])*w; Tv[k]=0; Df[k]=0;} continue; }
        for(int k=a*nt;k<(a+1)*nt;k++){
          double R[3],S[3],F[3],L=0; for(int d=0;d<3;d++){C[3*k+d]=t0[3*k+d]+(t1[3*k+d]-t0[3*k+d])*w; R[d]=q0[3*k+d]+(q1[3*k+d]-q0[3*k+d])*w; S[d]=s0[3*k+d]+(s1[3*k+d]-s0[3*k+d])*w; Av[3*k+d]=(q1[3*k+d]-q0[3*k+d])/tf; L+=(S[d]-R[d])*(S[d]-R[d]);} L=sqrt(L);
          double*P=T+3*k,o[3]={P[0],P[1],P[2]}; const int kk=k-a*nt,c_=kk%nw,r_=kk/nw; int nb_[4],nn=0; if(c_>0)nb_[nn++]=k-1; if(c_<nw-1)nb_[nn++]=k+1; if(r_>0)nb_[nn++]=k-nw; if(r_<nr-1)nb_[nn++]=k+nw;
          const double zk=zt+(nr-1-r_)*lay;   /* rows of the folded pack lie on each other; the leading row is on the table */
          double den=ct+dt*(kt+nn*kc+Tk[k]);
          for(int d=0;d<3;d++){F[d]=kt*(S[d]-P[d])+Tf[3*k+d]; for(int z=0;z<nn;z++)F[d]+=kc*(Df[3*nb_[z]+d]-(P[d]-S[d]));}
          /* a pressed bristle keeps its length: it folds outward, so the chord root-tip stays near kappa*L */
          if(S[2]<zk&&krad>0){ double H=R[2]-zk,rt=kappa*kappa*L*L-H*H,ex=P[0]-R[0],ey=P[1]-R[1],r=hypot(ex,ey); rt=rt>0?sqrt(rt):0; if(r>1e-4){double q=krad*(rt-r)/r; F[0]+=q*ex; F[1]+=q*ey; den+=dt*krad;} }
          if(P[2]<=zk+1e-6&&F[2]<0){ double N=-F[2],h=hypot(F[0],F[1]); if(h>mutip*N){double q=(h-mutip*N)/h/den*dt; P[0]+=F[0]*q; P[1]+=F[1]*q;} }
          else for(int d=0;d<3;d++)P[d]+=F[d]/den*dt;
          if(P[2]<zk)P[2]=zk;
          double e[3]={P[0]-R[0],P[1]-R[1],P[2]-R[2]},l=sqrt(e[0]*e[0]+e[1]*e[1]+e[2]*e[2]);
          if(l>L){ for(int d=0;d<3;d++)P[d]=R[d]+e[d]*L/l;
            if(P[2]<zk){ P[2]=zk; double H=R[2]-zk,hh=L*L-H*H; hh=hh>0?sqrt(hh):0; double q=hypot(e[0],e[1]); if(q>1e-9){P[0]=R[0]+e[0]*hh/q; P[1]=R[1]+e[1]*hh/q;} } }
          for(int d=0;d<3;d++){Df[3*k+d]=P[d]-S[d]; Tv[3*k+d]=clampd((P[d]-o[d])/dt,-2,2); B[3*k+d]=R[d]; M[3*k+d]=.25*R[d]+.5*(R[d]+.5*(S[d]-R[d]))+.25*P[d];}
          if(M[3*k+2]<zk+.0005)M[3*k+2]=zk+.0005;
          Tf[3*k]=Tf[3*k+1]=Tf[3*k+2]=0; Tk[k]=0;
          const double*Q[4]={C+3*k,B+3*k,M+3*k,T+3*k}; for(int sg=0;sg<3;sg++){double*q=SG+24*k+8*sg,l2=1e-15; for(int d=0;d<3;d++){q[d]=Q[sg][d]; q[3+d]=Q[sg+1][d]-Q[sg][d]; l2+=q[3+d]*q[3+d];} q[6]=1/l2; q[7]=(Q[sg][2]<Q[sg+1][2]?Q[sg][2]:Q[sg+1][2])-(sg==0?rfe:rti);}
        } }
      for(int i=0;i<n;i++) if(aw[i]>0){f[3*i]=f[3*i+1]=0; f[3*i+2]=-m[i]*G;}
      /* --- bead / brush contact --- */
      for(int a=0;a<na;a++){ if(!near[a])continue;
        double lo[3]={1e9,1e9,1e9},hi[3]={-1e9,-1e9,-1e9}; const double pad=rmax+fmax(rti,rfe);
        for(int k=a*nt;k<(a+1)*nt;k++)for(int d=0;d<3;d++){double u=T[3*k+d],q=B[3*k+d]; if(u<lo[d])lo[d]=u; if(q<lo[d])lo[d]=q; if(u>hi[d])hi[d]=u; if(q>hi[d])hi[d]=q;}
        if(lo[2]>zmaxb+.01){npr[a]=-1; continue;}
        /* candidate (bead,row) pairs, refreshed every 8 steps with a margin */
        if((s&7)==0||npr[a]<0){ int q=0; const double pm=pad+.003;
          for(int i=0;i<n;i++){ const double*X=x+3*i; if(X[0]<lo[0]-pm||X[0]>hi[0]+pm||X[1]<lo[1]-pm||X[1]>hi[1]+pm||X[2]<lo[2]-pm)continue;
            for(int r=0;r<nr;r++){ int k0=a*nt+r*nw,k1=k0+nw-1; double ur=0,ut=0,dr=0,dq=0;
              for(int d=0;d<3;d++){double e=B[3*k1+d]-B[3*k0+d],g_=T[3*k1+d]-T[3*k0+d]; ur+=(X[d]-B[3*k0+d])*e; dr+=e*e; ut+=(X[d]-T[3*k0+d])*g_; dq+=g_*g_;}
              ur=clampd(ur/dr*(nw-1),0,nw-1); ut=clampd(ut/(dq+1e-12)*(nw-1),0,nw-1); int k=k0+(int)(.5*(ur+ut)+.5); double best=1e9;
              for(int sg=0;sg<3;sg++){ const double*P0=sg==0?C+3*k:(sg==1?B+3*k:M+3*k),*P1=sg==0?B+3*k:(sg==1?M+3*k:T+3*k); double d2=segd2(P0,P1,X); if(d2<best)best=d2; }
              double lim=rad[i]+fmax(rti,rfe)+.013; if(best<lim*lim&&q<maxp){pi_[a*maxp+q]=i; pr_[a*maxp+q]=r; q++;} } }
          npr[a]=q; }
        for(int z_=0;z_<npr[a];z_++){ int i=pi_[a*maxp+z_],r=pr_[a*maxp+z_]; const double*X=x+3*i; int touched=0; double Fs[3]={0,0,0},Cs=0;
          int k0=a*nt+r*nw,k1=k0+nw-1; double ur=0,ut=0,dr=0,dq=0;
          for(int d=0;d<3;d++){double e=B[3*k1+d]-B[3*k0+d],h_=T[3*k1+d]-T[3*k0+d]; ur+=(X[d]-B[3*k0+d])*e; dr+=e*e; ut+=(X[d]-T[3*k0+d])*h_; dq+=h_*h_;}
          ur=ur/dr*(nw-1); ut=ut/(dq+1e-12)*(nw-1); int c0=(int)floor(fmin(ur,ut)-1.5),c1=(int)ceil(fmax(ur,ut)+1.5); if(c0<0)c0=0; if(c1>nw-1)c1=nw-1;
          for(int c=c0;c<=c1;c++){ int k=k0+c;
            const double*g_=SG+24*k; const double ztop=X[2]+rad[i];
            for(int sg=0;sg<3;sg++,g_+=8){ if(g_[7]>ztop)continue; const double R=rad[i]+(sg==0?rfe:rti);
              const double q0_=X[0]-g_[0],q1_=X[1]-g_[1],q2_=X[2]-g_[2],u=clampd((q0_*g_[3]+q1_*g_[4]+q2_*g_[5])*g_[6],0,1);
              const double D[3]={q0_-u*g_[3],q1_-u*g_[4],q2_-u*g_[5]},d2=D[0]*D[0]+D[1]*D[1]+D[2]*D[2]; if(d2>=R*R)continue;
              double d=sqrt(d2)+1e-12,N[3]={D[0]/d,D[1]/d,D[2]/d},lv=sg==0?0:(sg==1?.5*u:.5+.5*u),rv[3];
              for(int z=0;z<3;z++)rv[z]=v[3*i+z]-(Av[3*k+z]*(1-lv)+Tv[3*k+z]*lv);
              double vn=rv[0]*N[0]+rv[1]*N[1]+rv[2]*N[2],fe=ktb*(R-d),cd=fe*ihc+.4*ctn,fn=fe-cd*vn; if(fn<0)fn=0; else Cs+=cd+dt*ktb; double vt[3],vm=0; for(int z=0;z<3;z++){vt[z]=rv[z]-vn*N[z]; vm+=vt[z]*vt[z];} vm=sqrt(vm)+1e-12;
              double ft=fmin(muti*fn,.5*gt*vm)/vm; touched=1;
              for(int z=0;z<3;z++){double q_=fn*N[z]-ft*vt[z]; Fs[z]+=q_; Tf[3*k+z]-=q_*lv;} Tk[k]+=(ktb+cd/dt)*lv*lv; } }
          if(touched){ if(aw[i]<=0){f[3*i]=f[3*i+1]=0; f[3*i+2]=-m[i]*G;} aw[i]=slp; Ca[i]+=Cs; for(int z=0;z<3;z++)f[3*i+z]+=Fs[z]; } } }
      /* --- bead / bead --- */
      for(int i=0;i<n;i++){ if(aw[i]<=0)continue; const double*X=x+3*i; work++;
        for(int z=g.start[i];z<g.start[i+1];z++){ int j=g.list[z]; if(aw[j]>0&&j<i)continue;
          double D0=X[0]-x[3*j],D1=X[1]-x[3*j+1],D2=X[2]-x[3*j+2],d2=D0*D0+D1*D1+D2*D2,R=rad[i]+rad[j]; if(d2>=R*R)continue;
          double d=sqrt(d2)+1e-12; D0/=d; D1/=d; D2/=d; double r0_=v[3*i]-v[3*j],r1=v[3*i+1]-v[3*j+1],r2=v[3*i+2]-v[3*j+2],vn=r0_*D0+r1*D1+r2*D2;
          double fe=kn*(R-d),fn=fe-damp(fe*ihc,.5*cn,cmx)*vn; if(fn<0)fn=0; double a0=r0_-vn*D0,a1=r1-vn*D1,a2=r2-vn*D2,vm=sqrt(a0*a0+a1*a1+a2*a2)+1e-12,ft=fmin(mubb*fn,gt*vm)/vm;
          double F0=fn*D0-ft*a0,F1=fn*D1-ft*a1,F2=fn*D2-ft*a2; f[3*i]+=F0; f[3*i+1]+=F1; f[3*i+2]+=F2;
          if(aw[j]>0){f[3*j]-=F0; f[3*j+1]-=F1; f[3*j+2]-=F2;}
          else if(fabs(v[3*i])+fabs(v[3*i+1])+fabs(v[3*i+2])>4*vs&&vn<0){aw[j]=-1; } } }
      /* --- integrate, table contact with Coulomb friction --- */
      double mv=0;
      for(int i=0;i<n;i++){ if(aw[i]<=0){ if(aw[i]<0)aw[i]=slp; continue; } double*X=x+3*i,*V=v+3*i,q=dt/(m[i]+dt*Ca[i]),qz=q;
        double pen=rad[i]-(X[2]-zt),N=0; if(pen>0){double cd=kn*pen*ihc+.7*cn; N=kn*pen-cd*V[2]; if(N<0)N=0; else qz=dt/(m[i]+dt*(Ca[i]+cd+dt*kn));} Ca[i]=0;
        V[0]+=f[3*i]*q; V[1]+=f[3*i+1]*q; V[2]+=(f[3*i+2]+N)*qz;
        if(N>0){double h=hypot(V[0],V[1]),c=mubt*N*q; if(h<=c)V[0]=V[1]=0; else{V[0]*=1-c/h; V[1]*=1-c/h;}}
        double sp=sqrt(V[0]*V[0]+V[1]*V[1]+V[2]*V[2]); if(!(sp<1e3)){bad=1; V[0]=V[1]=V[2]=0; sp=0;} if(sp>3){V[0]*=3/sp; V[1]*=3/sp; V[2]*=3/sp;}
        X[0]+=V[0]*dt; X[1]+=V[1]*dt; X[2]+=V[2]*dt;
        if(sp<vs){ if(--aw[i]==0)V[0]=V[1]=V[2]=0; } else aw[i]=slp;
        double e0=X[0]-g.xb[3*i],e1=X[1]-g.xb[3*i+1],e2=X[2]-g.xb[3*i+2],e=e0*e0+e1*e1+e2*e2; if(e>mv)mv=e; }
      if(mv>.25*skin*skin){build(&g,n,x,rc,rc*rc); nb++;}
      if((s&15)==0){zmaxb=zt; for(int i=0;i<n;i++) if(x[3*i+2]+rad[i]>zmaxb)zmaxb=x[3*i+2]+rad[i];}
    } }
  stats[0]=work; stats[1]=nb; stats[2]=bad;
  free(pi_);free(pr_);free(x);free(v);free(f);free(Ca);free(m);free(T);free(Tv);free(Tf);free(Tk);free(A);free(B);free(C);free(M);free(Av);free(SG);free(Df);free(aw);free(g.head);free(g.next);free(g.start);free(g.list);free(g.xb); return bad;
}

/* ---- rasteriser with z-buffer; W,H in samples ---- */
/* start a picture: background bg (may be 0), darkened by the shadow map sh (may be 0) */
void begin(int W,int H,float*zb,int*id,float*rgb,const float*bg,const float*sh){
  const int n=W*H; for(int i=0;i<n;i++)zb[i]=1e9f; memset(id,0,sizeof(int)*n); if(!bg)return;
  if(!sh){memcpy(rgb,bg,sizeof(float)*3*n); return;} for(int i=0;i<n;i++){const float q=1-sh[i]; rgb[3*i]=bg[3*i]*q; rgb[3*i+1]=bg[3*i+1]*q; rgb[3*i+2]=bg[3*i+2]*q;}
}
/* px: x,y,depth per vertex; F: vertex index; col: one colour per triangle (0: ids only) */
void draw_mesh(int W,int H,float*zb,float*rgb,int*id,int nt,const float*px,const int*F,const float*col,int tid,float S){
  for(int t=0;t<nt;t++){ const float*a=px+3*F[3*t],*b=px+3*F[3*t+1],*c=px+3*F[3*t+2]; if(a[2]<=.05f||b[2]<=.05f||c[2]<=.05f)continue;
    const float ax=a[0]*S,ay=a[1]*S,bx=b[0]*S,by=b[1]*S,cx=c[0]*S,cy=c[1]*S; float den=(bx-ax)*(cy-ay)-(cx-ax)*(by-ay); if(fabsf(den)<1e-7f)continue; den=1/den;
    const float lx=fminf(ax,fminf(bx,cx)),hx=fmaxf(ax,fmaxf(bx,cx)),ly=fminf(ay,fminf(by,cy)),hy=fmaxf(ay,fmaxf(by,cy)); if(hx<0||hy<0||lx>=W||ly>=H)continue;
    const int x0=lx<0?0:(int)lx,x1=hx>=W?W-1:(int)hx,y0=ly<0?0:(int)ly,y1=hy>=H?H-1:(int)hy; const float ia=1/a[2],ib=1/b[2],ic=1/c[2];
    const float ux=(cy-ay)*den,uy=-(cx-ax)*den,wx=-(by-ay)*den,wy=(bx-ax)*den;
    for(int y=y0;y<=y1;y++){ float u=(x0+.5f-ax)*ux+(y+.5f-ay)*uy,w=(x0+.5f-ax)*wx+(y+.5f-ay)*wy;
      for(int x=x0;x<=x1;x++,u+=ux,w+=wx){ const float q=1-u-w; if(u<-1e-5f||w<-1e-5f||q<-1e-5f)continue; const float z=1/(q*ia+u*ib+w*ic); const int k=y*W+x;
        if(z<zb[k]){zb[k]=z; id[k]=tid; if(col){rgb[3*k]=col[3*t]; rgb[3*k+1]=col[3*t+1]; rgb[3*k+2]=col[3*t+2];}} } } }
}
/* sp: x,y,depth, radius in px along x and y, radius in m; L: light direction in camera axes; col 0: ids only */
void draw_spheres(int W,int H,float*zb,float*rgb,int*id,int n,const float*sp,const float*col,int sid,const float*L,float amb,float spec,float S){
  for(int i=0;i<n;i++){ const float*s=sp+6*i; if(s[2]<=.05f)continue; const float cx=s[0]*S,cy=s[1]*S,rx=s[3]*S,ry=s[4]*S; int x0=(int)floorf(cx-rx),x1=(int)ceilf(cx+rx),y0=(int)floorf(cy-ry),y1=(int)ceilf(cy+ry);
    if(x0<0)x0=0; if(y0<0)y0=0; if(x1>=W)x1=W-1; if(y1>=H)y1=H-1; const float*c=col+3*i;
    for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){ const float a=(x+.5f-cx)/rx,b=(y+.5f-cy)/ry; float q=1-a*a-b*b; if(q<=0)continue; q=sqrtf(q); const float z=s[2]-s[5]*q; const int k=y*W+x;
      if(z<zb[k]){ zb[k]=z; id[k]=sid; if(col){float l=a*L[0]+b*L[1]-q*L[2]; if(l<0)l=0; float h=l*l; h*=h; h*=h; h*=h; const float e=amb+(1-amb)*l; for(int d=0;d<3;d++)rgb[3*k+d]=c[d]*e+spec*h;} } } }
}
/* share of samples of each pixel that show object `which` */
void cover(int w,int h,int S,const int*id,int which,float*out){
  const float q=1.f/(S*S); for(int y=0;y<h;y++)for(int x=0;x<w;x++){int c=0; for(int j=0;j<S;j++){const int*p=id+(size_t)(y*S+j)*w*S+x*S; for(int i=0;i<S;i++)c+=p[i]==which;} out[y*w+x]=c*q;}
}
/* average the samples to an 8-bit picture */
void resolve(int w,int h,int S,const float*rgb,unsigned char*out){
  const float q=255.f/(S*S); for(int y=0;y<h;y++)for(int x=0;x<w;x++){float c0=0,c1=0,c2=0; for(int j=0;j<S;j++){const float*p=rgb+3*((size_t)(y*S+j)*w*S+x*S); for(int i=0;i<S;i++){c0+=p[3*i];c1+=p[3*i+1];c2+=p[3*i+2];}}
    unsigned char*o=out+3*((size_t)y*w+x); c0=c0*q+.5f; c1=c1*q+.5f; c2=c2*q+.5f; o[0]=c0>255?255:c0<0?0:c0; o[1]=c1>255?255:c1<0?0:c1; o[2]=c2>255?255:c2<0?0:c2;}
}
