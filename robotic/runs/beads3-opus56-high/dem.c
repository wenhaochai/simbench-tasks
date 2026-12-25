/* Discrete-element simulator: spherical beads + two brushes made of flexible bristle chains + rigid ferrules + table.
   Every bead moves only by the forces summed here: gravity, contact (spring-dashpot), Coulomb friction, rolling resistance.
   The recorded robot motion enters only as the pose of the two brush roots (bristle root nodes + ferrule box).
   Semi-implicit Euler, neighbour lists, resting beads are put to sleep until a contact force on them changes. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
typedef double R;
typedef struct { /* all SI */
  R dt, R0, m, kn, cn, kt, mu_bb, mu_bt, mu_br, mu_roll, zt, g;
  R rn, mn, ks, kb, kl, cd, mu_nt, knt;
  R skin, vsleep, damp;
} Par;
typedef struct { int i,j; R tx,ty,tz,fs; } Pair;
static inline R dot3(const R*a,const R*b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
static void q2m(const R*q,R*M){R w=q[0],x=q[1],y=q[2],z=q[3];
 M[0]=1-2*(y*y+z*z);M[1]=2*(x*y-w*z);M[2]=2*(x*z+w*y);M[3]=2*(x*y+w*z);M[4]=1-2*(x*x+z*z);M[5]=2*(y*z-w*x);M[6]=2*(x*z-w*y);M[7]=2*(y*z+w*x);M[8]=1-2*(x*x+y*y);}
/* poses: nb brushes, np key poses at spacing hp: [np][7] pos+quat of the brush root frame (x width, y thickness, z bristle direction) */
static void pose_at(const R*P,int np,R hp,R t,R*x,R*M){
  R s=t/hp; if(s<0)s=0; if(s>np-1.000001)s=np-1.000001; int a=(int)s; R w=s-a; const R*p=P+7*a,*r=p+7; R q[4],n=0;
  for(int c=0;c<3;c++)x[c]=p[c]*(1-w)+r[c]*w;
  R d=p[3]*r[3]+p[4]*r[4]+p[5]*r[5]+p[6]*r[6]; R sg=d<0?-1:1;
  for(int c=0;c<4;c++){q[c]=p[3+c]*(1-w)+sg*r[3+c]*w;n+=q[c]*q[c];} n=sqrt(n); for(int c=0;c<4;c++)q[c]/=n; q2m(q,M);
}
/* geo per brush: [width, thickness, bristle length, ferrule height, taper, stiffness factor] */
int dem_run(const Par*pp,int N,R*x,R*v,R*w,int nb,const R*poses,int np,R hp,const R*geo,int nx,int ny,int ns,const R*rough,
            R t0,int nout,const R*tout,float*Xout,float*Nout,R tsettle){
  const Par p=*pp; const R dt=p.dt; const int npc=ns+2; /* nodes per chain: k=0 virtual clamp, 1 root, 2.. free */
  const int NN=nb*nx*ny*npc; const R D=2*p.R0;
  R*nx3=calloc(NN*3,sizeof(R)),*nv=calloc(NN*3,sizeof(R)),*nf=calloc(NN*3,sizeof(R)),*nl=calloc(NN*3,sizeof(R)),*nr=calloc(NN*3,sizeof(R)),*nrv=calloc(NN*3,sizeof(R));
  R*f=calloc(N*3,sizeof(R)),*tq=calloc(N*3,sizeof(R)),*xb=calloc(N*3,sizeof(R)),*nxb=calloc(NN*3,sizeof(R)),*tt=calloc(N*2,sizeof(R));
  int*slp=calloc(N,sizeof(int)); 
  int cap=N*16+1024; Pair*pr=malloc(cap*sizeof(Pair)),*pr2=malloc(cap*sizeof(Pair)); int npr=0; int*st=calloc(N+1,sizeof(int));
  int cap2=NN*24+1024; int*bn=malloc(cap2*2*sizeof(int)); int nbn=0;
  R Mb[2][9],xr[2][3],Mb0[2][9],xr0[2][3];
  /* rest shape in brush frame */
  for(int b=0;b<nb;b++)for(int i=0;i<nx;i++)for(int j=0;j<ny;j++)for(int k=0;k<npc;k++){
    int id=(((b*nx+i)*ny+j)*npc+k)*3; const R*G=geo+6*b; R h=G[2]/ns; R s=(R)(k-1)/ns; if(s<0)s=0;
    nl[id]=((i+.5)/nx-.5)*(G[0]-2*p.rn*0); nl[id+1]=(ny>1?((R)j/(ny-1)-.5):0)*(G[1]-2*p.rn)*(1-G[4]*s); nl[id+2]=(k-1)*h;
    if(k>1&&rough){nl[id]+=rough[id]*s;nl[id+1]+=rough[id+1]*s;}
  }
  R t=t0; int aloft[2]={0,0}; const int nob=nx*ny*npc; const int asteps=(int)(0.15/dt);
  for(int b=0;b<nb;b++){pose_at(poses+b*np*7,np,hp,t,xr[b],Mb[b]);}
  for(int n=0;n<NN;n++){int b=n/(nx*ny*npc);R*M=Mb[b],*l=nl+3*n;for(int c=0;c<3;c++)nx3[3*n+c]=xr[b][c]+M[3*c]*l[0]+M[3*c+1]*l[1]+M[3*c+2]*l[2];
     if(nx3[3*n+2]<p.zt+p.rn&&n%npc>1)nx3[3*n+2]=p.zt+p.rn;}
  int dirty=1,nap=0,naw=0;int*ap=malloc(cap*sizeof(int)),*aw=malloc(N*sizeof(int));
  int out=0; int rebuild=1; const R rc=D+p.skin, rcn=p.R0+p.rn+p.skin; const R I=0.4*p.m*p.R0*p.R0;
  const R cs=rc>rcn?rc:rcn; const R thr=0.5*p.m*p.g; const R ct=0.25*p.m/dt, cnn=0.1*(p.m<p.mn?p.m:p.mn)/dt;
  int *head=NULL,*nxt=malloc(N*sizeof(int)); int ncell=0; long step=0; int sleepsteps=(int)(0.05/dt);
  while(out<nout){
    /* --- root motion --- */
    R tn=t+dt;
    for(int b=0;b<nb;b++){memcpy(Mb0[b],Mb[b],72);memcpy(xr0[b],xr[b],24);pose_at(poses+b*np*7,np,hp,tn,xr[b],Mb[b]);}
    /* a brush in the air: its bristles are straight again after 0.15 s and only follow the hand */
    for(int b=0;b<nb;b++){R*M=Mb[b],*M0=Mb0[b];const R*G=geo+6*b;
      R zm=xr[b][2]-fabs(M[6])*(G[0]/2+.004)-fabs(M[7])*(G[1]/2+.004)+(M[8]<0?M[8]*G[2]:0);
      int was=aloft[b]>asteps; if(zm>p.zt+6*p.R0)aloft[b]++;else aloft[b]=0; int now=aloft[b]>asteps;
      int want=!now||(out<nout&&tn>=tout[out]-1e-9); if(!want)continue;
      for(int n=b*nob;n<(b+1)*nob;n++){R*l=nl+3*n;
        for(int c=0;c<3;c++){R q=xr[b][c]+M[3*c]*l[0]+M[3*c+1]*l[1]+M[3*c+2]*l[2],q0=xr0[b][c]+M0[3*c]*l[0]+M0[3*c+1]*l[1]+M0[3*c+2]*l[2];
          nr[3*n+c]=q;nrv[3*n+c]=(q-q0)/dt;
          if(now||was||n%npc<2){nx3[3*n+c]=q;nv[3*n+c]=nrv[3*n+c];}}}
    }
    /* --- neighbour lists --- */
    if(!rebuild){R lim=0.25*p.skin*p.skin;
      for(int qi=0;qi<naw&&!rebuild;qi++){int i=3*aw[qi];R a=x[i]-xb[i],b=x[i+1]-xb[i+1],c=x[i+2]-xb[i+2];if(a*a+b*b+c*c>lim)rebuild=1;}
      for(int i=0;i<3*NN&&!rebuild;i+=3){if(i%(3*nob)==0&&aloft[i/3/nob]>asteps){i+=3*nob-3;continue;}R a=nx3[i]-nxb[i],b=nx3[i+1]-nxb[i+1],c=nx3[i+2]-nxb[i+2];if(a*a+b*b+c*c>lim)rebuild=1;}
    }
    if(rebuild){rebuild=0;dirty=1;
      R lo[2]={1e9,1e9},hi[2]={-1e9,-1e9};
      for(int i=0;i<N;i++)for(int c=0;c<2;c++){if(x[3*i+c]<lo[c])lo[c]=x[3*i+c];if(x[3*i+c]>hi[c])hi[c]=x[3*i+c];}
      if(N==0)lo[0]=lo[1]=hi[0]=hi[1]=0;
      int gx=(int)((hi[0]-lo[0])/cs)+1,gy=(int)((hi[1]-lo[1])/cs)+1; if(gx>2000)gx=2000; if(gy>2000)gy=2000;
      if(gx*gy>ncell){ncell=gx*gy;head=realloc(head,ncell*sizeof(int));}
      memset(head,-1,gx*gy*sizeof(int));
      #define CX(a) ((int)fmin(gx-1,((a)-lo[0])/cs))
      #define CY(a) ((int)fmin(gy-1,((a)-lo[1])/cs))
      for(int i=N-1;i>=0;i--){int c=CY(x[3*i+1])*gx+CX(x[3*i]);nxt[i]=head[c];head[c]=i;}
      Pair*op=pr;int onp=npr; pr=pr2;pr2=op;npr=0; int*ost=st;
      int*nst=calloc(N+1,sizeof(int));
      for(int i=0;i<N;i++){nst[i]=npr;int a=CX(x[3*i]),b=CY(x[3*i+1]);
        for(int cy=b-1;cy<=b+1;cy++)if(cy>=0&&cy<gy)for(int cx=a-1;cx<=a+1;cx++)if(cx>=0&&cx<gx)
          for(int j=head[cy*gx+cx];j>=0;j=nxt[j])if(j>i){R dx=x[3*i]-x[3*j],dy=x[3*i+1]-x[3*j+1],dz=x[3*i+2]-x[3*j+2];
            if(dx*dx+dy*dy+dz*dz<rc*rc&&npr<cap){Pair q={i,j,0,0,0,0};
              if(onp)for(int k=ost[i];k<ost[i+1];k++)if(op[k].j==j){q=op[k];break;}
              pr[npr++]=q;}}
      } nst[N]=npr; free(ost); st=nst;
      nbn=0;
      for(int n=0;n<NN;n++){R*a=nx3+3*n; if(a[0]<lo[0]-cs||a[0]>hi[0]+cs||a[1]<lo[1]-cs||a[1]>hi[1]+cs||n%npc==0||aloft[n/nob]>asteps)continue;
        int ca=(int)floor((a[0]-lo[0])/cs),cb=(int)floor((a[1]-lo[1])/cs);
        for(int cy=cb-1;cy<=cb+1;cy++)if(cy>=0&&cy<gy)for(int cx=ca-1;cx<=ca+1;cx++)if(cx>=0&&cx<gx)
          for(int j=head[cy*gx+cx];j>=0;j=nxt[j]){R dx=a[0]-x[3*j],dy=a[1]-x[3*j+1],dz=a[2]-x[3*j+2];
            if(dx*dx+dy*dy+dz*dz<rcn*rcn&&nbn<cap2){bn[2*nbn]=n;bn[2*nbn+1]=j;nbn++;}}}
      memcpy(xb,x,N*24);memcpy(nxb,nx3,NN*24);
    }
    /* --- forces on beads --- */
    if(dirty){dirty=0;nap=naw=0;for(int q=0;q<npr;q++)if(slp[pr[q].i]>=0||slp[pr[q].j]>=0)ap[nap++]=q;for(int i=0;i<N;i++)if(slp[i]>=0)aw[naw++]=i;}
    #define WAKE(i) do{if(slp[i]<0){slp[i]=0;dirty=1;}}while(0)
    for(int i=0;i<N;i++){f[3*i]=f[3*i+1]=0;f[3*i+2]=-p.m*p.g;tq[3*i]=tq[3*i+1]=tq[3*i+2]=0;}
    for(int qq=0;qq<nap;qq++){Pair*c=pr+ap[qq];int i=c->i,j=c->j;int si=slp[i]<0,sj=slp[j]<0; if(si&&sj)continue;
      R*a=x+3*i,*b=x+3*j;R d[3]={a[0]-b[0],a[1]-b[1],a[2]-b[2]};R r2=dot3(d,d);
      if(r2>=D*D){if((si||sj)&&c->fs>thr){{WAKE(i);WAKE(j);}} c->tx=c->ty=c->tz=0;c->fs=0;continue;}
      R r=sqrt(r2);R n[3]={d[0]/r,d[1]/r,d[2]/r};R de=D-r;
      R*va=v+3*i,*vb=v+3*j,*wa=w+3*i,*wb=w+3*j;
      R ws[3]={(wa[0]+wb[0])*p.R0,(wa[1]+wb[1])*p.R0,(wa[2]+wb[2])*p.R0};
      /* contact velocity of i relative to j: vi-vj - (wi+wj)R x n */
      R vr[3]={va[0]-vb[0]-(ws[1]*n[2]-ws[2]*n[1]),va[1]-vb[1]-(ws[2]*n[0]-ws[0]*n[2]),va[2]-vb[2]-(ws[0]*n[1]-ws[1]*n[0])};
      R vn=dot3(vr,n);R fn=p.kn*de-p.cn*vn;if(fn<0)fn=0;
      if(si||sj){if(fabs(p.kn*de-c->fs)>thr){WAKE(i);WAKE(j);}} else c->fs=p.kn*de;
      R vt[3]={vr[0]-vn*n[0],vr[1]-vn*n[1],vr[2]-vn*n[2]};
      R tn_=c->tx*n[0]+c->ty*n[1]+c->tz*n[2]; c->tx+=vt[0]*dt-tn_*n[0];c->ty+=vt[1]*dt-tn_*n[1];c->tz+=vt[2]*dt-tn_*n[2];
      R ft[3]={-p.kt*c->tx-ct*vt[0],-p.kt*c->ty-ct*vt[1],-p.kt*c->tz-ct*vt[2]};R fm=sqrt(dot3(ft,ft)),mx=p.mu_bb*fn;
      if(fm>mx){R s=fm>0?mx/fm:0;for(int k=0;k<3;k++)ft[k]*=s;c->tx=-ft[0]/p.kt;c->ty=-ft[1]/p.kt;c->tz=-ft[2]/p.kt;}
      R T[3]={-(n[1]*ft[2]-n[2]*ft[1])*p.R0,-(n[2]*ft[0]-n[0]*ft[2])*p.R0,-(n[0]*ft[1]-n[1]*ft[0])*p.R0};
      /* rolling resistance on relative spin */
      R wr[3]={wa[0]-wb[0],wa[1]-wb[1],wa[2]-wb[2]};R wm=sqrt(dot3(wr,wr))+1e-9;R tr=p.mu_roll*p.R0*fn,tv=0.2*I/dt*wm;if(tr>tv)tr=tv;
      for(int k=0;k<3;k++){R F=fn*n[k]+ft[k];f[3*i+k]+=F;f[3*j+k]-=F;tq[3*i+k]+=T[k]-tr*wr[k]/wm;tq[3*j+k]+=T[k]+tr*wr[k]/wm;}
    }
    /* table */
    for(int qi=0;qi<naw;qi++){int i=aw[qi];if(slp[i]<0)continue;R de=p.zt+p.R0-x[3*i+2];if(de<=0){tt[2*i]=tt[2*i+1]=0;continue;}
      R fn=p.kn*de-p.cn*v[3*i+2];if(fn<0)fn=0;R vx=v[3*i]-w[3*i+1]*p.R0,vy=v[3*i+1]+w[3*i]*p.R0;
      tt[2*i]+=vx*dt;tt[2*i+1]+=vy*dt;R fx=-p.kt*tt[2*i]-ct*vx,fy=-p.kt*tt[2*i+1]-ct*vy,fm=sqrt(fx*fx+fy*fy),mx=p.mu_bt*fn;
      if(fm>mx){R s=mx/fm;fx*=s;fy*=s;tt[2*i]=-fx/p.kt;tt[2*i+1]=-fy/p.kt;}
      f[3*i]+=fx;f[3*i+1]+=fy;f[3*i+2]+=fn;tq[3*i]+=p.R0*fy;tq[3*i+1]-=p.R0*fx;
      R*wa=w+3*i;R wm=sqrt(dot3(wa,wa))+1e-9;R tr=p.mu_roll*p.R0*fn,tv=0.2*I/dt*wm;if(tr>tv)tr=tv;for(int k=0;k<3;k++)tq[3*i+k]-=tr*wa[k]/wm;
    }
    /* --- bristles --- */
    for(int b=0;b<nb;b++)if(aloft[b]<=asteps)memset(nf+3*b*nob,0,nob*24);
    for(int c=0;c<NN;c+=npc){if(aloft[c/nob]>asteps)continue;R*X=nx3+3*c,*V=nv+3*c,*F=nf+3*c;int b=c/(nx*ny*npc);R h=geo[6*b+2]/ns; const R kb=p.kb*geo[6*b+5];
      for(int k=1;k<npc-1;k++){R*a=X+3*k,*e=a+3;R d[3]={e[0]-a[0],e[1]-a[1],e[2]-a[2]};R r=sqrt(dot3(d,d));
        R vr=(d[0]*(V[3*k+3]-V[3*k])+d[1]*(V[3*k+4]-V[3*k+1])+d[2]*(V[3*k+5]-V[3*k+2]))/r;R s=(p.ks*(r-h)+0.1*p.mn/dt*vr)/r;
        for(int m=0;m<3;m++){F[3*k+m]+=s*d[m];F[3*k+3+m]-=s*d[m];
          R bd=kb*(e[m]-2*a[m]+a[m-3]-(nr[3*(c+k+1)+m]-2*nr[3*(c+k)+m]+nr[3*(c+k-1)+m]));F[3*k+3+m]-=bd;F[3*k+m]+=2*bd;F[3*k-3+m]-=bd;}}
    }
    if(p.kl>0)for(int b=0;b<nb;b++)if(aloft[b]<=asteps)for(int i=0;i<nx;i++)for(int j=0;j<ny;j++){int c=((b*nx+i)*ny+j)*npc;
      for(int o=0;o<2;o++){int c2; if(o==0){if(i+1>=nx)continue;c2=c+ny*npc;}else{if(j+1>=ny)continue;c2=c+npc;}
        for(int k=2;k<npc;k++)for(int m=0;m<3;m++){R e=p.kl*((nx3[3*(c2+k)+m]-nx3[3*(c+k)+m])-(nr[3*(c2+k)+m]-nr[3*(c+k)+m]));nf[3*(c+k)+m]+=e;nf[3*(c2+k)+m]-=e;}}}
    for(int n=0;n<NN;n++){if(n%nob==0&&aloft[n/nob]>asteps){n+=nob-1;continue;}if(n%npc<2)continue;for(int m=0;m<3;m++)nf[3*n+m]-=p.cd*(nv[3*n+m]-nrv[3*n+m]);
      R de=p.zt+p.rn-nx3[3*n+2];if(de>0){R fn=p.knt*de-cnn*nv[3*n+2];if(fn<0)fn=0;R vx=nv[3*n],vy=nv[3*n+1],vm=sqrt(vx*vx+vy*vy)+1e-9;R ff=p.mu_nt*fn,fv=0.3*p.mn/dt*vm;if(ff>fv)ff=fv;
        nf[3*n+2]+=fn;nf[3*n]-=ff*vx/vm;nf[3*n+1]-=ff*vy/vm;}}
    /* bristle-bead contact */
    R rs=p.R0+p.rn;
    for(int q=0;q<nbn;q++){int n=bn[2*q],i=bn[2*q+1];R*a=x+3*i,*b=nx3+3*n;R d[3]={a[0]-b[0],a[1]-b[1],a[2]-b[2]};R r2=dot3(d,d);if(r2>=rs*rs)continue;
      R r=sqrt(r2)+1e-12;R nn[3]={d[0]/r,d[1]/r,d[2]/r};WAKE(i);
      R*wa=w+3*i;R vr[3]={v[3*i]-nv[3*n]-(wa[1]*nn[2]-wa[2]*nn[1])*p.R0,v[3*i+1]-nv[3*n+1]-(wa[2]*nn[0]-wa[0]*nn[2])*p.R0,v[3*i+2]-nv[3*n+2]-(wa[0]*nn[1]-wa[1]*nn[0])*p.R0};
      R vn=dot3(vr,nn);R fn=p.kn*(rs-r)-cnn*vn;if(fn<0)fn=0;R vt[3]={vr[0]-vn*nn[0],vr[1]-vn*nn[1],vr[2]-vn*nn[2]};R vm=sqrt(dot3(vt,vt))+1e-9;R ff=p.mu_br*fn,fv=cnn*vm;if(ff>fv)ff=fv;
      R ft[3]={-ff*vt[0]/vm,-ff*vt[1]/vm,-ff*vt[2]/vm};
      tq[3*i]-=(nn[1]*ft[2]-nn[2]*ft[1])*p.R0;tq[3*i+1]-=(nn[2]*ft[0]-nn[0]*ft[2])*p.R0;tq[3*i+2]-=(nn[0]*ft[1]-nn[1]*ft[0])*p.R0;
      for(int k=0;k<3;k++){R F=fn*nn[k]+ft[k];f[3*i+k]+=F;nf[3*n+k]-=F;}}
    /* ferrule box contact */
    for(int b=0;b<nb;b++){const R*G=geo+6*b;R hx=G[0]/2,hy=G[1]/2,hz=G[3]/2;R*M=Mb[b];
      /* box centre at local z = -hz; quick height reject */
      R zlow=xr[b][2]-fabs(M[6])*hx-fabs(M[7])*hy; if(zlow>p.zt+8*p.R0)continue;
      for(int i=0;i<N;i++){R d[3]={x[3*i]-xr[b][0],x[3*i+1]-xr[b][1],x[3*i+2]-xr[b][2]};
        if(fabs(d[0])>hx+.03||fabs(d[1])>hx+.03)continue;
        R l[3]={M[0]*d[0]+M[3]*d[1]+M[6]*d[2],M[1]*d[0]+M[4]*d[1]+M[7]*d[2],M[2]*d[0]+M[5]*d[1]+M[8]*d[2]+hz};
        R c[3]={fmax(-hx,fmin(hx,l[0])),fmax(-hy,fmin(hy,l[1])),fmax(-hz,fmin(hz,l[2]))};R e[3]={l[0]-c[0],l[1]-c[1],l[2]-c[2]};R r2=dot3(e,e);if(r2>=p.R0*p.R0)continue;
        R nl_[3],de;if(r2>1e-16){R r=sqrt(r2);nl_[0]=e[0]/r;nl_[1]=e[1]/r;nl_[2]=e[2]/r;de=p.R0-r;}
        else{R px=hx-fabs(l[0]),py=hy-fabs(l[1]),pz=hz-fabs(l[2]);nl_[0]=nl_[1]=nl_[2]=0;if(py<=px&&py<=pz){nl_[1]=l[1]>0?1:-1;de=py+p.R0;}else if(px<=pz){nl_[0]=l[0]>0?1:-1;de=px+p.R0;}else{nl_[2]=l[2]>0?1:-1;de=pz+p.R0;}}
        WAKE(i);
        R nw[3],vb[3];l[2]-=hz;for(int k=0;k<3;k++){nw[k]=M[3*k]*nl_[0]+M[3*k+1]*nl_[1]+M[3*k+2]*nl_[2];
          R a1=xr[b][k]+M[3*k]*l[0]+M[3*k+1]*l[1]+M[3*k+2]*l[2],a0=xr0[b][k]+Mb0[b][3*k]*l[0]+Mb0[b][3*k+1]*l[1]+Mb0[b][3*k+2]*l[2];vb[k]=v[3*i+k]-(a1-a0)/dt;}
        R vn=dot3(vb,nw);if(de>p.R0*.5)de=p.R0*.5;R fn=p.kn*de-cnn*vn;if(fn<0)fn=0;R vt[3]={vb[0]-vn*nw[0],vb[1]-vn*nw[1],vb[2]-vn*nw[2]};R vm=sqrt(dot3(vt,vt))+1e-9;R ff=p.mu_br*fn,fv=ct*vm;if(ff>fv)ff=fv;
        for(int k=0;k<3;k++)f[3*i+k]+=fn*nw[k]-ff*vt[k]/vm;}}
    /* --- integrate --- */
    const R im=dt/p.m,ii=dt/I,gd=1-(t<tsettle?60:p.damp)*dt;const R vs2=p.vsleep*p.vsleep;
    for(int qi=0;qi<naw;qi++){int i=aw[qi];if(slp[i]<0)continue;R*a=v+3*i,*b=w+3*i;
      for(int k=0;k<3;k++){a[k]=(a[k]+f[3*i+k]*im)*gd;b[k]=(b[k]+tq[3*i+k]*ii)*gd;}
      R s=dot3(a,a);if(s>4){R q=2/sqrt(s);a[0]*=q;a[1]*=q;a[2]*=q;}
      for(int k=0;k<3;k++)x[3*i+k]+=a[k]*dt;
      if(s+dot3(b,b)*p.R0*p.R0<vs2){if(++slp[i]>sleepsteps){slp[i]=-1;dirty=1;a[0]=a[1]=a[2]=b[0]=b[1]=b[2]=0;}}else slp[i]=0;}
    const R in=dt/p.mn;
    for(int n=0;n<NN;n++){if(n%nob==0&&aloft[n/nob]>asteps){n+=nob-1;continue;}if(n%npc<2)continue;R*a=nv+3*n;for(int k=0;k<3;k++){a[k]+=nf[3*n+k]*in;}R s=dot3(a,a);if(s>9){R q=3/sqrt(s);a[0]*=q;a[1]*=q;a[2]*=q;}for(int k=0;k<3;k++)nx3[3*n+k]+=a[k]*dt;}
    t=tn;step++;
    while(out<nout&&t>=tout[out]-1e-9){for(int i=0;i<3*N;i++)Xout[(long)out*3*N+i]=(float)x[i];for(int i=0;i<3*NN;i++)Nout[(long)out*3*NN+i]=(float)nx3[i];out++;}
  }
  free(nx3);free(nv);free(nf);free(nl);free(nr);free(nrv);free(f);free(tq);free(xb);free(nxb);free(tt);free(slp);free(pr);free(pr2);free(st);free(bn);free(head);free(nxt);free(ap);free(aw);
  return (int)(step&0x7fffffff);
}
