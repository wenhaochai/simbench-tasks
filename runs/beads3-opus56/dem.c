/* Discrete-element simulation: spherical beads (no spin: the real beads are
   irregular and do not roll), table plane z=0, compliant bristle tufts.
   All accelerations are per unit bead mass. Beads move ONLY by the contact forces, friction and gravity below. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define MN 64
typedef struct {int n,nt; double r; double *x,*v,*xi0; int *nn,*nb; double *xi; int *sl;
 double *tx,*tv; double kn,cn,kt,ct,mut,mub,mubr,mutt; double kb,cb,ka,mt,rb; int kill;} S;
/* par: r kn cn kt mut mub mubr mutt kb cb ka mt rb coh */
static void nlist(int n,const double*x,double rc,int*nn,int*nb,double*xi,const int*active){
  static int *on=0,*onb=0;static double*oxi=0;static int cap=0;
  if(cap<n){on=realloc(on,n*sizeof(int));onb=realloc(onb,n*MN*sizeof(int));oxi=realloc(oxi,3*n*MN*sizeof(double));cap=n;}
  memcpy(on,nn,n*sizeof(int));memcpy(onb,nb,n*MN*sizeof(int));memcpy(oxi,xi,3*n*MN*sizeof(double));
  double lo[2]={1e9,1e9},hi[2]={-1e9,-1e9};
  for(int i=0;i<n;i++)for(int k=0;k<2;k++){double a=x[3*i+k];if(a<lo[k])lo[k]=a;if(a>hi[k])hi[k]=a;}
  int gx=(int)((hi[0]-lo[0])/rc)+1,gy=(int)((hi[1]-lo[1])/rc)+1;if(gx>2000)gx=2000;if(gy>2000)gy=2000;
  int*h=malloc(gx*gy*sizeof(int)),*nx=malloc(n*sizeof(int));for(int i=0;i<gx*gy;i++)h[i]=-1;
  #define CX(i) ({int c=(int)((x[3*(i)]-lo[0])/rc);c<gx?c:gx-1;})
  #define CY(i) ({int c=(int)((x[3*(i)+1]-lo[1])/rc);c<gy?c:gy-1;})
  for(int i=n-1;i>=0;i--){int c=CX(i)*gy+CY(i);nx[i]=h[c];h[c]=i;}
  for(int i=0;i<n;i++){int cx=CX(i),cy=CY(i),m=0;
    for(int a=cx-1;a<=cx+1;a++)for(int b=cy-1;b<=cy+1;b++){if(a<0||b<0||a>=gx||b>=gy)continue;
      for(int j=h[a*gy+b];j>=0;j=nx[j])if(j>i){double d0=x[3*i]-x[3*j],d1=x[3*i+1]-x[3*j+1],d2=x[3*i+2]-x[3*j+2];
        if(d0*d0+d1*d1+d2*d2<rc*rc&&m<MN){nb[i*MN+m]=j;double*q=xi+3*(i*MN+m);q[0]=q[1]=q[2]=0;
          for(int k=0;k<on[i];k++)if(onb[i*MN+k]==j){memcpy(q,oxi+3*(i*MN+k),24);break;} m++;}}}
    nn[i]=m;}
  free(h);free(nx);
}
/* advance nsub fine samples, each with spf steps. R:(nsub+1,nt,3) roots, D:(nsub+1,nt,3) rest tip minus root */
int dem_run(int n,double*x,double*v,double*xt,int*nn,int*nb,double*xi,int*sl,int nt,double*tx,double*tv,
  const double*R,const double*D,int nsub,int spf,double dt,const double*P){
  double r=P[0],kn=P[1],cn=P[2],kt=P[3],mut=P[4],mub=P[5],mubr=P[6],mutt=P[7],kb=P[8],cb=P[9],ka=P[10],mt=P[11],rb=P[12],kc=P[13],cc=P[14],g=9.81;int nw=(int)P[15],nl=(int)P[16];
  double ct=2*sqrt(kt)*.5, skin=.35*r, rc=2*r+skin;
  double*a=calloc(3*n,8),*xr=malloc(24*n);int*mvd=calloc(n,4);
  nlist(n,x,rc,nn,nb,xi,0);memcpy(xr,x,24*n);
  int nstep=nsub*spf;double*U=calloc(3*nt,8); /* bending of each tuft = tip minus rest tip */
  int*cl=malloc(nt*512*sizeof(int)),*cn_=calloc(nt,sizeof(int)); /* candidate beads of each tuft, refreshed every 10 steps */
  for(int s=0;s<nstep;s++){
    double w=(double)(s%spf+1)/spf;int f=s/spf;
    double mx=0;
    for(int i=0;i<n;i++)if(sl[i]<200){double d=0;for(int k=0;k<3;k++){double e=x[3*i+k]-xr[3*i+k];d+=e*e;}if(d>mx)mx=d;}
    if(mx>skin*skin*.24){nlist(n,x,rc,nn,nb,xi,0);memcpy(xr,x,24*n);}
    for(int i=0;i<n;i++){a[3*i]=a[3*i+1]=0;a[3*i+2]=-g;mvd[i]=0;}
    /* bead-bead */
    for(int i=0;i<n;i++)for(int m=0;m<nn[i];m++){int j=nb[i*MN+m];if(sl[i]>=200&&sl[j]>=200)continue;
      double*q=xi+3*(i*MN+m);double d[3],l2=0;for(int k=0;k<3;k++){d[k]=x[3*i+k]-x[3*j+k];l2+=d[k]*d[k];}
      if(l2>=4*r*r){q[0]=q[1]=q[2]=0;continue;}
      double l=sqrt(l2)+1e-12,vn=0,vr[3];for(int k=0;k<3;k++){d[k]/=l;vr[k]=v[3*i+k]-v[3*j+k];vn+=vr[k]*d[k];}
      double fn=kn*(2*r-l)-cn*vn;if(fn<0)fn=0;
      double qn=q[0]*d[0]+q[1]*d[1]+q[2]*d[2],ft[3],fl=0;
      for(int k=0;k<3;k++){q[k]+=(vr[k]-vn*d[k])*dt-qn*d[k];ft[k]=-kt*q[k]-ct*(vr[k]-vn*d[k]);fl+=ft[k]*ft[k];}
      fl=sqrt(fl);double lim=mub*fn;
      if(fl>lim){double c=lim/(fl+1e-12);for(int k=0;k<3;k++){ft[k]*=c;q[k]=-ft[k]/kt;}}
      for(int k=0;k<3;k++){double F=fn*d[k]+ft[k];a[3*i+k]+=F;a[3*j+k]-=F;}
      double vi=v[3*i]*v[3*i]+v[3*i+1]*v[3*i+1]+v[3*i+2]*v[3*i+2],vj=v[3*j]*v[3*j]+v[3*j+1]*v[3*j+1]+v[3*j+2]*v[3*j+2];
      if(vi>1e-5)mvd[j]=1; if(vj>1e-5)mvd[i]=1;
    }
    /* tufts */
    for(int t=0;t<nt;t++)for(int k=0;k<3;k++){int o=3*(f*nt+t)+k;U[3*t+k]=tx[3*t+k]-((R[o]+D[o])*(1-w)+(R[o+3*nt]+D[o+3*nt])*w);}
    for(int t=0;t<nt;t++){
      double rt[3],vt[3],e[3];const double*R0=R+3*(f*nt+t),*R1=R0+3*nt,*D0=D+3*(f*nt+t),*D1=D0+3*nt;double L=0;
      for(int k=0;k<3;k++){rt[k]=R0[k]*(1-w)+R1[k]*w;vt[k]=(R1[k]-R0[k])/(spf*dt);double dd=D0[k]*(1-w)+D1[k]*w;L+=dd*dd;e[k]=rt[k]+dd;}
      L=sqrt(L);double*X=tx+3*t,*V=tv+3*t;
      if(rt[2]>L+8*r){memcpy(X,e,24);memcpy(V,vt,24);cn_[t]=0;continue;}
      double F[3],ax[3],l=0;
      for(int k=0;k<3;k++){ax[k]=X[k]-rt[k];l+=ax[k]*ax[k];}l=sqrt(l)+1e-9;
      double lv=0;for(int k=0;k<3;k++)lv+=ax[k]/l*(V[k]-vt[k]);
      double fa=-ka*(l-L)-2*.4*sqrt(ka*mt)*lv;
      for(int k=0;k<3;k++)F[k]=kb*(e[k]-X[k])-cb*(V[k]-vt[k])+fa*ax[k]/l;
      /* neighbouring tufts of the same brush support each other */
      {int b=t/(nw*nl),l=t%(nw*nl)/nw,q=t%nw;int nbz[4]={q>0?t-1:-1,q<nw-1?t+1:-1,l>0?t-nw:-1,l<nl-1?t+nw:-1};(void)b;
       for(int h=0;h<4;h++)if(nbz[h]>=0)for(int k=0;k<3;k++)F[k]+=kc*(U[3*nbz[h]+k]-U[3*t+k])+cc*(tv[3*nbz[h]+k]-V[k]);}
      /* beads */
      double lo[3],hi[3],cut=r+rb;for(int k=0;k<3;k++){lo[k]=fmin(rt[k],X[k])-cut;hi[k]=fmax(rt[k],X[k])+cut;}
      if(s%10==0){const double g=.003;int m=0;for(int i=0;i<n&&m<512;i++){const double*b=x+3*i;
        if(b[0]>lo[0]-g&&b[0]<hi[0]+g&&b[1]>lo[1]-g&&b[1]<hi[1]+g&&b[2]>lo[2]-g)cl[t*512+m++]=i;}cn_[t]=m;}
      for(int c_=0;c_<cn_[t];c_++){int i=cl[t*512+c_];const double*b=x+3*i;
        if(b[0]<lo[0]||b[0]>hi[0]||b[1]<lo[1]||b[1]>hi[1]||b[2]<lo[2])continue;
        double s0=0;for(int k=0;k<3;k++)s0+=(b[k]-rt[k])*ax[k];s0/=l*l;if(s0<0)s0=0;if(s0>1)s0=1;
        double d[3],l2=0;for(int k=0;k<3;k++){d[k]=b[k]-rt[k]-s0*ax[k];l2+=d[k]*d[k];}
        if(l2>=cut*cut)continue;double dl=sqrt(l2)+1e-12,vn=0,vr[3];
        for(int k=0;k<3;k++){d[k]/=dl;vr[k]=v[3*i+k]-(vt[k]*(1-s0)+V[k]*s0);vn+=vr[k]*d[k];}
        double fn=kn*.5*(cut-dl)-cn*.7*vn;if(fn<0)fn=0;double tn=0,tg[3];
        for(int k=0;k<3;k++){tg[k]=vr[k]-vn*d[k];tn+=tg[k]*tg[k];}tn=sqrt(tn)+1e-12;
        double ff=fmin(mubr*fn,.1/dt*tn);
        for(int k=0;k<3;k++){double G=fn*d[k]-ff*tg[k]/tn;a[3*i+k]+=G;F[k]-=s0*G;}
        mvd[i]=1;
      }
      /* table under the tip */
      double pen=-X[2];
      if(pen>0){double fn=kn*mt*pen-cn*mt*V[2];if(fn<0)fn=0;double tn=hypot(V[0],V[1])+1e-12,ff=fmin(mutt*fn,.1*mt/dt*tn);
        F[2]+=fn;F[0]-=ff*V[0]/tn;F[1]-=ff*V[1]/tn;}
      for(int k=0;k<3;k++){V[k]+=dt*F[k]/mt;X[k]+=dt*V[k];}
    }
    /* table + integrate */
    for(int i=0;i<n;i++){double*b=x+3*i,*u=v+3*i,*q=xt+2*i;
      if(mvd[i])sl[i]=0;
      if(sl[i]>=200)continue;
      double pen=r-b[2];
      if(pen>0){double fn=kn*pen-cn*u[2];if(fn<0)fn=0;a[3*i+2]+=fn;double ft[2],fl=0;
        for(int k=0;k<2;k++){q[k]+=u[k]*dt;ft[k]=-kt*q[k]-ct*u[k];}fl=hypot(ft[0],ft[1]);double lim=mut*fn;
        if(fl>lim){double c=lim/(fl+1e-12);for(int k=0;k<2;k++){ft[k]*=c;q[k]=-ft[k]/kt;}}
        a[3*i]+=ft[0];a[3*i+1]+=ft[1];
      }else q[0]=q[1]=0;
      double sp=0;
      for(int k=0;k<3;k++){u[k]+=dt*a[3*i+k];sp+=u[k]*u[k];}
      if(sp>9){double c=3/sqrt(sp);for(int k=0;k<3;k++)u[k]*=c;}
      for(int k=0;k<3;k++)b[k]+=dt*u[k];
      if(sp<4e-6)sl[i]++;else sl[i]=0;
      if(sl[i]>=200)u[0]=u[1]=u[2]=0;
    }
  }
  free(cl);free(U);free(cn_);free(a);free(xr);free(mvd);return 0;
}
