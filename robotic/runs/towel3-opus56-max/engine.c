/* engine.c - cloth dynamics with contact and friction, and a z-buffer rasterizer.
   Build: gcc -O3 -fPIC -shared -fno-math-errno -o engine.so engine.c -lm
   Cloth: XPBD (small substeps) on a grid of particles.  Forces on a particle: gravity, air drag, stretch, shear, bending,
   self contact, contact + Coulomb friction with the table and with the robot shapes.  Nothing else ever moves a particle. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define MAXPOLY 6
typedef struct { int body,np; double p[MAXPOLY][2]; double en[MAXPOLY][2],eo[MAXPOLY]; double y0,y1,rnd; } Shape; /* convex polygon in (x,z) extruded from y0 to y1, rounded */
typedef struct { double R[9],t[3]; } Pose;
#define NS 3
#define MAXS 20000
typedef struct { int n[4],ns,sh[6]; double b[4],w,xp[3],ln[6],lt[6][3],ny[6],n3[6][3],c0[6],sd[6][3]; } Samp; /* n3 normal, c0: penetration = c0 - n.p, sd: motion of the touching body point */


/* vector kernels for the inner forces: one row of independent constraints at a time (AVX2 if the machine has it) */
#define CLONES __attribute__((target_clones("avx2","default"),noinline,optimize("O3","no-trapping-math","no-math-errno")))
typedef double*restrict RD; typedef const double*restrict CRD;
CLONES static void edge_row(int n,RD ax,RD ay,RD az,RD bx,RD by,RD bz,CRD L,CRD wa,CRD wb,double ea){
#pragma GCC ivdep
  for(int i=0;i<n;i++){ double dx=bx[i]-ax[i],dy=by[i]-ay[i],dz=bz[i]-az[i],l=sqrt(dx*dx+dy*dy+dz*dz)+1e-12,c=(l-L[i])/(l*(wa[i]+wb[i]+ea)),ca=c*wa[i],cb=c*wb[i]; ax[i]+=ca*dx;ay[i]+=ca*dy;az[i]+=ca*dz;bx[i]-=cb*dx;by[i]-=cb*dy;bz[i]-=cb*dz; } }
CLONES static void bend_row(int n,RD a,RD b,RD c,CRD nb,CRD g0,CRD g1,CRD k,CRD s,CRD wa,CRD wb,CRD wc){ /* one coordinate */
#pragma GCC ivdep
  for(int i=0;i<n;i++){ double C=(g0[i]*a[i]-2*b[i]+g1[i]*c[i]-k[i]*nb[i])*s[i]; a[i]-=g0[i]*wa[i]*C; b[i]+=2*wb[i]*C; c[i]-=g1[i]*wc[i]*C; } }
CLONES static void drag_row(int n,CRD xl,CRD yl,CRD zl,CRD xr,CRD yr,CRD zr,CRD xd,CRD yd,CRD zd,CRD xt,CRD yt,CRD zt,RD vx,RD vy,RD vz,RD nx,RD ny,RD nz,double gdt,double c,double dmp){
#pragma GCC ivdep
  for(int i=0;i<n;i++){ double e0=xr[i]-xl[i],e1=yr[i]-yl[i],e2=zr[i]-zl[i],q0=xt[i]-xd[i],q1=yt[i]-yd[i],q2=zt[i]-zd[i]; double a=e1*q2-e2*q1,b=e2*q0-e0*q2,d=e0*q1-e1*q0,il=1/sqrt(a*a+b*b+d*d+1e-24); a*=il;b*=il;d*=il; nx[i]=a;ny[i]=b;nz[i]=d;
    double u=vx[i],v=vy[i],w=vz[i]-gdt,vn=c*(u*a+v*b+w*d); vx[i]=(u-vn*a)*dmp;vy[i]=(v-vn*b)*dmp;vz[i]=(w-vn*d)*dmp; } }
static void transp(const double*a,double*b,int nx,int ny){ for(int j0=0;j0<ny;j0+=8)for(int i0=0;i0<nx;i0+=8)for(int j=j0;j<ny&&j<j0+8;j++)for(int i=i0;i<nx&&i<i0+8;i++)b[i*ny+j]=a[j*nx+i]; }

static double polydist(const Shape*s,double x,double z,double*nx,double*nz){ /* signed distance to convex polygon (ccw) */
  double best=-1e9; int bi=0;
  for(int i=0;i<s->np;i++){ double d=s->en[i][0]*x+s->en[i][1]*z-s->eo[i]; if(d>best){best=d;bi=i;} }
  if(best<=0){*nx=s->en[bi][0];*nz=s->en[bi][1];return best;}
  double bd=1e18,bx=0,bz=0;
  for(int i=0;i<s->np;i++){ const double*a=s->p[i],*b=s->p[(i+1)%s->np]; double ex=b[0]-a[0],ez=b[1]-a[1],px=x-a[0],pz=z-a[1];
    double u=(px*ex+pz*ez)/(ex*ex+ez*ez); if(u<0)u=0; if(u>1)u=1; double dx=px-u*ex,dz=pz-u*ez,d=dx*dx+dz*dz; if(d<bd){bd=d;bx=dx;bz=dz;} }
  bd=sqrt(bd); if(bd<1e-12){*nx=s->en[bi][0];*nz=s->en[bi][1];return 0;} *nx=bx/bd;*nz=bz/bd; return bd; }
static double shapedist(const Shape*s,const double q[3],double n[3]){
  double nx,nz,d2=polydist(s,q[0],q[2],&nx,&nz); double yc=.5*(s->y0+s->y1),hy=.5*(s->y1-s->y0),dy=q[1]-yc,sy=dy>=0?1:-1,dd=fabs(dy)-hy;
  if(d2<=0&&dd<=0){ if(dd>d2){n[0]=0;n[1]=sy;n[2]=0;return dd-s->rnd;} n[0]=nx;n[1]=0;n[2]=nz; return d2-s->rnd; }
  double a=d2>0?d2:0,b=dd>0?dd:0,l=sqrt(a*a+b*b); if(l<1e-12){n[0]=0;n[1]=sy;n[2]=0;return -s->rnd;} n[0]=a*nx/l;n[1]=b*sy/l;n[2]=a*nz/l; return l-s->rnd; }

/* prm: 0 gravity,1 areal density,2 rc (half thickness),3 stretch stiffness N/m,4 shear N/m,5 bending N*m,6 air drag normal N s/m3,7 damping 1/s,
   8 mu table,9 mu robot,10 mu self,11 self distance,12 pad stiffness N/m per cell,13 table stiffness,14 sleep speed,15 iterations of stretch, 16 finger clearance over the table, 17 contact iterations, 18 compression of the cloth below a pressed finger, 19 closing force limit N */
int cloth_run(int nx,int ny,const double*X0,const double*rest,const double*prm,int nframe,int nsub,int npose,double dtf,int nbody,const double*poses,
              const int*isfinger,int nshape,const int*sbody,const int*snp,const double*sgeom,double*out,double*liftout,double*fout,double*stat){
  int N=nx*ny; double dt=dtf/nsub,g=prm[0],rc=prm[2],D=prm[11]; double*x=malloc(N*24),*xp=malloc(N*24),*v=calloc(N*3,8),*w=malloc(N*8),*m=malloc(N*8),*A=malloc(N*8),*xl=malloc(N*24);
  Shape*S=calloc(nshape,sizeof(Shape));
  for(int s=0;s<nshape;s++){ S[s].body=sbody[s];S[s].np=snp[s]; const double*q=sgeom+s*(2*MAXPOLY+3); for(int i=0;i<snp[s];i++){S[s].p[i][0]=q[2*i];S[s].p[i][1]=q[2*i+1];} S[s].y0=q[2*MAXPOLY];S[s].y1=q[2*MAXPOLY+1];S[s].rnd=q[2*MAXPOLY+2];
    double ar=0; for(int i=0;i<snp[s];i++){double*a=S[s].p[i],*b=S[s].p[(i+1)%snp[s]];ar+=a[0]*b[1]-a[1]*b[0];} if(ar<0) for(int i=0;i<snp[s]/2;i++){int j=snp[s]-1-i;double t0=S[s].p[i][0],t1=S[s].p[i][1];S[s].p[i][0]=S[s].p[j][0];S[s].p[i][1]=S[s].p[j][1];S[s].p[j][0]=t0;S[s].p[j][1]=t1;}
    for(int i=0;i<snp[s];i++){double*a=S[s].p[i],*b=S[s].p[(i+1)%snp[s]];double ex=b[0]-a[0],ez=b[1]-a[1],l=sqrt(ex*ex+ez*ez);S[s].en[i][0]=ez/l;S[s].en[i][1]=-ex/l;S[s].eo[i]=(ez*a[0]-ex*a[1])/l;} }
  memcpy(x,X0,N*24); memset(A,0,N*8);
#define ID(i,j) ((j)*nx+(i))
  for(int j=0;j<ny-1;j++)for(int i=0;i<nx-1;i++){ int q[4]={ID(i,j),ID(i+1,j),ID(i+1,j+1),ID(i,j+1)}; double ar=0; for(int k=0;k<4;k++){const double*a=rest+3*q[k],*b=rest+3*q[(k+1)%4];ar+=.5*(a[0]*b[1]-a[1]*b[0]);} ar=fabs(ar)/4; for(int k=0;k<4;k++)A[q[k]]+=ar; }
  double Am=0; for(int i=0;i<N;i++)Am+=A[i]; Am/=N; for(int i=0;i<N;i++){ double a=A[i]; if(a<.5*Am)a=.5*Am; m[i]=a*prm[1]; w[i]=1/m[i]; }
  /* constraints */
  int ne=0,nb=0; int*E=malloc(4*N*2*sizeof(int)),*B=malloc(2*N*3*sizeof(int)); double*L=malloc(4*N*8),*Ea=malloc(4*N*8),*Ba=malloc(2*N*8),*Bw=malloc(4*N*8),*Bk=malloc(2*N*8);
#define RL(a,b) sqrt(pow(rest[3*(a)]-rest[3*(b)],2)+pow(rest[3*(a)+1]-rest[3*(b)+1],2)+pow(rest[3*(a)+2]-rest[3*(b)+2],2))
#define ADDE(a,b,k) {int a_=a,b_=b;E[2*ne]=a_;E[2*ne+1]=b_;L[ne]=RL(a_,b_);Ea[ne]=1./(k)/(dt*dt);ne++;}
  for(int j=0;j<ny;j++)for(int i=0;i<nx;i++){ if(i+1<nx)ADDE(ID(i,j),ID(i+1,j),prm[3]); if(j+1<ny)ADDE(ID(i,j),ID(i,j+1),prm[3]); if(i+1<nx&&j+1<ny){ADDE(ID(i,j),ID(i+1,j+1),prm[4]);ADDE(ID(i+1,j),ID(i,j+1),prm[4]);} }
  for(int j=0;j<ny;j++)for(int i=0;i<nx;i++){ if(i+2<nx){B[3*nb]=ID(i,j);B[3*nb+1]=ID(i+1,j);B[3*nb+2]=ID(i+2,j);double l0=RL(ID(i,j),ID(i+1,j)),l1=RL(ID(i+1,j),ID(i+2,j)),h=.5*(l0+l1);Bw[2*nb]=l1/h;Bw[2*nb+1]=l0/h;Ba[nb]=h*h/prm[5]/(dt*dt);nb++;} if(j+2<ny){B[3*nb]=ID(i,j);B[3*nb+1]=ID(i,j+1);B[3*nb+2]=ID(i,j+2);double l0=RL(ID(i,j),ID(i,j+1)),l1=RL(ID(i,j+1),ID(i,j+2)),h=.5*(l0+l1);Bw[2*nb]=l1/h;Bw[2*nb+1]=l0/h;Ba[nb]=h*h/prm[5]/(dt*dt);nb++;} }
  /* natural curvature: the waves of the start shape are its stress free shape */
  { double ex=rest[3]-rest[0],ey=rest[4]-rest[1],fx=rest[3*nx]-rest[0],fy=rest[3*nx+1]-rest[1],sg=ex*fy-ey*fx>0?1:-1; for(int q=0;q<nb;q++)Bk[q]=sg*(Bw[2*q]*rest[3*B[3*q]+2]-2*rest[3*B[3*q+1]+2]+Bw[2*q+1]*rest[3*B[3*q+2]+2]); }
  /* the same constraints stored by rows: vertical edges, two diagonals, vertical bends (rows of the grid); horizontal edges and bends (columns) */
  double*Q=calloc(40*(size_t)N,8); 
#define QA(k) (Q+(k)*(size_t)N)
  double*wT=QA(0),*Lv=QA(1),*Ld1=QA(2),*Ld2=QA(3),*LhT=QA(4),*gv0=QA(5),*gv1=QA(6),*kv=QA(7),*sv=QA(8),*gh0=QA(9),*gh1=QA(10),*kh=QA(11),*sh_=QA(12),*sx=QA(13),*tx_=QA(16),*sn=QA(19),*tn=QA(22),*tmp=QA(25),*vv=QA(26),*xs=QA(29); double cm=2*prm[15];
  transp(w,wT,nx,ny);
  { for(int j=0;j<ny;j++)for(int i=0;i<nx;i++){ int q=ID(i,j); if(j+1<ny)Lv[q]=RL(q,q+nx); if(i+1<nx&&j+1<ny){Ld1[q]=RL(q,q+nx+1);Ld2[q]=RL(q+1,q+nx);} if(i+1<nx)LhT[i*ny+j]=RL(q,q+1); }
    for(int q=0;q<nb;q++){ int a=B[3*q],b=B[3*q+1],c=B[3*q+2]; double g0=Bw[2*q],g1=Bw[2*q+1],s1=1/(g0*g0*w[a]+4*w[b]+g1*g1*w[c]+Ba[q]*cm); if(b-a==nx){gv0[a]=g0;gv1[a]=g1;kv[a]=Bk[q];sv[a]=s1;} else {int t=(a%nx)*ny+a/nx;gh0[t]=g0;gh1[t]=g1;kh[t]=Bk[q];sh_[t]=s1;} } }
  double eS=1/prm[3]/(dt*dt)*cm,eH=1/prm[4]/(dt*dt)*cm;
  /* neighbour list for self contact */
  int capp=N*40,npair=0; int*PR=malloc(capp*2*sizeof(int)),*PO=malloc(capp*2*sizeof(int)),*ps0=malloc((N+1)*sizeof(int)); signed char*PS=calloc(capp,1),*PSO=calloc(capp,1); double*nrm=calloc(N*3,8); double margin=.006; int*cellst=NULL,*cellid=malloc(N*sizeof(int)),*order=malloc(N*sizeof(int)); int csz=0; int need=1;
  Pose*P=malloc(nbody*sizeof(Pose)),*Pl=malloc(nbody*sizeof(Pose)); double*lift=calloc(nbody,8),*botp=calloc(nbody,8),*pf=calloc(nbody,8),*yo=calloc(nbody,8); for(int b=0;b<nbody;b++)botp[b]=1; int havelast=0; int*mark=calloc(N,sizeof(int)),*actn=malloc(N*sizeof(int)),stamp=0,nact=0; double*tl0=malloc(N*8),*tlt=malloc(N*16); Samp*CS=malloc(MAXS*sizeof(Samp)); int lastnc=0; int nsteps=0,nsleep=0;
  double hm=0; for(int q=0;q<ne;q++)if(E[2*q+1]-E[2*q]==1||E[2*q+1]-E[2*q]==nx)hm=L[q]>hm?L[q]:hm; double RL2=.5625*hm*hm,RS2=RL2+D*D; /* lateral reach .75 cell */
  memcpy(out,x,N*24); double dmp=exp(-prm[7]*dt);
  double*ofs=calloc(2*nbody,8),*hp=calloc(2*nbody,8); int*hset=calloc(nbody,sizeof(int));
  for(int f=1;f<nframe;f++){
    for(int s=0;s<nsub;s++){
      double tp=((f-1)+(s+1.)/nsub)*npose; int k=(int)tp; int kmax=(nframe-1)*npose; if(k>=kmax)k=kmax-1; double u=tp-k;
      for(int b=0;b<nbody;b++){ const double*a=poses+12*(k*nbody+b),*c=poses+12*((k+1)*nbody+b); for(int q=0;q<9;q++)P[b].R[q]=(1-u)*a[q]+u*c[q]; for(int q=0;q<3;q++)P[b].t[q]=(1-u)*a[9+q]+u*c[9+q]; lift[b]=0; }
      /* soft fingers: a finger pushed towards the table bends back until its lowest point rests on what is below it: on the cloth if the finger
         came down on the cloth (compressing it by prm[18]), else on the bare table.  A finger that rests on the table meets the cloth edge from the side. */
      for(int b=0;b<nbody;b++) if(isfinger[b]){ Pose*T=P+b; double lo=1e9; for(int q=0;q<nshape;q++)if(S[q].body==b)for(int i=0;i<S[q].np;i++)for(int e=0;e<2;e++){double y=e?S[q].y1:S[q].y0; double z=T->R[6]*S[q].p[i][0]+T->R[7]*y+T->R[8]*S[q].p[i][1]+T->t[2]-S[q].rnd; if(z<lo)lo=z;}
        double lt_=prm[16]-lo,lc=2*rc-prm[18]-lo; if(lt_<0)lt_=0; if(lc<0)lc=0; double l=lt_; int on=0;
        if(lc>lt_&&botp[b]>rc-1e-4){ /* is there cloth on the table below the finger? */
          for(int q=0;q<nshape&&!on;q++)if(S[q].body==b){ double cx=0,cy=0; for(int i=0;i<S[q].np;i++){double y=.5*(S[q].y0+S[q].y1);cx+=T->R[0]*S[q].p[i][0]+T->R[1]*y+T->R[2]*S[q].p[i][1];cy+=T->R[3]*S[q].p[i][0]+T->R[4]*y+T->R[5]*S[q].p[i][1];} cx=cx/S[q].np+T->t[0];cy=cy/S[q].np+T->t[1];
            for(int j=0;j<ny-1&&!on;j++)for(int i=0;i<nx-1&&!on;i++){ int n0=ID(i,j); const double*p0=x+3*n0; if(p0[2]>4*rc||fabs(p0[0]-cx)>.06||fabs(p0[1]-cy)>.06)continue; const double*p1=p0+3,*p2=x+3*(n0+nx+1),*p3=x+3*(n0+nx);
              for(int e=0;e<NS*NS;e++){ double u1=((e%NS)+.5)/NS,u2=((e/NS)+.5)/NS,p[3]; for(int c=0;c<3;c++)p[c]=(1-u1)*(1-u2)*p0[c]+u1*(1-u2)*p1[c]+u1*u2*p2[c]+(1-u1)*u2*p3[c]; if(p[2]>2.5*rc)continue; double d[3]={p[0]-T->t[0],p[1]-T->t[1],p[2]-T->t[2]-lc},lq[3],nl[3]; for(int c=0;c<3;c++)lq[c]=T->R[c]*d[0]+T->R[3+c]*d[1]+T->R[6+c]*d[2]; if(shapedist(S+q,lq,nl)<rc-.3*prm[18]){on=1;break;} } } } }
        if(on)l=lc; else if(lo+l<botp[b]-.2*dt&&lc>0){ l=botp[b]-.2*dt-lo; if(l>lc)l=lc; if(l<lt_)l=lt_; }
        lift[b]=l; botp[b]=lo+l; }
      for(int b=0;b<nbody;b++)P[b].t[2]+=lift[b];
      /* the fingers are long and soft sideways: while a finger of a hand is pressed on the table its tip sticks there (static friction) and the arm moves on,
         until the fingers are bent by prm[20] or the last one comes off the table; in the air they spring back.  The two fingers of a hand bend together,
         the closing motion of the gripper is not affected. */
      for(int b=0;b<nbody-1;b++) if(isfinger[b]==1){ const Pose*Hd=P+b-1; double h2[2],*o1=ofs+2*b; for(int e=0;e<2;e++)h2[e]=Hd->R[3*e]*.245+Hd->R[3*e+2]*.164+Hd->t[e];
        if((lift[b]>0||lift[b+1]>0)&&hset[b]){ for(int e=0;e<2;e++)o1[e]-=h2[e]-hp[2*b+e]; double l=sqrt(o1[0]*o1[0]+o1[1]*o1[1]); if(l>prm[20]){o1[0]*=prm[20]/l;o1[1]*=prm[20]/l;} }
        else { double q=exp(-dt/.05); o1[0]*=q; o1[1]*=q; }
        hset[b]=1; for(int e=0;e<2;e++){hp[2*b+e]=h2[e];o1[2+e]=o1[e];P[b].t[e]+=o1[e];P[b+1].t[e]+=o1[e];} }
      /* force limited gripper: a finger gives way along its closing axis while its pad force is above prm[19], and returns to the commanded opening below it */
      for(int b=0;b<nbody;b++)if(isfinger[b]){ double F=0,sg=isfinger[b]==1?1:-1; for(int z0=0;z0<lastnc;z0++)for(int c=0;c<CS[z0].ns;c++)if(CS[z0].ln[c]>0&&S[CS[z0].sh[c]].body==b)F+=CS[z0].ln[c]*fabs(CS[z0].ny[c]); F/=dt*dt; pf[b]+=.1*(F-pf[b]);
        double vy=.004*(pf[b]-prm[19]); if(vy>.15)vy=.15; if(vy<-.15)vy=-.15; yo[b]+=vy*dt; if(yo[b]<0)yo[b]=0; if(yo[b]>.015)yo[b]=.015; for(int c=0;c<3;c++)P[b].t[c]+=sg*yo[b]*P[b].R[3*c+1]; }
      if(!havelast){memcpy(Pl,P,nbody*sizeof(Pose));havelast=1;}
      /* active shapes: bounding box against the cloth */
      double lo[3]={1e9,1e9,1e9},hi[3]={-1e9,-1e9,-1e9},vm=0; for(int i=0;i<N;i++){for(int c=0;c<3;c++){double q=x[3*i+c];if(q<lo[c])lo[c]=q;if(q>hi[c])hi[c]=q;} double q=v[3*i]*v[3*i]+v[3*i+1]*v[3*i+1]+v[3*i+2]*v[3*i+2]; if(q>vm)vm=q;} vm=sqrt(vm);
      int act[64],na=0; double alo[64][3],ahi[64][3];
      for(int q=0;q<nshape&&na<64;q++){ Pose*T=P+S[q].body; double l[3]={1e9,1e9,1e9},h[3]={-1e9,-1e9,-1e9}; for(int i=0;i<S[q].np;i++)for(int e=0;e<2;e++){double y=e?S[q].y1:S[q].y0; for(int c=0;c<3;c++){double z=T->R[3*c]*S[q].p[i][0]+T->R[3*c+1]*y+T->R[3*c+2]*S[q].p[i][1]+T->t[c]; if(z<l[c])l[c]=z;if(z>h[c])h[c]=z;}} double mg=S[q].rnd+rc+.004; int ov=1; for(int c=0;c<3;c++){l[c]-=mg;h[c]+=mg; if(l[c]>hi[c]+.004||h[c]<lo[c]-.004)ov=0;} if(ov){memcpy(alo[na],l,24);memcpy(ahi[na],h,24);act[na++]=q;} }
      if(!na&&vm<prm[14]){ nsleep++; lastnc=0; memset(v,0,N*24); memcpy(Pl,P,nbody*sizeof(Pose)); continue; }
      nsteps++;
      /* air drag along the surface normal, gravity, damping, free motion */
      { double cd=prm[6]/prm[1]*dt; cd=cd/(1+cd); for(int i=0;i<N;i++)for(int c=0;c<3;c++){xs[c*N+i]=x[3*i+c];vv[c*N+i]=v[3*i+c];}
        for(int j=0;j<ny;j++){ int r=j*nx,d=(j>0?j-1:j)*nx,t=(j<ny-1?j+1:j)*nx; double*X=xs,*Y=xs+N,*Z=xs+2*N; 
          drag_row(nx-2,X+r,Y+r,Z+r,X+r+2,Y+r+2,Z+r+2,X+d+1,Y+d+1,Z+d+1,X+t+1,Y+t+1,Z+t+1,vv+r+1,vv+N+r+1,vv+2*N+r+1,sn+r+1,sn+N+r+1,sn+2*N+r+1,g*dt,cd,dmp);
          for(int e=0;e<2;e++){ int i=e?nx-1:0,l=e?nx-2:0,q=e?nx-1:1; drag_row(1,X+r+l,Y+r+l,Z+r+l,X+r+q,Y+r+q,Z+r+q,X+d+i,Y+d+i,Z+d+i,X+t+i,Y+t+i,Z+t+i,vv+r+i,vv+N+r+i,vv+2*N+r+i,sn+r+i,sn+N+r+i,sn+2*N+r+i,g*dt,cd,dmp); } }
        for(int i=0;i<N;i++)for(int c=0;c<3;c++){ nrm[3*i+c]=sn[c*N+i]; xp[3*i+c]=x[3*i+c]; sx[c*N+i]=x[3*i+c]+vv[c*N+i]*dt; } }
      /* inner forces: symmetric sweep (forward, then the exact reverse order) so that the step cannot gain energy */
      { double*X=sx,*Y=sx+N,*Z=sx+2*N,*TX=tx_,*TY=tx_+N,*TZ=tx_+2*N; int nit=(int)prm[15]; for(int c=0;c<3;c++)transp(sn+c*N,tn+c*N,nx,ny);
#define VROW(j) edge_row(nx,X+(j)*nx,Y+(j)*nx,Z+(j)*nx,X+((j)+1)*nx,Y+((j)+1)*nx,Z+((j)+1)*nx,Lv+(j)*nx,w+(j)*nx,w+((j)+1)*nx,eS)
#define D1ROW(j) edge_row(nx-1,X+(j)*nx,Y+(j)*nx,Z+(j)*nx,X+((j)+1)*nx+1,Y+((j)+1)*nx+1,Z+((j)+1)*nx+1,Ld1+(j)*nx,w+(j)*nx,w+((j)+1)*nx+1,eH)
#define D2ROW(j) edge_row(nx-1,X+(j)*nx+1,Y+(j)*nx+1,Z+(j)*nx+1,X+((j)+1)*nx,Y+((j)+1)*nx,Z+((j)+1)*nx,Ld2+(j)*nx,w+(j)*nx+1,w+((j)+1)*nx,eH)
#define BVROW(j) for(int c=0;c<3;c++)bend_row(nx,sx+c*N+(j)*nx,sx+c*N+((j)+1)*nx,sx+c*N+((j)+2)*nx,sn+c*N+((j)+1)*nx,gv0+(j)*nx,gv1+(j)*nx,kv+(j)*nx,sv+(j)*nx,w+(j)*nx,w+((j)+1)*nx,w+((j)+2)*nx)
#define HROW(i) edge_row(ny,TX+(i)*ny,TY+(i)*ny,TZ+(i)*ny,TX+((i)+1)*ny,TY+((i)+1)*ny,TZ+((i)+1)*ny,LhT+(i)*ny,wT+(i)*ny,wT+((i)+1)*ny,eS)
#define BHROW(i) for(int c=0;c<3;c++)bend_row(ny,tx_+c*N+(i)*ny,tx_+c*N+((i)+1)*ny,tx_+c*N+((i)+2)*ny,tn+c*N+((i)+1)*ny,gh0+(i)*ny,gh1+(i)*ny,kh+(i)*ny,sh_+(i)*ny,wT+(i)*ny,wT+((i)+1)*ny,wT+((i)+2)*ny)
        for(int it=0;it<nit;it++){
          for(int j=0;j<ny-2;j++)BVROW(j); for(int j=0;j<ny-1;j++)D1ROW(j); for(int j=0;j<ny-1;j++)D2ROW(j); for(int j=0;j<ny-1;j++)VROW(j);
          for(int c=0;c<3;c++)transp(sx+c*N,tx_+c*N,nx,ny);
          for(int i=0;i<nx-2;i++)BHROW(i); for(int i=0;i<nx-1;i++)HROW(i); for(int i=nx-2;i>=0;i--)HROW(i); for(int i=nx-3;i>=0;i--)BHROW(i);
          for(int c=0;c<3;c++)transp(tx_+c*N,sx+c*N,ny,nx);
          for(int j=ny-2;j>=0;j--)VROW(j); for(int j=ny-2;j>=0;j--)D2ROW(j); for(int j=ny-2;j>=0;j--)D1ROW(j); for(int j=ny-3;j>=0;j--)BVROW(j); }
        for(int i=0;i<N;i++)for(int c=0;c<3;c++)x[3*i+c]=sx[c*N+i]; }
      /* self contact */
      if(!need){ double mx=0; for(int i=0;i<N;i++){double a=x[3*i]-xl[3*i],b=x[3*i+1]-xl[3*i+1],c=x[3*i+2]-xl[3*i+2],q=a*a+b*b+c*c;if(q>mx)mx=q;} if(mx>.25*margin*margin)need=1; }
      if(need){ need=0; memcpy(xl,x,N*24); double cs=sqrt(RS2)+margin; double l0=1e9,l1=1e9,h0=-1e9,h1=-1e9; for(int i=0;i<N;i++){double a=x[3*i],b=x[3*i+1];if(a<l0)l0=a;if(a>h0)h0=a;if(b<l1)l1=b;if(b>h1)h1=b;} int gx=(int)((h0-l0)/cs)+1,gy=(int)((h1-l1)/cs)+1; if(gx>2000||gy>2000||!(gx>0))return -1; if((gx*gy+2)>csz){csz=gx*gy+2;cellst=realloc(cellst,csz*sizeof(int));} memset(cellst,0,(gx*gy+2)*sizeof(int));
        for(int i=0;i<N;i++){cellid[i]=(int)((x[3*i+1]-l1)/cs)*gx+(int)((x[3*i]-l0)/cs);cellst[cellid[i]+1]++;} for(int i=0;i<gx*gy;i++)cellst[i+1]+=cellst[i]; int*cu=malloc((gx*gy+1)*sizeof(int));memcpy(cu,cellst,(gx*gy+1)*sizeof(int)); for(int i=0;i<N;i++)order[cu[cellid[i]]++]=i; free(cu);
        int np0=npair; memcpy(PO,PR,np0*2*sizeof(int)); memcpy(PSO,PS,np0*sizeof(signed char)); memset(ps0,0,(N+1)*sizeof(int)); for(int q=0;q<np0;q++)ps0[PO[2*q]+1]++; for(int i=0;i<N;i++)ps0[i+1]+=ps0[i];
        npair=0; double R2=cs*cs; for(int i=0;i<N;i++){ int cx=cellid[i]%gx,cy=cellid[i]/gx; for(int yy=cy>0?cy-1:0;yy<=cy+1&&yy<gy;yy++)for(int xx=cx>0?cx-1:0;xx<=cx+1&&xx<gx;xx++)for(int q=cellst[yy*gx+xx];q<cellst[yy*gx+xx+1];q++){ int j=order[q]; if(j<=i)continue; int di=abs(i%nx-j%nx),dj=abs(i/nx-j/nx); if(di<=1&&dj<=1)continue; double a=x[3*i]-x[3*j],b=x[3*i+1]-x[3*j+1],c=x[3*i+2]-x[3*j+2]; if(a*a+b*b+c*c<R2&&npair<capp){PR[2*npair]=i;PR[2*npair+1]=j;PS[npair]=0;for(int o=ps0[i];o<ps0[i+1];o++)if(PO[2*o+1]==j){PS[npair]=PSO[o];break;}npair++;} } }  if(npair>7*N)return -2; /* the cloth has collapsed into a heap: numerical failure */ }
      /* two layers push each other apart along the cloth normal until they are one thickness D apart; the side is remembered, so layers cannot swap */
      for(int q=0;q<npair;q++){ int a=PR[2*q],b=PR[2*q+1]; double*p=x+3*a,*r=x+3*b; double d[3]={p[0]-r[0],p[1]-r[1],p[2]-r[2]},l2=d[0]*d[0]+d[1]*d[1]+d[2]*d[2]; if(l2>RS2){ if(PS[q]!=0&&l2>4*RS2)PS[q]=0; continue; }
        const double*na_=nrm+3*a,*nb_=nrm+3*b; double dt_=na_[0]*nb_[0]+na_[1]*nb_[1]+na_[2]*nb_[2],n[3],pen;
        if(fabs(dt_)>.4){ double sg=dt_>0?1:-1,nl=0; for(int c=0;c<3;c++){n[c]=na_[c]+sg*nb_[c];nl+=n[c]*n[c];} nl=1/sqrt(nl); double dn=0; for(int c=0;c<3;c++){n[c]*=nl;dn+=n[c]*d[c];}
          double lat=l2-dn*dn; if(lat>RL2)continue; if(PS[q]==0)PS[q]=dn>=0?1:-1; if(PS[q]<0){for(int c=0;c<3;c++)n[c]=-n[c];dn=-dn;} pen=D-dn; if(pen<=0)continue; if(pen>D)pen=D; pen*=.5; }
        else { if(l2>=D*D||l2<1e-16)continue; double l=sqrt(l2); pen=.5*(D-l); for(int c=0;c<3;c++)n[c]=d[c]/l; }
        double ws=w[a]+w[b],rel[3],rn=0; for(int c=0;c<3;c++){rel[c]=(p[c]-xp[3*a+c])-(r[c]-xp[3*b+c]);rn+=rel[c]*n[c];} double tl=0; for(int c=0;c<3;c++){rel[c]-=rn*n[c];tl+=rel[c]*rel[c];} tl=sqrt(tl); double fr=tl>1e-14?prm[10]*pen/tl:0; if(fr>1)fr=1;
        for(int c=0;c<3;c++){double q2=(pen*n[c]-fr*rel[c])/ws; p[c]+=w[a]*q2; r[c]-=w[b]*q2;} }
      /* contact.  Robot: the cloth surface is sampled inside every cell (NS x NS points); each point carries a compliant normal force and Coulomb
         friction that act on the 4 nodes of the cell.  Table: the same law on the nodes.  All contacts near the robot are solved together. */
      int ncs=0; stamp++; nact=0;
      if(na){ double l[3]={1e9,1e9,1e9},h[3]={-1e9,-1e9,-1e9}; for(int q=0;q<na;q++)for(int c=0;c<3;c++){if(alo[q][c]<l[c])l[c]=alo[q][c];if(ahi[q][c]>h[c])h[c]=ahi[q][c];}
        for(int j=0;j<ny-1;j++)for(int i=0;i<nx-1;i++){ int n0=ID(i,j); const double*p0=x+3*n0; double rr=.02; if(p0[0]<l[0]-rr||p0[0]>h[0]+rr||p0[1]<l[1]-rr||p0[1]>h[1]+rr||p0[2]<l[2]-rr||p0[2]>h[2]+rr)continue;
          int nd[4]={n0,n0+1,n0+nx+1,n0+nx}; double ql[3]={1e9,1e9,1e9},qh[3]={-1e9,-1e9,-1e9}; for(int k2=0;k2<4;k2++)for(int c=0;c<3;c++){double z=x[3*nd[k2]+c];if(z<ql[c])ql[c]=z;if(z>qh[c])qh[c]=z;}
          int sl[16],ns=0; for(int q=0;q<na&&ns<16;q++)if(qh[0]>alo[q][0]&&ql[0]<ahi[q][0]&&qh[1]>alo[q][1]&&ql[1]<ahi[q][1]&&qh[2]>alo[q][2]&&ql[2]<ahi[q][2])sl[ns++]=q; if(!ns)continue;
          { double pc[3],r2=0; for(int c=0;c<3;c++)pc[c]=.25*(x[3*nd[0]+c]+x[3*nd[1]+c]+x[3*nd[2]+c]+x[3*nd[3]+c]); for(int k2=0;k2<4;k2++){double d2=0;for(int c=0;c<3;c++){double z=x[3*nd[k2]+c]-pc[c];d2+=z*z;} if(d2>r2)r2=d2;} double lim=.7*sqrt(r2)+rc+.0012; int m2=0;
            for(int q1=0;q1<ns;q1++){ int q=sl[q1]; Shape*hh=S+act[q]; Pose*T=P+hh->body; double d[3]={pc[0]-T->t[0],pc[1]-T->t[1],pc[2]-T->t[2]},lq[3],nl[3]; for(int c=0;c<3;c++)lq[c]=T->R[c]*d[0]+T->R[3+c]*d[1]+T->R[6+c]*d[2]; if(shapedist(hh,lq,nl)<lim)sl[m2++]=q; } ns=m2; if(!ns)continue; }
          for(int e=0;e<NS*NS;e++){ double u1=((e%NS)+.5)/NS,u2=((e/NS)+.5)/NS; double bw[4]={(1-u1)*(1-u2),u1*(1-u2),u1*u2,(1-u1)*u2}; double p[3]={0,0,0}; for(int k2=0;k2<4;k2++)for(int c=0;c<3;c++)p[c]+=bw[k2]*x[3*nd[k2]+c];
            Samp*Z=NULL; for(int q1=0;q1<ns;q1++){ int q=sl[q1]; if(p[0]<alo[q][0]||p[0]>ahi[q][0]||p[1]<alo[q][1]||p[1]>ahi[q][1]||p[2]<alo[q][2]||p[2]>ahi[q][2])continue; Shape*hh=S+act[q]; Pose*T=P+hh->body; double d[3]={p[0]-T->t[0],p[1]-T->t[1],p[2]-T->t[2]},lq[3],nl[3]; for(int c=0;c<3;c++)lq[c]=T->R[c]*d[0]+T->R[3+c]*d[1]+T->R[6+c]*d[2];
              double ds=shapedist(hh,lq,nl); if(ds>rc+.0012)continue; if(!Z){ if(ncs>=MAXS)break; Z=CS+ncs++; Z->ns=0; Z->w=0; for(int k2=0;k2<4;k2++){Z->n[k2]=nd[k2];Z->b[k2]=bw[k2];Z->w+=bw[k2]*bw[k2]*w[nd[k2]]; if(mark[nd[k2]]!=stamp){mark[nd[k2]]=stamp;actn[nact]=nd[k2];tl0[nact]=0;tlt[2*nact]=tlt[2*nact+1]=0;nact++;}} for(int c=0;c<3;c++){Z->xp[c]=0;for(int k2=0;k2<4;k2++)Z->xp[c]+=bw[k2]*xp[3*nd[k2]+c];} }
              if(Z->ns<6){int c=Z->ns++; Pose*Q2=Pl+hh->body; Z->sh[c]=act[q]; Z->ln[c]=0; Z->ny[c]=nl[1]; Z->lt[c][0]=Z->lt[c][1]=Z->lt[c][2]=0; double np_=0; for(int e2=0;e2<3;e2++){double n_=T->R[3*e2]*nl[0]+T->R[3*e2+1]*nl[1]+T->R[3*e2+2]*nl[2]; Z->n3[c][e2]=n_; np_+=n_*p[e2]; Z->sd[c][e2]=p[e2]-(Q2->R[3*e2]*lq[0]+Q2->R[3*e2+1]*lq[1]+Q2->R[3*e2+2]*lq[2]+Q2->t[e2]);} Z->c0[c]=rc-ds+np_;} } } } }
      double at=1/prm[13]/(dt*dt),as=NS*NS/prm[12]/(dt*dt); int nci=ncs?(int)prm[17]:0;
      /* Cloth squeezed between a finger and the table: both contacts want to hold it.  The converged answer of the two Coulomb laws is that it sticks to
         the surface with the larger friction, so that contact gets the last passes (tangential part only, still limited by mu times its normal force). */
      int nlast=(ncs&&prm[9]>prm[8])?3:0;
      for(int it=0;it<nci+nlast;it++){ int fin=it>=nci;
        for(int z0=0;z0<ncs;z0++){ Samp*Z=CS+((it&1)?ncs-1-z0:z0); double W=Z->w; double p[3]; for(int c=0;c<3;c++)p[c]=Z->b[0]*x[3*Z->n[0]+c]+Z->b[1]*x[3*Z->n[1]+c]+Z->b[2]*x[3*Z->n[2]+c]+Z->b[3]*x[3*Z->n[3]+c]; double im[3]={0,0,0};
          for(int c=0;c<Z->ns;c++){ const double*n=Z->n3[c]; double pen=Z->c0[c]-(n[0]*p[0]+n[1]*p[1]+n[2]*p[2]);
            double dl=fin?0:(pen-as*Z->ln[c])/(W+as); if(Z->ln[c]+dl<0)dl=-Z->ln[c]; if(dl==0&&Z->ln[c]==0)continue; Z->ln[c]+=dl; for(int e=0;e<3;e++){im[e]+=dl*n[e];p[e]+=W*dl*n[e];}
            double rel[3],rn=0,nt[3],l=0; for(int e=0;e<3;e++){ rel[e]=p[e]-Z->xp[e]-Z->sd[c][e]; rn+=rel[e]*n[e]; }
            for(int e=0;e<3;e++)nt[e]=Z->lt[c][e]-(rel[e]-rn*n[e])/W; rn=nt[0]*n[0]+nt[1]*n[1]+nt[2]*n[2]; for(int e=0;e<3;e++){nt[e]-=rn*n[e];l+=nt[e]*nt[e];} l=sqrt(l); double lim=prm[9]*Z->ln[c],sc=l>lim?(l>0?lim/l:0):1; for(int e=0;e<3;e++){double q2=nt[e]*sc,dd=q2-Z->lt[c][e];Z->lt[c][e]=q2;im[e]+=dd;p[e]+=W*dd;} }
          for(int k2=0;k2<4;k2++){double g2=Z->b[k2]*w[Z->n[k2]]; for(int e=0;e<3;e++)x[3*Z->n[k2]+e]+=g2*im[e];} }
        if(!fin)for(int q=0;q<nact;q++){ int i=actn[q]; double*p=x+3*i,*o=xp+3*i,W=w[i]; double dl=(rc-p[2]-at*tl0[q])/(W+at); if(tl0[q]+dl<0)dl=-tl0[q]; if(dl==0&&tl0[q]==0)continue; tl0[q]+=dl; p[2]+=W*dl; double a=tlt[2*q]-(p[0]-o[0])/W,b2=tlt[2*q+1]-(p[1]-o[1])/W,l=sqrt(a*a+b2*b2),lim=prm[8]*tl0[q],sc=l>lim?(l>0?lim/l:0):1; a*=sc;b2*=sc; p[0]+=W*(a-tlt[2*q]);p[1]+=W*(b2-tlt[2*q+1]);tlt[2*q]=a;tlt[2*q+1]=b2; } }
      for(int i=0;i<N;i++) if(mark[i]!=stamp||!nci){ double*p=x+3*i,*o=xp+3*i; if(p[2]<rc){ double pen=rc-p[2]; p[2]=rc; double tx=p[0]-o[0],ty=p[1]-o[1],tl=sqrt(tx*tx+ty*ty),lim=prm[8]*pen; if(tl<=lim){p[0]=o[0];p[1]=o[1];}else{double s2=lim/tl;p[0]-=s2*tx;p[1]-=s2*ty;} } }
      lastnc=ncs; for(int i=0;i<3*N;i++)v[i]=(x[i]-xp[i])/dt;
      memcpy(Pl,P,nbody*sizeof(Pose));
    }
    memcpy(out+(size_t)f*N*3,x,N*24); if(liftout)for(int b=0;b<nbody;b++){double*lo_=liftout+4*((size_t)f*nbody+b);lo_[0]=lift[b];lo_[1]=yo[b];lo_[2]=ofs[2*b];lo_[3]=ofs[2*b+1];} if(fout){double*fo=fout+(size_t)f*nbody*2; for(int b=0;b<2*nbody;b++)fo[b]=0; if(lastnc)for(int z0=0;z0<lastnc;z0++)for(int c=0;c<CS[z0].ns;c++)if(CS[z0].ln[c]>0){int b=S[CS[z0].sh[c]].body;fo[2*b]+=CS[z0].ln[c]/(dt*dt);fo[2*b+1]+=1;}}
  }
  if(stat){stat[0]=nsteps;stat[1]=nsleep;stat[2]=npair;}
  free(x);free(xp);free(v);free(w);free(m);free(A);free(xl);free(S);free(E);free(B);free(L);free(Ea);free(Ba);free(Bw);free(Bk);free(PR);free(PO);free(ps0);free(PS);free(PSO);free(nrm);free(Q);free(cellst);free(cellid);free(order);free(P);free(Pl);free(lift);free(botp);free(pf);free(yo);free(mark);free(actn);free(tl0);free(tlt);free(CS);free(ofs);free(hp);free(hset); return 0; }

/* rasterizer: pv = per vertex (px,py,1/depth); nearest triangle wins; writes id, inverse depth and perspective correct barycentrics */
void raster(int W,int H,const float*pv,int nt,const int*tri,int id0,float*zb,int*idb,float*bc){
  for(int t=0;t<nt;t++){ const float*a=pv+3*tri[3*t],*b=pv+3*tri[3*t+1],*c=pv+3*tri[3*t+2]; if(a[2]<=0||b[2]<=0||c[2]<=0)continue;
    float x0=fminf(a[0],fminf(b[0],c[0])),x1=fmaxf(a[0],fmaxf(b[0],c[0])),y0=fminf(a[1],fminf(b[1],c[1])),y1=fmaxf(a[1],fmaxf(b[1],c[1])); if(x1<0||y1<0||x0>W-1||y0>H-1)continue;
    int ix0=x0<0?0:(int)ceilf(x0),ix1=x1>W-1?W-1:(int)floorf(x1),iy0=y0<0?0:(int)ceilf(y0),iy1=y1>H-1?H-1:(int)floorf(y1);
    float ar=(b[0]-a[0])*(c[1]-a[1])-(c[0]-a[0])*(b[1]-a[1]); if(fabsf(ar)<1e-9f)continue; float ia=1/ar;
    for(int y=iy0;y<=iy1;y++)for(int x=ix0;x<=ix1;x++){ float u=((b[0]-x)*(c[1]-y)-(c[0]-x)*(b[1]-y))*ia,v=((c[0]-x)*(a[1]-y)-(a[0]-x)*(c[1]-y))*ia,w=1-u-v; if(u<-1e-5f||v<-1e-5f||w<-1e-5f)continue;
      float iz=u*a[2]+v*b[2]+w*c[2]; int p=y*W+x; if(iz>zb[p]){zb[p]=iz;idb[p]=id0+t; if(bc){bc[2*p]=u*a[2]/iz;bc[2*p+1]=v*b[2]/iz;}} } } }

/* colours: 2x2 samples per output pixel; vertex colours vc (times the texture where the vertex has uv >= 0) over the background bg */
void resolve(int W,int H,const int*tri,const int*idb,const float*bc,const float*vc,const float*uv,const float*tex,int tw,int th,const float*bg,float*out){
  for(int y=0;y<H;y++)for(int x=0;x<W;x++){ float s[3]={0,0,0}; int p=y*W+x;
    for(int k=0;k<4;k++){ int q=(2*y+(k>>1))*2*W+2*x+(k&1),t=idb[q]; if(t<0){for(int c=0;c<3;c++)s[c]+=bg[3*p+c];continue;}
      const int*v=tri+3*t; float a=bc[2*q],b=bc[2*q+1],g=1-a-b,col[3]; for(int c=0;c<3;c++)col[c]=a*vc[3*v[0]+c]+b*vc[3*v[1]+c]+g*vc[3*v[2]+c];
      if(uv[2*v[0]]>=0){ float u=a*uv[2*v[0]]+b*uv[2*v[1]]+g*uv[2*v[2]],w=a*uv[2*v[0]+1]+b*uv[2*v[1]+1]+g*uv[2*v[2]+1]; u=u<0?0:u>tw-1.001f?tw-1.001f:u; w=w<0?0:w>th-1.001f?th-1.001f:w;
        int i=(int)u,j=(int)w; float fu=u-i,fw=w-j; const float*T=tex+3*(j*tw+i),*B=T+3*tw; for(int c=0;c<3;c++)col[c]*=(1-fw)*((1-fu)*T[c]+fu*T[c+3])+fw*((1-fu)*B[c]+fu*B[c+3]); }
      for(int c=0;c<3;c++)s[c]+=col[c]>255?255:col[c]; }
    for(int c=0;c<3;c++)out[3*p+c]=.25f*s[c]; } }
