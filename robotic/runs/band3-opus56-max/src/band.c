/* Elastic ribbon engine + z-buffer rasteriser.  No library calls: builds with
   gcc -O3 -march=x86-64-v3 -ffast-math -fno-math-errno -ffreestanding -fno-builtin-memset -nostdlib -shared -fPIC band.c -o band.so
   Ribbon = M lines of N mass points (closed loop).  Forces: stretch / cross / shear springs, bending along the loop, gravity,
   air drag, and per point penalty contact with Coulomb stick-slip friction against every shape.  Symplectic Euler.
   The only inputs that change in time are the poses of the robot bodies; they reach the ribbon through contact alone. */
#define SQ __builtin_sqrt
#define FA __builtin_fabs
#define PAD 4
#define MAXN 260
#define MAXM 6
#define ST (MAXN+2*PAD)
#define MAXS 40
typedef double D;
static D X[3][MAXM][ST],V[3][MAXM][ST],F[3][MAXM][ST],L0[4][MAXM][ST],KS[4][MAXM][ST],K0[MAXM][ST],K1[MAXM][ST],MI[MAXM][ST],MG[MAXM][ST],RC[MAXM][ST],BK[MAXM][ST];
static D AN[MAXS][MAXM][MAXN][3]; static unsigned char AC[MAXS][MAXM][MAXN];
static inline int wrap(int i,int N){return i<0?i+N:(i>=N?i-N:i);}
static void pad(D (*a)[ST],int M,int N){for(int l=0;l<M;l++)for(int k=0;k<PAD;k++){a[l][k]=a[l][N+k];a[l][N+PAD+k]=a[l][PAD+k];}}
static void fold(D (*a)[ST],int M,int N){for(int l=0;l<M;l++)for(int k=0;k<PAD;k++){a[l][N+k]+=a[l][k];a[l][PAD+k]+=a[l][N+PAD+k];}}
/* spring family: (l,i)-(l+dl,i+di) */
static void springs(int fam,int dl,int di,int M,int N,D cd){
  for(int l=0;l+dl<M;l++){
    D *restrict x0=X[0][l]+PAD,*restrict y0=X[1][l]+PAD,*restrict z0=X[2][l]+PAD,*x1=X[0][l+dl]+PAD+di,*y1=X[1][l+dl]+PAD+di,*z1=X[2][l+dl]+PAD+di;
    D *u0=V[0][l]+PAD,*v0=V[1][l]+PAD,*w0=V[2][l]+PAD,*u1=V[0][l+dl]+PAD+di,*v1=V[1][l+dl]+PAD+di,*w1=V[2][l+dl]+PAD+di,*r=L0[fam][l]+PAD,*k=KS[fam][l]+PAD;
    D gx[ST],gy[ST],gz[ST];
    for(int i=0;i<N;i++){
      D dx=x1[i]-x0[i],dy=y1[i]-y0[i],dz=z1[i]-z0[i],d=SQ(dx*dx+dy*dy+dz*dz)+1e-12,q=1./d;
      D dv=((u1[i]-u0[i])*dx+(v1[i]-v0[i])*dy+(w1[i]-w0[i])*dz)*q, f=(k[i]*(d-r[i])+cd*dv)*q; gx[i]=f*dx;gy[i]=f*dy;gz[i]=f*dz;}
    D *a=F[0][l]+PAD,*b=F[1][l]+PAD,*c=F[2][l]+PAD; for(int i=0;i<N;i++){a[i]+=gx[i];b[i]+=gy[i];c[i]+=gz[i];}
    a=F[0][l+dl]+PAD+di;b=F[1][l+dl]+PAD+di;c=F[2][l+dl]+PAD+di; for(int i=0;i<N;i++){a[i]-=gx[i];b[i]-=gy[i];c[i]-=gz[i];}
  }}
/* bending along the loop: b = x[i-1]-2x[i]+x[i+1], rest value k0 along the current ribbon normal and k1 along its width */
static void bend(int M,int N,D cb){
  for(int l=0;l<M;l++){
    int lo=l>0?l-1:0,hi=l<M-1?l+1:M-1; D gx[ST],gy[ST],gz[ST];
    D *x=X[0][l]+PAD,*y=X[1][l]+PAD,*z=X[2][l]+PAD,*xl=X[0][lo]+PAD,*yl=X[1][lo]+PAD,*zl=X[2][lo]+PAD,*xh=X[0][hi]+PAD,*yh=X[1][hi]+PAD,*zh=X[2][hi]+PAD;
    D *u=V[0][l]+PAD,*v=V[1][l]+PAD,*w=V[2][l]+PAD,*k0=K0[l]+PAD,*k1=K1[l]+PAD,*kb=BK[l]+PAD;
    for(int i=0;i<N;i++){
      D bx=x[i-1]-2*x[i]+x[i+1],by=y[i-1]-2*y[i]+y[i+1],bz=z[i-1]-2*z[i]+z[i+1];
      D tx=x[i+1]-x[i-1],ty=y[i+1]-y[i-1],tz=z[i+1]-z[i-1],wx=xh[i]-xl[i],wy=yh[i]-yl[i],wz=zh[i]-zl[i];
      D nx=ty*wz-tz*wy,ny=tz*wx-tx*wz,nz=tx*wy-ty*wx,q=k0[i]/(SQ(nx*nx+ny*ny+nz*nz)+1e-15),e=k1[i]/(SQ(wx*wx+wy*wy+wz*wz)+1e-15);
      gx[i]=kb[i]*(bx-q*nx-e*wx)+cb*(u[i-1]-2*u[i]+u[i+1]);gy[i]=kb[i]*(by-q*ny-e*wy)+cb*(v[i-1]-2*v[i]+v[i+1]);gz[i]=kb[i]*(bz-q*nz-e*wz)+cb*(w[i-1]-2*w[i]+w[i+1]);}
    D *a=F[0][l]+PAD,*b=F[1][l]+PAD,*c=F[2][l]+PAD;
    for(int i=0;i<N;i++){a[i]+=2*gx[i];b[i]+=2*gy[i];c[i]+=2*gz[i];}
    for(int i=0;i<N;i++){a[i-1]-=gx[i];b[i-1]-=gy[i];c[i-1]-=gz[i];}
    for(int i=0;i<N;i++){a[i+1]-=gx[i];b[i+1]-=gy[i];c[i+1]-=gz[i];}
  }}
static void cross_bend(int M,int N,D k){ for(int l=1;l<M-1;l++)for(int c=0;c<3;c++){D*a=X[c][l-1]+PAD,*b=X[c][l]+PAD,*d=X[c][l+1]+PAD,*fa=F[c][l-1]+PAD,*fb=F[c][l]+PAD,*fd=F[c][l+1]+PAD;
  for(int i=0;i<N;i++){D g=k*(a[i]-2*b[i]+d[i]);fb[i]+=2*g;fa[i]-=g;fd[i]-=g;}}}
/* torsion: change of the width vector from station to station along the ribbon normal, rest value t0 */
static D T0[ST],KT[ST];
static void twist(int M,int N,D ct){ int h=M-1; D g[ST][3];
  for(int i=0;i<N;i++){int j=PAD+i; D w[3],d[3],t[3],n[3],r[3];
    for(int c=0;c<3;c++){w[c]=X[c][h][j]-X[c][0][j]+X[c][h][j+1]-X[c][0][j+1]; d[c]=X[c][h][j+1]-X[c][0][j+1]-X[c][h][j]+X[c][0][j]; r[c]=V[c][h][j+1]-V[c][0][j+1]-V[c][h][j]+V[c][0][j]; t[c]=X[c][h][j+1]+X[c][0][j+1]-X[c][h][j]-X[c][0][j];}
    n[0]=t[1]*w[2]-t[2]*w[1];n[1]=t[2]*w[0]-t[0]*w[2];n[2]=t[0]*w[1]-t[1]*w[0]; D q=1./(SQ(n[0]*n[0]+n[1]*n[1]+n[2]*n[2])+1e-15); for(int c=0;c<3;c++)n[c]*=q;
    D f=KT[i]*(d[0]*n[0]+d[1]*n[1]+d[2]*n[2]-T0[i])+ct*(r[0]*n[0]+r[1]*n[1]+r[2]*n[2]); for(int c=0;c<3;c++)g[i][c]=f*n[c];}
  for(int i=0;i<N;i++){int j=PAD+i;for(int c=0;c<3;c++){F[c][h][j+1]-=g[i][c];F[c][0][j+1]+=g[i][c];F[c][h][j]+=g[i][c];F[c][0][j]-=g[i][c];}}}
/* signed distance and outward normal in the frame of the shape's body.  type 0 plane(n,d) 1 cylinder along x (x0,y0,z0,h,R) 2 convex hull: planes, first 4 numbers are a bounding sphere */
static D sdf(int type,const D*s,int np,const D*p,D rmax,D*n){
  if(type==0){n[0]=s[0];n[1]=s[1];n[2]=s[2];return s[0]*p[0]+s[1]*p[1]+s[2]*p[2]-s[3];}
  if(type==1){D dy=p[1]-s[1],dz=p[2]-s[2],dx=p[0]-s[0],sx=dx<0?-1:1,q=dx*sx-s[3]; if(q>rmax)return 1; D r2=dy*dy+dz*dz; if(r2>(s[4]+rmax)*(s[4]+rmax))return 1; D r=SQ(r2)+1e-12,a=r-s[4];
    if(q<=0||a<=0){ if(q>a){n[0]=sx;n[1]=n[2]=0;return q;} n[0]=0;n[1]=dy/r;n[2]=dz/r;return a;}
    D d=SQ(q*q+a*a);n[0]=sx*q/d;n[1]=a/d*dy/r;n[2]=a/d*dz/r;return d;}
  D cx=p[0]-s[0],cy=p[1]-s[1],cz=p[2]-s[2]; if(cx*cx+cy*cy+cz*cz>(s[3]+rmax)*(s[3]+rmax))return 1;
  D best=-1e9;int bi=0; for(int k=0;k<np;k++){const D*q=s+4+4*k;D d=q[0]*p[0]+q[1]*p[1]+q[2]*p[2]-q[3]; if(d>best){best=d;bi=k;if(d>rmax)return d;}}
  n[0]=s[4+4*bi];n[1]=s[5+4*bi];n[2]=s[6+4*bi];return best;}
/* par: 0 dt 1 cd(spring damping) 2 cb 3 g 4 drag 5 kcross_bend 6 kn_static 7 ct factor 8 cn factor 9 kt ratio 10 twist damping 11 sleep speed
   12 stiffness of the jaw drive (0 = rigid) 13 mass 14 damping 15 force limit 16 body of the moving jaw 17 body whose x axis is the closing direction
   The drive of the moving jaw is a servo: around the recorded pose it pushes the jaw closed with a limited force (13..15) until the band or
   the other jaw (jstop = free travel) stops it; a larger contact force pushes it open (jd = opening against the recorded pose, jv = its speed). */
int simulate(int N,int M,const D*par,const D*x,const D*l0,const D*ks,const D*k0,const D*k1,const D*bk,const D*t0,const D*kt,const D*mi,const D*mg,const D*rc,
  int ns,const int*stype,const int*sbody,const int*snp,const D*sdat,int sstride,const D*smu,const D*skn,
  int nb,int nk,const D*pose,const D*jstop,D tk,int sub,int keyout,D*out,D*diag){
  if(N>MAXN||M>MAXM||ns>MAXS)return -1;
  D dt=tk/sub; int no=0;
  for(int l=0;l<M;l++)for(int i=0;i<N;i++){int q=l*N+i;for(int c=0;c<3;c++){X[c][l][PAD+i]=x[3*q+c];V[c][l][PAD+i]=0;}
    for(int f=0;f<4;f++){L0[f][l][PAD+i]=l0[(f*M+l)*N+i];KS[f][l][PAD+i]=ks[(f*M+l)*N+i];}
    K0[l][PAD+i]=k0[q];K1[l][PAD+i]=k1[q];BK[l][PAD+i]=bk[q];MI[l][PAD+i]=1./mi[q];MG[l][PAD+i]=mg[q];RC[l][PAD+i]=rc[q];for(int s=0;s<ns;s++)AC[s][l][i]=0;}
  for(int i=0;i<N;i++){T0[i]=t0[i];KT[i]=kt[i];} D rcm=0;for(int q=0;q<N*M;q++)if(rc[q]>rcm)rcm=rc[q];
  for(int q=0;q<3*N*M;q++)out[q]=x[q]; no=1; for(int s=0;s<ns;s++)diag[s]=0;
  int calm=0; D jd=0,jv=0; const int jb=par[12]>0?(int)par[16]:-1,jr=(int)par[17];
  for(int k=0;k<nk-1;k++){
    const D*P0=pose+(long)k*nb*12,*P1=P0+nb*12;
    /* sleeping: nothing is integrated while the ribbon has been at rest for 0.15 s and no body is within 15 mm of its bounding box */
    D vm=0,l3[3]={1e9,1e9,1e9},h3[3]={-1e9,-1e9,-1e9}; int near=0;
    for(int c=0;c<3;c++)for(int l=0;l<M;l++)for(int i=0;i<N;i++){D q=X[c][l][PAD+i],v=FA(V[c][l][PAD+i]);vm=v>vm?v:vm;l3[c]=q<l3[c]?q:l3[c];h3[c]=q>h3[c]?q:h3[c];}
    calm=(k>0&&vm<par[11])?calm+1:0;
    for(int s=0;s<ns;s++)if(sbody[s]>=0){int b=sbody[s],o=0;const D*sd=sdat+s*sstride;for(int c=0;c<3;c++){D q=P1[b*12+4*c]*sd[0]+P1[b*12+4*c+1]*sd[1]+P1[b*12+4*c+2]*sd[2]+P1[b*12+4*c+3];if(q+sd[3]+.015<l3[c]||q-sd[3]-.015>h3[c])o=1;}if(!o)near=1;}
    if(calm>=15&&!near)for(int c=0;c<3;c++)for(int l=0;l<M;l++)for(int i=0;i<N;i++)V[c][l][PAD+i]=0;
    for(int it=0;it<((calm>=15&&!near)?0:sub);it++){
      D a=(it+.5)/sub;
      for(int c=0;c<3;c++){pad(X[c],M,N);pad(V[c],M,N);for(int l=0;l<M;l++)for(int i=0;i<N+2*PAD;i++)F[c][l][i]=0;}
      springs(0,0,1,M,N,par[1]);springs(1,1,0,M,N,par[1]);springs(2,1,1,M,N,par[1]);
      springs(3,1,-1,M,N,par[1]); bend(M,N,par[2]); cross_bend(M,N,par[5]); twist(M,N,par[10]);
      for(int c=0;c<3;c++)fold(F[c],M,N);
      /* bounding box of the ribbon for a broad phase */
      D lo[3]={1e9,1e9,1e9},hi[3]={-1e9,-1e9,-1e9}; for(int c=0;c<3;c++)for(int l=0;l<M;l++)for(int i=0;i<N;i++){D q=X[c][l][PAD+i];lo[c]=q<lo[c]?q:lo[c];hi[c]=q>hi[c]?q:hi[c];}
      D ex[3]={0,0,0},FJ=0; if(jb>=0)for(int c=0;c<3;c++){D p=P0[jr*12+4*c],q=P1[jr*12+4*c];ex[c]=p+a*(q-p);}
      for(int s=0;s<ns;s++){
        int b=sbody[s];const D*sd=sdat+s*sstride;D T[12]={0},TV[12]={0};int skip=0;
        if(b>=0){for(int c=0;c<12;c++){D p=P0[b*12+c],q=P1[b*12+c];T[c]=p+a*(q-p);TV[c]=(q-p)/tk;}
          if(b==jb)for(int c=0;c<3;c++){T[4*c+3]+=jd*ex[c];TV[4*c+3]+=jv*ex[c];}
          for(int c=0;c<3;c++){D q=T[4*c]*sd[0]+T[4*c+1]*sd[1]+T[4*c+2]*sd[2]+T[4*c+3]; if(q+sd[3]+rcm<lo[c]||q-sd[3]-rcm>hi[c])skip=1;}}
        else if(stype[s]==1){ if(sd[0]+sd[3]+rcm<lo[0]||sd[0]-sd[3]-rcm>hi[0]||sd[1]+sd[4]+rcm<lo[1]||sd[1]-sd[4]-rcm>hi[1]||sd[2]+sd[4]+rcm<lo[2]||sd[2]-sd[4]-rcm>hi[2])skip=1;}
        if(skip){for(int l=0;l<M;l++)for(int i=0;i<N;i++)AC[s][l][i]=0;continue;}
        D mu=smu[s],kn=skn[s],kt=kn*par[9];
        for(int l=0;l<M;l++)for(int i=0;i<N;i++){
          D p[3]={X[0][l][PAD+i],X[1][l][PAD+i],X[2][l][PAD+i]},q[3],n[3]={0,0,0},vr[3]={V[0][l][PAD+i],V[1][l][PAD+i],V[2][l][PAD+i]};
          if(b>=0){D e[3]={p[0]-T[3],p[1]-T[7],p[2]-T[11]};for(int c=0;c<3;c++)q[c]=T[c]*e[0]+T[4+c]*e[1]+T[8+c]*e[2];}else{q[0]=p[0];q[1]=p[1];q[2]=p[2];}
          D r=RC[l][PAD+i],d=sdf(stype[s],sd,snp[s],q,r,n);
          if(d>=r){AC[s][l][i]=0;continue;}
          if(b>=0){D m[3]={n[0],n[1],n[2]};for(int c=0;c<3;c++){n[c]=T[4*c]*m[0]+T[4*c+1]*m[1]+T[4*c+2]*m[2];vr[c]-=TV[4*c]*q[0]+TV[4*c+1]*q[1]+TV[4*c+2]*q[2]+TV[4*c+3];}}
          D ms=1./MI[l][PAD+i],cn=2*par[8]*SQ(kn*ms),ct=2*par[7]*SQ(kt*ms+1e-20),vn=vr[0]*n[0]+vr[1]*n[1]+vr[2]*n[2],fn=kn*(r-d)-cn*vn; if(fn<0)fn=0;
          D*A=AN[s][l][i]; if(!AC[s][l][i]){A[0]=q[0];A[1]=q[1];A[2]=q[2];AC[s][l][i]=1;}
          D e[3]={q[0]-A[0],q[1]-A[1],q[2]-A[2]},w[3]; if(b>=0)for(int c=0;c<3;c++)w[c]=T[4*c]*e[0]+T[4*c+1]*e[1]+T[4*c+2]*e[2];else{w[0]=e[0];w[1]=e[1];w[2]=e[2];}
          D wn=w[0]*n[0]+w[1]*n[1]+w[2]*n[2],f[3],mg2=0; for(int c=0;c<3;c++){w[c]-=wn*n[c];f[c]=-kt*w[c]-ct*(vr[c]-vn*n[c]);mg2+=f[c]*f[c];}
          D lim=mu*fn; if(mg2>lim*lim){D g=lim/(SQ(mg2)+1e-20);D h[3];for(int c=0;c<3;c++){f[c]*=g;h[c]=-f[c]/(kt+1e-20);} /* slide: drag the anchor */
            if(b>=0)for(int c=0;c<3;c++)A[c]=q[c]-(T[c]*h[0]+T[4+c]*h[1]+T[8+c]*h[2]);else for(int c=0;c<3;c++)A[c]=q[c]-h[c];}
          for(int c=0;c<3;c++)F[c][l][PAD+i]+=fn*n[c]+f[c];
          if(b==jb)for(int c=0;c<3;c++)FJ-=(fn*n[c]+f[c])*ex[c];
          if(fn>diag[s])diag[s]=fn;
        }}
      if(jb>=0){jv+=dt*(FJ-par[15]-par[12]*jd-par[14]*jv)/par[13];jd+=dt*jv;D js=-(jstop[k]+a*(jstop[k+1]-jstop[k]));if(jd<js){jd=js;if(jv<0)jv=0;}}
      D dr=1./(1+par[4]*dt);
      for(int c=0;c<3;c++)for(int l=0;l<M;l++){D gg=c==2?-par[3]*dt:0;D*xx=X[c][l]+PAD,*vv=V[c][l]+PAD,*ff=F[c][l]+PAD,*im=MI[l]+PAD,*gm=MG[l]+PAD;
        for(int i=0;i<N;i++){vv[i]=(vv[i]+dt*ff[i]*im[i]+gg*gm[i]*im[i])*dr;xx[i]+=dt*vv[i];}}
    }
    if((k+1)%keyout==0){D*o=out+(long)no*3*N*M;for(int l=0;l<M;l++)for(int i=0;i<N;i++)for(int c=0;c<3;c++){D q=X[c][l][PAD+i];if(!(q<10&&q>-10))return -2;o[3*(l*N+i)+c]=q;}no++;}
  }
  return no;}
/* z-buffer: P (nv,3) = u,v,depth; per vertex colour (nv,3) or 0; id per triangle.  pixel centre = integer coordinate */
void raster(int W,int H,const D*P,int nt,const int*tri,const int*id,const float*col,float*zb,int*ib,float*cb){
  for(int t=0;t<nt;t++){const D*a=P+3*tri[3*t],*b=P+3*tri[3*t+1],*c=P+3*tri[3*t+2]; if(a[2]<=.02||b[2]<=.02||c[2]<=.02)continue;
    D A=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]); if(FA(A)<1e-9)continue; D iA=1./A;
    D x0=a[0]<b[0]?a[0]:b[0],x1=a[0]>b[0]?a[0]:b[0],y0=a[1]<b[1]?a[1]:b[1],y1=a[1]>b[1]?a[1]:b[1]; if(c[0]<x0)x0=c[0];if(c[0]>x1)x1=c[0];if(c[1]<y0)y0=c[1];if(c[1]>y1)y1=c[1];
    if(x1<0||y1<0||x0>W-1||y0>H-1)continue; int X0=x0<0?0:(int)x0,X1=x1>W-1?W-1:(int)x1+1,Y0=y0<0?0:(int)y0,Y1=y1>H-1?H-1:(int)y1+1; if(X1>W-1)X1=W-1;if(Y1>H-1)Y1=H-1;
    D ia=1./a[2],ibb=1./b[2],ic=1./c[2];
    for(int y=Y0;y<=Y1;y++)for(int x=X0;x<=X1;x++){
      D wb=((x-a[0])*(c[1]-a[1])-(y-a[1])*(c[0]-a[0]))*iA,wc=((b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]))*iA,wa=1-wb-wc; if(wa<-1e-9||wb<-1e-9||wc<-1e-9)continue;
      float z=(float)(1./(wa*ia+wb*ibb+wc*ic)); int o=y*W+x; if(z<zb[o]){zb[o]=z;ib[o]=id[t]; if(col){const float*ca=col+3*tri[3*t],*cc=col+3*tri[3*t+1],*cd=col+3*tri[3*t+2];
        for(int k=0;k<3;k++)cb[3*o+k]=(float)(z*(wa*ia*ca[k]+wb*ibb*cc[k]+wc*ic*cd[k]));}}}}}
