// Elastic band as a ribbon of N x M point masses, explicit time stepping with real forces only:
//   stretch / shear / width springs, bending with a rest curvature, gravity, air and inner damping,
//   penalty contact (normal spring + damper) and Coulomb friction (stick spring anchored in the touched body, capped at mu*Fn).
// Bodies: floor, wall, three capped pillars (fixed) and convex pieces of the gripper (moved by the joint log).
// There is no attachment of any kind between band and gripper.
#include <math.h>
#include <string.h>
#include <stdlib.h>
#define NB 24           /* max contact bodies per node: 0 floor, 1 wall, 2..4 shaft, 5..7 cap, 8.. gripper pieces */
typedef double D;
static inline D dot(const D*a,const D*b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
typedef struct{D *an;char*on;D kn,kt,cn,ct;}Con;
// p: point, v: velocity of point, n: outward normal, pen>0 depth, pb/Rb: body pose (p=Rb*q+pb), vb: body velocity at p
static void touch(Con*C,int k,const D*p,const D*v,const D*n,D pen,const D*Rb,const D*pb,const D*vb,D mu,D*f){
  D rv[3]={v[0]-vb[0],v[1]-vb[1],v[2]-vb[2]},vn=dot(rv,n),fn=C->kn*pen-C->cn*vn; if(fn<0)fn=0;
  D*a=C->an+3*k,w[3];
  D q[3]={p[0]-pb[0],p[1]-pb[1],p[2]-pb[2]};
  if(!C->on[k]){C->on[k]=1;for(int i=0;i<3;i++)a[i]=Rb[i]*q[0]+Rb[3+i]*q[1]+Rb[6+i]*q[2];}
  for(int i=0;i<3;i++)w[i]=q[i]-(Rb[3*i]*a[0]+Rb[3*i+1]*a[1]+Rb[3*i+2]*a[2]);
  D wn=dot(w,n);D t[3];for(int i=0;i<3;i++){w[i]-=wn*n[i];t[i]=-C->kt*w[i]-C->ct*(rv[i]-vn*n[i]);}
  D T=sqrt(dot(t,t)),m=mu*fn;
  if(T>m){D s=m/(T+1e-15);for(int i=0;i<3;i++)t[i]*=s;
    D W=sqrt(dot(w,w)),wm=m/C->kt; if(W>wm){D g=wm/W,y[3];for(int i=0;i<3;i++)y[i]=q[i]-w[i]*g;for(int i=0;i<3;i++)a[i]=Rb[i]*y[0]+Rb[3+i]*y[1]+Rb[6+i]*y[2];}}
  for(int i=0;i<3;i++)f[i]+=fn*n[i]+t[i];
}
// The state is kept as rows: q[c][j][i], i=-1..N (one halo node on each side closes the ring), so the force loops run over i.
#define RESTRICT __restrict__
typedef struct{D*c[3];}V3;
static void spring(int N,V3 a,V3 b,V3 va,V3 vb,const D*RESTRICT l0,const D*RESTRICT k,D cd,V3 fa,V3 fb,D*RESTRICT tx,D*RESTRICT ty,D*RESTRICT tz){
  const D*RESTRICT ax=a.c[0],*RESTRICT ay=a.c[1],*RESTRICT az=a.c[2],*RESTRICT bx=b.c[0],*RESTRICT by=b.c[1],*RESTRICT bz=b.c[2];
  const D*RESTRICT ux=va.c[0],*RESTRICT uy=va.c[1],*RESTRICT uz=va.c[2],*RESTRICT wx=vb.c[0],*RESTRICT wy=vb.c[1],*RESTRICT wz=vb.c[2];
  for(int i=0;i<N;i++){D dx=bx[i]-ax[i],dy=by[i]-ay[i],dz=bz[i]-az[i],l=sqrt(dx*dx+dy*dy+dz*dz)+1e-12,g=1/l;
    D vr=(dx*(wx[i]-ux[i])+dy*(wy[i]-uy[i])+dz*(wz[i]-uz[i]))*g,F=(k[i]*(l-l0[i])+cd*vr)*g;tx[i]=F*dx;ty[i]=F*dy;tz[i]=F*dz;}
  D*t[3]={tx,ty,tz};
  for(int c=0;c<3;c++){D*RESTRICT f=fa.c[c],*RESTRICT y=t[c];for(int i=0;i<N;i++)f[i]+=y[i];f=fb.c[c];for(int i=0;i<N;i++)f[i]-=y[i];}
}
static inline V3 sh(V3 a,int o){V3 r={{a.c[0]+o,a.c[1]+o,a.c[2]+o}};return r;}
static void bend(int N,V3 x,V3 lo,V3 hi,V3 v,const D*RESTRICT kb,const D*RESTRICT k0,const D*RESTRICT k1,const D*RESTRICT k2,const D*RESTRICT kf,D*RESTRICT r0,D*RESTRICT r1,D*RESTRICT r2,D rl,D cb,V3 f,D*RESTRICT tx,D*RESTRICT ty,D*RESTRICT tz){
  const D*RESTRICT X=x.c[0],*RESTRICT Y=x.c[1],*RESTRICT Z=x.c[2],*RESTRICT lx=lo.c[0],*RESTRICT ly=lo.c[1],*RESTRICT lz=lo.c[2],*RESTRICT hx=hi.c[0],*RESTRICT hy=hi.c[1],*RESTRICT hz=hi.c[2];
  const D*RESTRICT vx=v.c[0],*RESTRICT vy=v.c[1],*RESTRICT vz=v.c[2];
  for(int i=0;i<N;i++){
    D wx=hx[i]-lx[i],wy=hy[i]-ly[i],wz=hz[i]-lz[i],gx=X[i+1]-X[i-1],gy=Y[i+1]-Y[i-1],gz=Z[i+1]-Z[i-1];
    D nx=gy*wz-gz*wy,ny=gz*wx-gx*wz,nz=gx*wy-gy*wx,q=1/(sqrt(nx*nx+ny*ny+nz*nz)+1e-12),p=1/(sqrt(gx*gx+gy*gy+gz*gz)+1e-12);
    nx*=q;ny*=q;nz*=q;gx*=p;gy*=p;gz*=p;D ux=ny*gz-nz*gy,uy=nz*gx-nx*gz,uz=nx*gy-ny*gx;
    D ax=X[i-1]-2*X[i]+X[i+1],ay=Y[i-1]-2*Y[i]+Y[i+1],az=Z[i-1]-2*Z[i]+Z[i+1];
    D c0=ax*gx+ay*gy+az*gz,c1=ax*nx+ay*ny+az*nz,c2=ax*ux+ay*uy+az*uz;
    D e0=kb[i]*(c0-k0[i])+kf[i]*(c0-r0[i]),e1=kb[i]*(c1-k1[i])+kf[i]*(c1-r1[i]),e2=kb[i]*(c2-k2[i])+kf[i]*(c2-r2[i]);
    r0[i]+=rl*(c0-r0[i]);r1[i]+=rl*(c1-r1[i]);r2[i]+=rl*(c2-r2[i]);   // Maxwell branch: its rest shape creeps to the present shape
    tx[i]=e0*gx+e1*nx+e2*ux+cb*(vx[i-1]-2*vx[i]+vx[i+1]);
    ty[i]=e0*gy+e1*ny+e2*uy+cb*(vy[i-1]-2*vy[i]+vy[i+1]);
    tz[i]=e0*gz+e1*nz+e2*uz+cb*(vz[i-1]-2*vz[i]+vz[i+1]);}
  D*t[3]={tx,ty,tz};
  for(int c=0;c<3;c++){D*RESTRICT F=f.c[c],*RESTRICT y=t[c];for(int i=0;i<N;i++)F[i-1]-=y[i];for(int i=0;i<N;i++)F[i]+=2*y[i];for(int i=0;i<N;i++)F[i+1]-=y[i];}
}
// relative turn of two neighbouring cross lines (out-of-plane part): torsion
static void twist(int N,V3 a,V3 b,V3 va,V3 vb,const D*RESTRICT kt,const D*RESTRICT t0,const D*RESTRICT kf,D*RESTRICT r,D rl,D ct,V3 fa,V3 fb,D*RESTRICT tx,D*RESTRICT ty,D*RESTRICT tz){
  const D*RESTRICT ax=a.c[0],*RESTRICT ay=a.c[1],*RESTRICT az=a.c[2],*RESTRICT bx=b.c[0],*RESTRICT by=b.c[1],*RESTRICT bz=b.c[2];
  const D*RESTRICT ux=va.c[0],*RESTRICT uy=va.c[1],*RESTRICT uz=va.c[2],*RESTRICT wx=vb.c[0],*RESTRICT wy=vb.c[1],*RESTRICT wz=vb.c[2];
  for(int i=0;i<N;i++){
    D ex=ax[i+1]+bx[i+1]-ax[i]-bx[i],ey=ay[i+1]+by[i+1]-ay[i]-by[i],ez=az[i+1]+bz[i+1]-az[i]-bz[i];
    D px=bx[i]-ax[i],py=by[i]-ay[i],pz=bz[i]-az[i],qx=bx[i+1]-ax[i+1],qy=by[i+1]-ay[i+1],qz=bz[i+1]-az[i+1],sx=px+qx,sy=py+qy,sz=pz+qz;
    D nx=ey*sz-ez*sy,ny=ez*sx-ex*sz,nz=ex*sy-ey*sx,g=1/(sqrt(nx*nx+ny*ny+nz*nz)+1e-15);nx*=g;ny*=g;nz*=g;
    D vt=nx*(wx[i+1]-ux[i+1]-wx[i]+ux[i])+ny*(wy[i+1]-uy[i+1]-wy[i]+uy[i])+nz*(wz[i+1]-uz[i+1]-wz[i]+uz[i]);
    D tw=(qx-px)*nx+(qy-py)*ny+(qz-pz)*nz,F=kt[i]*(tw-t0[i])+kf[i]*(tw-r[i])+ct*vt;r[i]+=rl*(tw-r[i]);tx[i]=F*nx;ty[i]=F*ny;tz[i]=F*nz;}
  D*t[3]={tx,ty,tz};
  for(int c=0;c<3;c++){D*RESTRICT A=fa.c[c],*RESTRICT B=fb.c[c],*RESTRICT y=t[c];for(int i=0;i<N;i++){B[i]+=y[i];A[i]-=y[i];}for(int i=0;i<N;i++){B[i+1]-=y[i];A[i+1]+=y[i];}}
}
// par: 0 mass per node,1 k_long(EA per row, N),2 k_width,3 k_shear,4 B per row,5 inner damping,6 air drag,7 kn,8 kt,9 cn,10 mu floor,11 mu pillar,12 mu gripper,13 half thickness,14 g,15 zfloor,16 xwall,17 rs,18 rc,19 xa,20 xb,21 mu wall, 22 ct, 23 twist stiffness GJ per cell row,
//   24 B of the relaxing branch per row, 25 its relaxation time, 26 its GJ, 27 rest shape factor rho (K0,T0 are already scaled by it)
// T0: rest twist (N*(M-1))
// L0: rest length along (N*M), W0: width (N*(M-1)), S0: diagonals (N*(M-1)*2), K0: rest bend vector x[i-1]-2x[i]+x[i+1] in the local (tangent, normal, width) frame (N*M*3)
// poly: npoly pieces, body[i] in {0 hand,1 jaw}, planes off[i]..off[i+1] (nx,ny,nz,d)
// mot: per tick (nt) pose of hand and jaw: 2*(9+3); ticks of length tick (s); sub steps per tick; out every 'every' ticks
int band_run(int N,int M,D*x,D*v,const D*L0,const D*W0,const D*S0,const D*K0,const D*T0,const D*par,const D*pil,int npoly,const int*body,const int*off,const D*pl,const D*cen,int nt,const D*mot,D tick,int sub,int every,D*out,D*info){
  int n=N*M,S=N+2;Con C;C.an=calloc(3*n*NB,sizeof(D));C.on=calloc(n*NB,1);C.kn=par[7];C.kt=par[8];C.cn=par[9];C.ct=par[22];
  D I[9]={1,0,0,0,1,0,0,0,1},O[3]={0,0,0},m=par[0],dt=tick/sub,h=par[13],cd=par[5];int no=0;
  D*mem=calloc((size_t)(9*M+22*M+8)*S,sizeof(D)),*mp=mem;
  #define NEW (mp+=S,mp-S+1)
  V3 q[8],w[8],fo[8];D*l0[8],*kl[8],*w0[8],*kw[8],*s0[8],*s1[8],*ks[8],*kb[8],*k0[8],*k1[8],*k2[8],*t0[8],*ktw[8],*bf[8],*r0[8],*r1[8],*r2[8],*tf[8],*rt[8],*tx=NEW,*ty=NEW,*tz=NEW;
  for(int j=0;j<M;j++){for(int c=0;c<3;c++){q[j].c[c]=NEW;w[j].c[c]=NEW;fo[j].c[c]=NEW;}
    l0[j]=NEW;kl[j]=NEW;w0[j]=NEW;kw[j]=NEW;s0[j]=NEW;s1[j]=NEW;ks[j]=NEW;kb[j]=NEW;k0[j]=NEW;k1[j]=NEW;k2[j]=NEW;t0[j]=NEW;ktw[j]=NEW;bf[j]=NEW;r0[j]=NEW;r1[j]=NEW;r2[j]=NEW;tf[j]=NEW;rt[j]=NEW;
    for(int i=0;i<N;i++){int a=i*M+j,z=((i+N-1)%N)*M+j;for(int c=0;c<3;c++){q[j].c[c][i]=x[3*a+c];w[j].c[c][i]=v[3*a+c];}
      l0[j][i]=L0[a];kl[j][i]=par[1]/L0[a];D l=.5*(L0[a]+L0[z]);kb[j][i]=par[4]/(l*l*l);k0[j][i]=K0[3*a];k1[j][i]=K0[3*a+1];k2[j][i]=K0[3*a+2];bf[j][i]=par[24]/(l*l*l);r0[j][i]=k0[j][i]/par[27];r1[j][i]=k1[j][i]/par[27];r2[j][i]=k2[j][i]/par[27];
      if(j<M-1){int e=i*(M-1)+j;w0[j][i]=W0[e];kw[j][i]=par[2];s0[j][i]=S0[2*e];s1[j][i]=S0[2*e+1];ks[j][i]=par[3];t0[j][i]=T0[e];ktw[j][i]=par[23]/(W0[e]*W0[e]*L0[a]);tf[j][i]=par[26]/(W0[e]*W0[e]*L0[a]);rt[j][i]=t0[j][i]/par[27];}}}
  for(int t=0;t<nt;t++){
    if(t%every==0){for(int i=0;i<n;i++)for(int c=0;c<3;c++)out[3*n*no+3*i+c]=q[i%M].c[c][i/M];no++;}
    if(t==nt-1)break;
    const D*A=mot+24*t,*B=mot+24*(t+1);
    for(int s=0;s<sub;s++){
      D u=(s+.5)/sub,P[24],dP[24];for(int i=0;i<24;i++){P[i]=A[i]+(B[i]-A[i])*u;dP[i]=(B[i]-A[i])/tick;}
      for(int j=0;j<M;j++)for(int c=0;c<3;c++){D*X=q[j].c[c],*W=w[j].c[c],*F=fo[j].c[c],g=c==2?m*par[14]:0,dr=par[6]*m;X[-1]=X[N-1];X[N]=X[0];W[-1]=W[N-1];W[N]=W[0];
        for(int i=0;i<N;i++)F[i]=-dr*W[i]-g;F[-1]=F[N]=0;}
      for(int j=0;j<M;j++){
        spring(N,q[j],sh(q[j],1),w[j],sh(w[j],1),l0[j],kl[j],cd,fo[j],sh(fo[j],1),tx,ty,tz);
        if(j<M-1){spring(N,q[j],q[j+1],w[j],w[j+1],w0[j],kw[j],cd,fo[j],fo[j+1],tx,ty,tz);
          spring(N,q[j],sh(q[j+1],1),w[j],sh(w[j+1],1),s0[j],ks[j],cd,fo[j],sh(fo[j+1],1),tx,ty,tz);
          spring(N,q[j+1],sh(q[j],1),w[j+1],sh(w[j],1),s1[j],ks[j],cd,fo[j+1],sh(fo[j],1),tx,ty,tz);
          twist(N,q[j],q[j+1],w[j],w[j+1],ktw[j],t0[j],tf[j],rt[j],dt/par[25],.1*cd,fo[j],fo[j+1],tx,ty,tz);}
        bend(N,q[j],q[j>0?j-1:j],q[j<M-1?j+1:j],w[j],kb[j],k0[j],k1[j],k2[j],bf[j],r0[j],r1[j],r2[j],dt/par[25],.02*cd,fo[j],tx,ty,tz);}
      for(int j=0;j<M;j++)for(int c=0;c<3;c++){D*F=fo[j].c[c];F[0]+=F[N];F[N-1]+=F[-1];}
      // contacts
      D wc[16][3];for(int k=0;k<npoly;k++){const D*R=P+12*body[k],*c=cen+4*k;for(int e=0;e<3;e++)wc[k][e]=R[3*e]*c[0]+R[3*e+1]*c[1]+R[3*e+2]*c[2]+R[9+e];}
            for(int i=0;i<n;i++){int R0=i/M,J0=i%M;D p[3],vv[3],ff[3]={0,0,0};for(int c=0;c<3;c++){p[c]=q[J0].c[c][R0];vv[c]=w[J0].c[c][R0];}char*on=C.on+i*NB;
        D pen=par[15]+h-p[2];if(pen>0){D nm[3]={0,0,1};touch(&C,i*NB,p,vv,nm,pen,I,O,O,par[10],ff);}else on[0]=0;
        pen=p[0]+h-par[16];if(pen>0){D nm[3]={-1,0,0};touch(&C,i*NB+1,p,vv,nm,pen,I,O,O,par[21],ff);}else on[1]=0;
        if(p[0]<par[19]-h){if(on[NB-2]){memset(on+2,0,6);on[NB-2]=0;}}else for(int k=(on[NB-2]=1,0);k<3;k++){D dy=p[1]-pil[2*k],dz=p[2]-pil[2*k+1],r2=dy*dy+dz*dz;int hit1=0,hit2=0;
          if(p[0]>par[19]-h&&r2<(par[18]+h)*(par[18]+h)){D r=sqrt(r2)+1e-9;
            if(p[0]<par[20]+h){ // cap: a disc between xa and xb
              D a=p[0]-(par[19]-h),b=par[20]+h-p[0],c=par[18]+h-r;if(r<par[17]+h)b=1; // the shaft continues behind
              D nm[3]={0,0,0},g;if(c<=a&&c<=b){g=c;nm[1]=dy/r;nm[2]=dz/r;}else if(a<=b){g=a;nm[0]=-1;}else{g=b;nm[0]=1;}
              touch(&C,i*NB+5+k,p,vv,nm,g,I,O,O,par[11],ff);hit2=1;}
            else if(r<par[17]+h){D nm[3]={0,dy/r,dz/r};touch(&C,i*NB+2+k,p,vv,nm,par[17]+h-r,I,O,O,par[11],ff);hit1=1;}}
          if(!hit1)on[2+k]=0;if(!hit2)on[5+k]=0;}
        D hx=p[0]-P[9],hy=p[1]-P[10],hz=p[2]-P[11];if(hx*hx+hy*hy+hz*hz>.0225){if(on[NB-1]){memset(on+8,0,NB-8);}}else for(int k=(on[NB-1]=1,0);k<npoly;k++){const D*R=P+12*body[k],*tr=R+9,*dR=dP+12*body[k];D qq[3]={p[0]-tr[0],p[1]-tr[1],p[2]-tr[2]},l[3];int hit=0;
          D dx=p[0]-wc[k][0],dy=p[1]-wc[k][1],dz=p[2]-wc[k][2];
          if(dx*dx+dy*dy+dz*dz<cen[4*k+3]*cen[4*k+3]){for(int e=0;e<3;e++)l[e]=R[e]*qq[0]+R[3+e]*qq[1]+R[6+e]*qq[2];D best=-1e9;int bi=0;for(int e=off[k];e<off[k+1];e++){D d=dot(pl+4*e,l)+pl[4*e+3];if(d>best){best=d;bi=e;if(d>h)break;}}
            if(best<h){const D*g=pl+4*bi;D nm[3],vb[3];for(int e=0;e<3;e++){nm[e]=R[3*e]*g[0]+R[3*e+1]*g[1]+R[3*e+2]*g[2];vb[e]=dR[3*e]*l[0]+dR[3*e+1]*l[1]+dR[3*e+2]*l[2]+dR[9+e];}
              touch(&C,i*NB+8+k,p,vv,nm,h-best,R,tr,vb,par[12],ff);hit=1;}}
          if(!hit)on[8+k]=0;}
        for(int c=0;c<3;c++)fo[J0].c[c][R0]+=ff[c];
      }
      D im=dt/m;for(int j=0;j<M;j++)for(int c=0;c<3;c++){D*RESTRICT X=q[j].c[c],*RESTRICT W=w[j].c[c],*RESTRICT F=fo[j].c[c];for(int i=0;i<N;i++){W[i]+=im*F[i];X[i]+=dt*W[i];}}
    }
    for(int i=0;i<n;i++)for(int c=0;c<3;c++)if(!(fabs(q[i%M].c[c][i/M])<5)){info[0]=t;free(mem);free(C.an);free(C.on);return -1;}
  }
  free(mem);free(C.an);free(C.on);return no;
}
