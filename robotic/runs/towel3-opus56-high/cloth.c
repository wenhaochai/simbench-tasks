/* Cloth simulator: XPBD with small substeps.
 * Forces on the towel: gravity, air drag, stretch/shear/bending of the material, contact + Coulomb
 * friction with the table, with the robot bodies (convex polyhedra moved kinematically) and with itself.
 * There is no attachment of any kind: a grasp exists only while the two jaws squeeze the cloth and
 * the friction cone of these contacts holds it.                                                    */
#include <math.h>
#include <stdlib.h>
#include <string.h>
typedef double R;
#ifndef EDGE
#define EDGE .0003
#endif
typedef struct{R x,y,z;}V;
static inline V v3(R a,R b,R c){V r={a,b,c};return r;}
static inline V add(V a,V b){return v3(a.x+b.x,a.y+b.y,a.z+b.z);}
static inline V sub(V a,V b){return v3(a.x-b.x,a.y-b.y,a.z-b.z);}
static inline V mul(V a,R s){return v3(a.x*s,a.y*s,a.z*s);}
static inline V mad(V a,V b,R s){return v3(a.x+b.x*s,a.y+b.y*s,a.z+b.z*s);}
static inline R dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static inline V cross(V a,V b){return v3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}

typedef struct{int v,t;R s;}Pair;          /* self contact candidate, s = side of the triangle */

typedef struct{
  R dt,g,drag,damp;        /* substep, gravity, air drag 1/s, velocity limit */
  R rho,kstretch,kcomp,kshear,kbend; /* kg/m2, N/m, N/m in compression, N/m, N m */
  R zt,thick;              /* table height, cloth thickness */
  R mu_table,mu_robot,mu_self,k_robot,k_self,keep;/* friction coefficients, relaxation (softness) of the jaw and cloth-cloth contacts, depth (m) up to which a contact keeps its face */
  R kdamp;                 /* damping of bending, s */
}Par;

/* one row of independent distance constraints; as/ac: compliance/dt^2 in tension/compression */
static void row_dist(int m,int n,R*restrict a,R*restrict b,const R*restrict wa,const R*restrict wb,const R*restrict l0,R as,R ac){
  R*restrict ax=a,*restrict ay=a+n,*restrict az=a+2*n,*restrict bx=b,*restrict by=b+n,*restrict bz=b+2*n;
  #pragma GCC ivdep
  for(int i=0;i<m;i++){R ex=ax[i]-bx[i],ey=ay[i]-by[i],ez=az[i]-bz[i];R l=sqrt(ex*ex+ey*ey+ez*ez+1e-24);R C=l-l0[i];
    R al=C<0?ac:as;R s=-C/((wa[i]+wb[i]+al)*l);R p=s*wa[i],r=s*wb[i];
    ax[i]+=ex*p;ay[i]+=ey*p;az[i]+=ez*p;bx[i]-=ex*r;by[i]-=ey*r;bz[i]-=ez*r;}
}
/* one row of bending constraints  C = sa*xa-(sa+sb)*xm+sb*xb  with compliance k and Rayleigh damping g.
   c0 = |C| of the flat rest state (grid lines are slightly curved in the plane): no force up to there. */
static void row_bend(int m,int n,R*restrict a,R*restrict c,R*restrict b,const R*restrict qa,const R*restrict qc,const R*restrict qb,
                     const R*restrict wa,const R*restrict wc,const R*restrict wb,const R*restrict sa,const R*restrict sb,const R*restrict k,const R*restrict c0,R idt2,R g){
  R*restrict ax=a,*restrict ay=a+n,*restrict az=a+2*n,*restrict mx=c,*restrict my=c+n,*restrict mz=c+2*n,*restrict bx=b,*restrict by=b+n,*restrict bz=b+2*n;
  const R*restrict px=qa,*restrict py=qa+n,*restrict pz=qa+2*n,*restrict ox=qc,*restrict oy=qc+n,*restrict oz=qc+2*n,*restrict rx=qb,*restrict ry=qb+n,*restrict rz=qb+2*n;
  #pragma GCC ivdep
  for(int i=0;i<m;i++){R s=sa[i]+sb[i];
    R X=sa[i]*ax[i]+sb[i]*bx[i]-s*mx[i],Y=sa[i]*ay[i]+sb[i]*by[i]-s*my[i],Z=sa[i]*az[i]+sb[i]*bz[i]-s*mz[i];
    R f=1-c0[i]/sqrt(X*X+Y*Y+Z*Z+1e-24);f=f>0?f:0;R gg=f>0?g:0;
    R DX=X-(sa[i]*px[i]+sb[i]*rx[i]-s*ox[i]),DY=Y-(sa[i]*py[i]+sb[i]*ry[i]-s*oy[i]),DZ=Z-(sa[i]*pz[i]+sb[i]*rz[i]-s*oz[i]);
    R W=wa[i]*sa[i]*sa[i]+wc[i]*s*s+wb[i]*sb[i]*sb[i];R L=-1/((1+gg)*W+k[i]*idt2+1e-30);
    R LX=L*(f*X+gg*DX),LY=L*(f*Y+gg*DY),LZ=L*(f*Z+gg*DZ);R u=wa[i]*sa[i],v=wc[i]*s,w=wb[i]*sb[i];
    ax[i]+=LX*u;ay[i]+=LY*u;az[i]+=LZ*u;mx[i]-=LX*v;my[i]-=LY*v;mz[i]-=LZ*v;bx[i]+=LX*w;by[i]+=LY*w;bz[i]+=LZ*w;}
}
static void transpose(int ny,int nx,const R*restrict a,R*restrict b){
  for(int J=0;J<ny;J+=8)for(int I=0;I<nx;I+=8)for(int j=J;j<J+8&&j<ny;j++)for(int i=I;i<I+8&&i<nx;i++)b[i*ny+j]=a[j*nx+i];
}
static int refresh_pairs(int n,const V*x,int nt,const int*T,const int*gi,Pair*P,int np,int maxp,R margin,R h,
                         int*head,int*nxt,int nh,int nx){
  /* uniform hash on triangle centres; cell size covers a triangle + margin */
  static Pair*old=0;static int oldcap=0;static int*start=0;static int scap=0;
  if(oldcap<maxp){old=realloc(old,maxp*sizeof(Pair));oldcap=maxp;}
  if(scap<n+1){start=realloc(start,(n+1)*sizeof(int));scap=n+1;}
  memcpy(old,P,np*sizeof(Pair));
  memset(start,0,(n+1)*sizeof(int));
  for(int i=0;i<np;i++)start[old[i].v+1]++;
  for(int i=0;i<n;i++)start[i+1]+=start[i];
  R c=1.12*h+margin,ic=.5/c;   /* cells of size 2c: 8 cells around a vertex cover the radius c */
  #define H(a,b,d) (((unsigned)(a)*73856093u^(unsigned)(b)*19349663u^(unsigned)(d)*83492791u)%(unsigned)nh)
  /* counting sort of the triangle centres into hash cells */
  static float*cx=0,*cy=0,*cz=0;static int*gx=0,*gy=0,*ok=0;static int ccap=0;
  if(ccap<nt){cx=realloc(cx,4*nt);cy=realloc(cy,4*nt);cz=realloc(cz,4*nt);gx=realloc(gx,sizeof(int)*nt);gy=realloc(gy,sizeof(int)*nt);ok=realloc(ok,sizeof(int)*nt);ccap=nt;}
  static int*cell=0;static int clcap=0;if(clcap<nt){cell=realloc(cell,sizeof(int)*nt);clcap=nt;}
  memset(head,0,(nh+1)*sizeof(int));
  for(int t=0;t<nt;t++){V a=x[T[3*t]],b=x[T[3*t+1]],d=x[T[3*t+2]];V g=mul(add(add(a,b),d),1./3);
    unsigned q=H((int)floor(g.x*ic),(int)floor(g.y*ic),(int)floor(g.z*ic));cell[t]=q;head[q+1]++;}
  for(int i=0;i<nh;i++)head[i+1]+=head[i];
  for(int t=nt-1;t>=0;t--){int q=--head[cell[t]+1];nxt[q]=t;}   /* head[q+1] = start of cell q */
  for(int k=0;k<nt;k++){int t=nxt[k];V a=x[T[3*t]],b=x[T[3*t+1]],d=x[T[3*t+2]];cx[k]=(a.x+b.x+d.x)/3;cy[k]=(a.y+b.y+d.y)/3;cz[k]=(a.z+b.z+d.z)/3;gx[k]=T[3*t]%nx;gy[k]=T[3*t]/nx;}
  head[nh+1]=nt;
  int m=0;float c2=c*c;
  for(int v=0;v<n;v++){V p=x[v];int i=(int)floor(p.x*ic-.5),j=(int)floor(p.y*ic-.5),k=(int)floor(p.z*ic-.5);int vi=v%nx,vj=v/nx;
    for(int a=0;a<2;a++)for(int b=0;b<2;b++)for(int d=0;d<2;d++){
      unsigned q=H(i+a,j+b,k+d);int k0=head[q+1],k1=head[q+2];
      float px=p.x,py=p.y,pz=p.z;int any=0;
      for(int kk=k0;kk<k1;kk++){float ex=px-cx[kk],ey=py-cy[kk],ez=pz-cz[kk];int di=gx[kk]-vi,dj=gy[kk]-vj;di=di<0?-di:di;dj=dj<0?-dj:dj;
        int z=(ex*ex+ey*ey+ez*ez<c2)&((di>2)|(dj>2));ok[kk]=z;any|=z;}
      if(any)for(int kk=k0;kk<k1;kk++){if(!ok[kk])continue;
        int t=nxt[kk];const int*TT=T+3*t;
        V A=x[TT[0]],B=x[TT[1]],C=x[TT[2]];
        V N=cross(sub(B,A),sub(C,A));R L=sqrt(dot(N,N))+1e-18;R s=dot(N,sub(p,A))/L;
        if(fabs(s)>margin)continue;
        {R nn=L*L;V r=sub(p,A),e1=sub(B,A),e2=sub(C,A);R b1=dot(cross(r,e2),N)/nn,b2=dot(cross(e1,r),N)/nn;if(b1<-.35||b2<-.35||b1+b2>1.35)continue;}
        R side=s>=0?1:-1;
        for(int o=start[v];o<start[v+1];o++)if(old[o].t==t){side=old[o].s;break;}
        if(m>=maxp)return m;
        P[m].v=v;P[m].t=t;P[m].s=side;m++;
      }}
  }
  return m;
}

/* Bodies: nb convex polyhedra, planes in body frame n.p<=d ; poses key-framed at rate fk (Hz): pose[k][b][12] = R(9),t(3) */
int simulate(int nx,int ny,double*X/*n*3 in/out*/,double*VEL,int nt,const int*T,const Par*P,
             int nb,const int*pstart,const double*planes,const double*brad,const int*estart,const double*epts/* points on the edges of the finger tips and outward direction (6 numbers) */,
             int nk,double fk,const double*pose,
             int nf,const double*tf,double*out /*nf*n*3*/,double*stat){
  int n=nx*ny;V*x=malloc(n*sizeof(V)),*q=malloc(n*sizeof(V)),*v=calloc(n,sizeof(V)),*x0=malloc(n*sizeof(V));
  R*w=calloc(n+8,sizeof(R)),*mass=calloc(n,sizeof(R));
  for(int i=0;i<n;i++){x[i]=v3(X[3*i],X[3*i+1],X[3*i+2]);x0[i]=x[i];}
  for(int t=0;t<nt;t++){V a=x[T[3*t]],b=x[T[3*t+1]],c=x[T[3*t+2]];V N=cross(sub(b,a),sub(c,a));R A=.5*sqrt(dot(N,N))*P->rho/3;for(int k=0;k<3;k++)mass[T[3*t+k]]+=A;}
  for(int i=0;i<n;i++)w[i]=1/mass[i];
  /* material constraints, stored row-wise so that each row of constraints is independent (vectorised) */
  #define ID(i,j) ((j)*nx+(i))
  R hm=0;int hc=0;
  #define NEW(m) calloc((m)+8,sizeof(R))
  R*lh=NEW(n),*lv=NEW(n),*ld=NEW(n),*le=NEW(n);          /* rest lengths: weft (transposed), warp, both diagonals */
  R*ha=NEW(n),*hb=NEW(n),*hk=NEW(n),*va=NEW(n),*vb=NEW(n),*vk=NEW(n),*h0=NEW(n),*v0=NEW(n); /* bending weights and compliances */
  #define LEN(a,b) (sqrt(dot(sub(x[a],x[b]),sub(x[a],x[b]))))
  #define REST(a,b,c) (1.02*sqrt(dot(BV(a,b,c),BV(a,b,c)))+1e-7)
  #define BV(a,b,c) add(mul(sub(x[a],x[b]),lm/l0),mul(sub(x[c],x[b]),lm/l1))
  for(int j=0;j<ny;j++)for(int i=0;i<nx;i++){
    if(i+1<nx){lh[i*ny+j]=LEN(ID(i,j),ID(i+1,j));hm+=lh[i*ny+j];hc++;}
    if(j+1<ny){lv[ID(i,j)]=LEN(ID(i,j),ID(i,j+1));hm+=lv[ID(i,j)];hc++;}
    if(i+1<nx&&j+1<ny){ld[ID(i,j)]=LEN(ID(i,j),ID(i+1,j+1));le[ID(i,j)]=LEN(ID(i+1,j),ID(i,j+1));}
    for(int k=0;k<2;k++){
      if(k?(j==0||j==ny-1):(i==0||i==nx-1))continue;
      R l0=k?LEN(ID(i,j-1),ID(i,j)):LEN(ID(i-1,j),ID(i,j)),l1=k?LEN(ID(i,j+1),ID(i,j)):LEN(ID(i+1,j),ID(i,j)),lm=.5*(l0+l1);
      R wdt=.5*((k?(i>0):(j>0))?1:0)+.5*((k?(i<nx-1):(j<ny-1))?1:0);
      /* curvature vector = (d0/l0+d1/l1)/lm, energy = .5*B*|curv|^2*area */
      R kk=P->kbend*wdt/(lm*lm);
      if(k){va[ID(i,j)]=lm/l0;vb[ID(i,j)]=lm/l1;vk[ID(i,j)]=1/kk;v0[ID(i,j)]=REST(ID(i,j-1),ID(i,j),ID(i,j+1));}else{ha[i*ny+j]=lm/l0;hb[i*ny+j]=lm/l1;hk[i*ny+j]=1/kk;h0[i*ny+j]=REST(ID(i-1,j),ID(i,j),ID(i+1,j));}
    }}
  R*sx=NEW(3*n),*sq=NEW(3*n),*tx=NEW(3*n),*tq=NEW(3*n),*tw=NEW(n);for(int j=0;j<ny;j++)for(int i=0;i<nx;i++)tw[i*ny+j]=w[ID(i,j)];
  R h=hm/hc;R dt=P->dt,idt2=1/(dt*dt);
  int maxp=n*40,np=0;Pair*PR=malloc(sizeof(Pair)*maxp);int nh=2*n+7;int*head=malloc((nh+2)*sizeof(int)),*nxt=malloc(nt*sizeof(int));
  R*bp=malloc(sizeof(R)*12*nb),*bq=malloc(sizeof(R)*12*nb);
  R t=tf[0];int f=0;long step=0;R th=P->thick,rad=th*.5;R zmin=P->zt+rad;
  int awake=1;R travel=1;/* largest possible motion since the last search for contact candidates */long nsteps=0;
  R pen_max=0;
  /* pose at time t */
  #define POSE(tt,dst) {R u=(tt)*fk;int k=(int)floor(u);if(k<0)k=0;if(k>nk-2)k=nk-2;R s=u-k;if(s<0)s=0;if(s>1)s=1;\
    for(int b=0;b<nb;b++){const double*a0=pose+((long)k*nb+b)*12,*a1=a0+nb*12;R*o=dst+12*b;for(int c=0;c<12;c++)o[c]=a0[c]*(1-s)+a1[c]*s;}}
  POSE(t,bp);R*ref=malloc(sizeof(R)*12*nb);memcpy(ref,bp,sizeof(R)*12*nb);int snap=(int)(.1/dt);
  int maxs=n*8;int*cand=malloc(sizeof(int)*4*maxs);
  R lo[3],hi[3];int*bl=malloc(sizeof(int)*nt*(nb+1)),*bn=calloc(nb+1,sizeof(int)),*el=malloc(sizeof(int)*nt*(nb+1)),*en=calloc(nb+1,sizeof(int));signed char*face=malloc((long)nb*nt*7);memset(face,-1,(long)nb*nt*7);int redo=1;
  R wcorner=0;(void)wcorner;
  while(f<nf){
    while(f<nf&&tf[f]<=t+1e-9){for(int i=0;i<n;i++){double*o=out+((long)f*n+i)*3;o[0]=x[i].x;o[1]=x[i].y;o[2]=x[i].z;}f++;}
    if(f>=nf)break;
    t+=dt;step++;POSE(t,bq);
    /* cloth bounds */
    if(step%20==1||awake){for(int c=0;c<3;c++){lo[c]=1e9;hi[c]=-1e9;}
      for(int i=0;i<n;i++){if(x[i].x<lo[0])lo[0]=x[i].x;if(x[i].x>hi[0])hi[0]=x[i].x;if(x[i].y<lo[1])lo[1]=x[i].y;if(x[i].y>hi[1])hi[1]=x[i].y;if(x[i].z<lo[2])lo[2]=x[i].z;if(x[i].z>hi[2])hi[2]=x[i].z;}}
    int act[64],na=0;
    for(int b=0;b<nb&&b<64;b++){R*o=bq+12*b;R r=brad[b]+.02;
      if(o[9]>lo[0]-r&&o[9]<hi[0]+r&&o[10]>lo[1]-r&&o[10]<hi[1]+r&&o[11]>lo[2]-r&&o[11]<hi[2]+r){
        /* moving? */ act[na++]=b;}}
    /* sleeping: the cloth is at rest and no body near it has moved since */
    int mv=0;for(int k=0;k<na;k++){R*a=ref+12*act[k],*b=bq+12*act[k];for(int c=0;c<12;c++)if(fabs(a[c]-b[c])>(awake?1e-4:2e-4))mv=1;}
    if(!awake){if(mv){awake=1;redo=1;snap=0;}else{R*tmp=bp;bp=bq;bq=tmp;continue;}}
    nsteps++;
    /* predict */
    R dr=1-P->drag*dt;
    for(int i=0;i<n;i++){v[i].z-=P->g*dt;v[i]=mul(v[i],dr);R s=dot(v[i],v[i]);if(s>P->damp*P->damp)v[i]=mul(v[i],P->damp/sqrt(s));q[i]=x[i];x[i]=mad(x[i],v[i],dt);}
    for(int i=0;i<n;i++){sx[i]=x[i].x;sx[n+i]=x[i].y;sx[2*n+i]=x[i].z;sq[i]=q[i].x;sq[n+i]=q[i].y;sq[2*n+i]=q[i].z;}
    {R as=idt2/P->kstretch,ac=idt2/P->kcomp,sh=idt2/P->kshear;int fw=step&1;
      /* warp */
      for(int jj=0;jj<ny-1;jj++){int j=fw?jj:ny-2-jj;row_dist(nx,n,sx+j*nx,sx+(j+1)*nx,w+j*nx,w+(j+1)*nx,lv+j*nx,as,ac);
        row_dist(nx-1,n,sx+j*nx,sx+(j+1)*nx+1,w+j*nx,w+(j+1)*nx+1,ld+j*nx,sh,sh);
        row_dist(nx-1,n,sx+j*nx+1,sx+(j+1)*nx,w+j*nx+1,w+(j+1)*nx,le+j*nx,sh,sh);}
      for(int jj=1;jj<ny-1;jj++){int j=fw?jj:ny-1-jj;row_bend(nx,n,sx+(j-1)*nx,sx+j*nx,sx+(j+1)*nx,sq+(j-1)*nx,sq+j*nx,sq+(j+1)*nx,w+(j-1)*nx,w+j*nx,w+(j+1)*nx,va+j*nx,vb+j*nx,vk+j*nx,v0+j*nx,idt2,P->kdamp/dt);}
      /* weft: same on the transposed grid */
      for(int c=0;c<3;c++){transpose(ny,nx,sx+c*n,tx+c*n);transpose(ny,nx,sq+c*n,tq+c*n);}
      for(int jj=0;jj<nx-1;jj++){int j=fw?jj:nx-2-jj;row_dist(ny,n,tx+j*ny,tx+(j+1)*ny,tw+j*ny,tw+(j+1)*ny,lh+j*ny,as,ac);}
      for(int jj=1;jj<nx-1;jj++){int j=fw?jj:nx-1-jj;row_bend(ny,n,tx+(j-1)*ny,tx+j*ny,tx+(j+1)*ny,tq+(j-1)*ny,tq+j*ny,tq+(j+1)*ny,tw+(j-1)*ny,tw+j*ny,tw+(j+1)*ny,ha+j*ny,hb+j*ny,hk+j*ny,h0+j*ny,idt2,P->kdamp/dt);}
      for(int c=0;c<3;c++)transpose(nx,ny,tx+c*n,sx+c*n);
    }
    for(int i=0;i<n;i++)x[i]=v3(sx[i],sx[n+i],sx[2*n+i]);
    /* self contact */
    if(travel>.0024){travel=0;np=refresh_pairs(n,x,nt,T,0,PR,np,maxp,th+.005,h,head,nxt,nh,nx);}
    for(int i=0;i<np;i++){int vi=PR[i].v;const int*tt=T+3*PR[i].t;V A=x[tt[0]],Bb=x[tt[1]],C=x[tt[2]],p=x[vi];
      V e1=sub(Bb,A),e2=sub(C,A);V N=cross(e1,e2);R nn=dot(N,N);if(nn<1e-20)continue;R L=sqrt(nn);V nrm=mul(N,PR[i].s/L);V r=sub(p,A);
      R d=dot(nrm,r);if(d>=th||d<-1.5*th)continue;
      R b1=dot(cross(r,e2),N)/nn,b2=dot(cross(e1,r),N)/nn,b0=1-b1-b2;
      if(b0<-.05||b1<-.05||b2<-.05)continue;
      R W=w[vi]+b0*b0*w[tt[0]]+b1*b1*w[tt[1]]+b2*b2*w[tt[2]];R dn=(th-d)*P->k_self;if(dn>.6*dt)dn=.6*dt;R s=dn/W;
      V dx=sub(sub(p,q[vi]),add(add(mul(sub(A,q[tt[0]]),b0),mul(sub(Bb,q[tt[1]]),b1)),mul(sub(C,q[tt[2]]),b2)));
      V dtan=mad(dx,nrm,-dot(dx,nrm));R m=sqrt(dot(dtan,dtan));R fr=m>1e-12?(P->mu_self*dn<m?P->mu_self*dn/m:1):0;
      V J=add(mul(nrm,s),mul(dtan,-fr/W));
      x[vi]=mad(x[vi],J,w[vi]);x[tt[0]]=mad(x[tt[0]],J,-b0*w[tt[0]]);x[tt[1]]=mad(x[tt[1]],J,-b1*w[tt[1]]);x[tt[2]]=mad(x[tt[2]],J,-b2*w[tt[2]]);}
    if(nsteps%8==1||redo){redo=0;for(int b=0;b<nb;b++){R*o=bq+12*b;R r=brad[b]+.015+h;bn[b]=0;for(int tt=0;tt<nt;tt++){V p0=x[T[3*tt]];V e=v3(p0.x-o[9],p0.y-o[10],p0.z-o[11]);if(dot(e,e)<r*r)bl[b*nt+bn[b]++]=tt;}
      en[b]=0;if(estart[b+1]>estart[b])for(int ct=0;ct<bn[b];ct++){int tt=bl[b*nt+ct];V p0=x[T[3*tt]],u=v3(0,0,0);V l=v3(p0.x-o[9],p0.y-o[10],p0.z-o[11]);u.x=o[0]*l.x+o[3]*l.y+o[6]*l.z;u.y=o[1]*l.x+o[4]*l.y+o[7]*l.z;u.z=o[2]*l.x+o[5]*l.y+o[8]*l.z;
        for(int e=estart[b];e<estart[b+1];e+=2){V dd=v3(u.x-epts[6*e],u.y-epts[6*e+1],u.z-epts[6*e+2]);if(dot(dd,dd)<(1.5*h+.006)*(1.5*h+.006)){el[b*nt+en[b]++]=tt;break;}}}}}
    /* contact with the robot: vertices, edge mid points and triangle centres against convex bodies */
    for(int k=0;k<na;k++){int b=act[k];R*o=bq+12*b,*op=bp+12*b;R r=brad[b]+.01+h;
      static const R BC[7][3]={{1,0,0},{0,1,0},{0,0,1},{.5,.5,0},{0,.5,.5},{.5,0,.5},{1./3,1./3,1./3}};
      for(int ct=0;ct<bn[b];ct++){int tt=bl[b*nt+ct];const int*tr=T+3*tt;V p0=x[tr[0]];V e=v3(p0.x-o[9],p0.y-o[10],p0.z-o[11]);if(dot(e,e)>r*r)continue;
        for(int s=0;s<7;s++){
          if(s<3){/* each vertex once: owner triangle test */ int vv=tr[s];int i=vv%nx,j=vv/nx;int own;
            int ci=i<nx-1?i:i-1,cj=j<ny-1?j:j-1;own=2*(cj*(nx-1)+ci);if(tt!=own&&tt!=own+1)continue;
            if(tt==own+1){const int*t0=T+3*own;if(t0[0]==vv||t0[1]==vv||t0[2]==vv)continue;}}
          const R*bc=BC[s];V A=x[tr[0]],Bb=x[tr[1]],C=x[tr[2]];V p=add(add(mul(A,bc[0]),mul(Bb,bc[1])),mul(C,bc[2]));
          V l=v3(p.x-o[9],p.y-o[10],p.z-o[11]);
          V u=v3(o[0]*l.x+o[3]*l.y+o[6]*l.z,o[1]*l.x+o[4]*l.y+o[7]*l.z,o[2]*l.x+o[5]*l.y+o[8]*l.z);
          /* nearest face of the convex body */
          R best=-1e9;int bi=-1;for(int m=pstart[b];m<pstart[b+1];m++){const double*pl=planes+4*m;R d=pl[0]*u.x+pl[1]*u.y+pl[2]*u.z-pl[3]-rad;if(d>best){best=d;bi=m;if(d>=0)break;}}
          signed char*mem=face+((long)b*nt+tt)*7+s;
          if(bi<0){*mem=-1;continue;}
          if(best>=0){/* outside - unless it was just pressed through a thin finger to the opposite side: then it is still behind the face of entry */
            int back=0;if(*mem>=0){const double*pm=planes+4*(pstart[b]+*mem);R dm=pm[0]*u.x+pm[1]*u.y+pm[2]*u.z-pm[3]-rad;
              if(dm<-.002){back=1;for(int m=pstart[b];m<pstart[b+1];m++){const double*pl=planes+4*m;R d=pl[0]*u.x+pl[1]*u.y+pl[2]*u.z-pl[3]-rad;if(d>=0&&(d>.004||pl[0]*pm[0]+pl[1]*pm[1]+pl[2]*pm[2]>-.5)){back=0;break;}}
                best=dm;bi=pstart[b]+*mem;}}
            if(!back){*mem=-1;continue;}}
          V qp=add(add(mul(q[tr[0]],bc[0]),mul(q[tr[1]],bc[1])),mul(q[tr[2]],bc[2]));
          /* which face pushes: the one through which the point came in (seen from its position one substep ago); it is kept
             until the point is outside again, so a finger cannot slip through the cloth and hold it with its other sides */
          if(*mem<0){V l0=v3(qp.x-op[9],qp.y-op[10],qp.z-op[11]);V u0=v3(op[0]*l0.x+op[3]*l0.y+op[6]*l0.z,op[1]*l0.x+op[4]*l0.y+op[7]*l0.z,op[2]*l0.x+op[5]*l0.y+op[8]*l0.z);
            R b0=-1e9;for(int m=pstart[b];m<pstart[b+1];m++){const double*pl=planes+4*m;R d=pl[0]*u0.x+pl[1]*u0.y+pl[2]*u0.z-pl[3]-rad;if(d>b0){b0=d;*mem=m-pstart[b];}}}
          {int bm=pstart[b]+*mem;const double*pl=planes+4*bm;R d=pl[0]*u.x+pl[1]*u.y+pl[2]*u.z-pl[3]-rad;if(d>=best-P->keep){best=d;bi=bm;}else *mem=bi-pstart[b];}
          const double*pl=planes+4*bi;V nrm=v3(o[0]*pl[0]+o[1]*pl[1]+o[2]*pl[2],o[3]*pl[0]+o[4]*pl[1]+o[5]*pl[2],o[6]*pl[0]+o[7]*pl[1]+o[8]*pl[2]);
          R W=bc[0]*bc[0]*w[tr[0]]+bc[1]*bc[1]*w[tr[1]]+bc[2]*bc[2]*w[tr[2]];
          R dn=-best*P->k_robot;if(dn>3*dt)dn=3*dt;
          /* material point of the body now and one substep ago */
          V bo=v3(op[0]*u.x+op[1]*u.y+op[2]*u.z+op[9],op[3]*u.x+op[4]*u.y+op[5]*u.z+op[10],op[6]*u.x+op[7]*u.y+op[8]*u.z+op[11]);
          V dx=sub(sub(p,qp),sub(p,bo));V dtan=mad(dx,nrm,-dot(dx,nrm));R m=sqrt(dot(dtan,dtan));R lim=P->mu_robot*dn;R fr=m>1e-12?(lim<m?lim/m:1):0;
          V J=mul(add(mul(nrm,dn),mul(dtan,-fr)),1/W);
          for(int c=0;c<3;c++)if(bc[c]>0)x[tr[c]]=mad(x[tr[c]],J,bc[c]*w[tr[c]]);
        }}}
    /* contact of the finger tips, second part: points on their edges and corners push the triangles of the cloth outward, so that a
       corner cannot pierce the cloth between two of its sample points (thickness is the matter of the faces, see above) */
    for(int k=0;k<na;k++){int b=act[k];R*o=bq+12*b,*op=bp+12*b;if(!en[b])continue;
      for(int e=estart[b];e<estart[b+1];e++){const double*u=epts+6*e;
        V p=v3(o[0]*u[0]+o[1]*u[1]+o[2]*u[2]+o[9],o[3]*u[0]+o[4]*u[1]+o[5]*u[2]+o[10],o[6]*u[0]+o[7]*u[1]+o[8]*u[2]+o[11]);
        V pp=v3(op[0]*u[0]+op[1]*u[1]+op[2]*u[2]+op[9],op[3]*u[0]+op[4]*u[1]+op[5]*u[2]+op[10],op[6]*u[0]+op[7]*u[1]+op[8]*u[2]+op[11]);
        V ow=v3(o[0]*u[3]+o[1]*u[4]+o[2]*u[5],o[3]*u[3]+o[4]*u[4]+o[5]*u[5],o[6]*u[3]+o[7]*u[4]+o[8]*u[5]);
        for(int ct=0;ct<en[b];ct++){const int*tr=T+3*el[b*nt+ct];V A=x[tr[0]];V r=sub(p,A);if(dot(r,r)>2.6*h*h)continue;
          V e1=sub(x[tr[1]],A),e2=sub(x[tr[2]],A),N=cross(e1,e2);R nn=dot(N,N);if(nn<1e-20)continue;R L=sqrt(nn),d=dot(N,r)/L;R co=dot(N,ow)/L;if(fabs(co)<.35)continue;R sd=co>0?-1:1;/* point relative to the cloth */if(sd*d>=EDGE||sd*d<-.003)continue;
          R b1=dot(cross(r,e2),N)/nn,b2=dot(cross(e1,r),N)/nn,b0=1-b1-b2;if(b0<-.01||b1<-.01||b2<-.01)continue;
          V A0=q[tr[0]];
          R dn=(EDGE-sd*d)*P->k_robot;if(dn>3*dt)dn=3*dt;V nrm=mul(N,-sd/L);R W=b0*b0*w[tr[0]]+b1*b1*w[tr[1]]+b2*b2*w[tr[2]];
          V c1=add(add(mul(A,b0),mul(x[tr[1]],b1)),mul(x[tr[2]],b2)),c0=add(add(mul(A0,b0),mul(q[tr[1]],b1)),mul(q[tr[2]],b2));
          V dx=sub(sub(c1,c0),sub(p,pp)),dtan=mad(dx,nrm,-dot(dx,nrm));R m=sqrt(dot(dtan,dtan)),lim=P->mu_robot*dn,fr=m>1e-12?(lim<m?lim/m:1):0;
          V J=mul(add(mul(nrm,dn),mul(dtan,-fr)),1/W);x[tr[0]]=mad(x[tr[0]],J,b0*w[tr[0]]);x[tr[1]]=mad(x[tr[1]],J,b1*w[tr[1]]);x[tr[2]]=mad(x[tr[2]],J,b2*w[tr[2]]);
        }}}
    /* table */
    for(int i=0;i<n;i++)if(x[i].z<zmin){R dn=zmin-x[i].z;x[i].z=zmin;R dx=x[i].x-q[i].x,dy=x[i].y-q[i].y,m=sqrt(dx*dx+dy*dy);R lim=P->mu_table*dn;R fr=m>1e-14?(lim<m?lim/m:1):0;x[i].x-=dx*fr;x[i].y-=dy*fr;}
    R vm=0;for(int i=0;i<n;i++){v[i]=mul(sub(x[i],q[i]),1/dt);R s=dot(v[i],v[i]);if(s>vm)vm=s;}
    travel+=sqrt(vm)*dt;
    if(!(vm<1e6)){free(x);return -1;}
    {R*tmp=bp;bp=bq;bq=tmp;}
    /* every 0.1 s: at rest if neither the cloth nor the bodies near it moved by more than 0.1 mm */
    if(snap<=0){R d=0;for(int i=0;i<n;i++){V e=sub(x[i],x0[i]);R s=dot(e,e);if(s>d)d=s;x0[i]=x[i];}
      if(!mv&&d<1e-8){awake=0;for(int i=0;i<n;i++)v[i]=v3(0,0,0);}
      memcpy(ref,bp,sizeof(R)*12*nb);snap=(int)(.1/dt);}
    snap--;
  }
  if(stat){stat[0]=nsteps;stat[1]=np;stat[2]=pen_max;}
  for(int i=0;i<n;i++){X[3*i]=x[i].x;X[3*i+1]=x[i].y;X[3*i+2]=x[i].z;if(VEL){VEL[3*i]=v[i].x;VEL[3*i+1]=v[i].y;VEL[3*i+2]=v[i].z;}}
  free(x);free(q);free(v);free(x0);free(w);free(mass);free(lh);free(lv);free(ld);free(le);free(ha);free(hb);free(hk);free(va);free(vb);free(vk);free(h0);free(v0);free(sx);free(sq);free(tx);free(tq);free(tw);free(bl);free(bn);free(el);free(en);free(face);free(PR);free(head);free(nxt);free(bp);free(ref);free(bq);free(cand);
  return 0;
}
