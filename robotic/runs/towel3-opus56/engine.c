/* Cloth physics (small-step XPBD) and a z-buffer triangle rasteriser.
   The cloth moves only by gravity, air drag, inner forces (stretch, shear, bend),
   self contact, table contact and finger contact, every contact with Coulomb friction. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
typedef struct { double dt,thick,mu_table,mu_finger,mu_self,kst_c,ksh_c,kb_c,drag,dself,maxpush,cap_table,keep,visc,dmax,maxself,mu_out,pmass,grip_f,grip_v; } Par;
#define MAXP 24
typedef struct{int i,b,ty;double pen,mu,n[3],m[3];}Con;
/* a convex rigid body: nplane planes n.x<=d in its own frame */
static inline double dot(const double*a,const double*b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}

static inline void edge(double*x,int a,int b,double L,double c){
  double d0=x[3*a]-x[3*b],d1=x[3*a+1]-x[3*b+1],d2=x[3*a+2]-x[3*b+2];
  double l=sqrt(d0*d0+d1*d1+d2*d2)+1e-12,s=-(l-L)/(l*(2+c)); d0*=s;d1*=s;d2*=s;
  x[3*a]+=d0;x[3*a+1]+=d1;x[3*a+2]+=d2;x[3*b]-=d0;x[3*b+1]-=d1;x[3*b+2]-=d2;
}
static inline void bend(double*x,int a,int b,int e,double c){
  for(int k=0;k<3;k++){double C=x[3*a+k]+x[3*e+k]-2*x[3*b+k],s=-C/(6+c);x[3*a+k]+=s;x[3*e+k]+=s;x[3*b+k]-=2*s;}
}
static inline void sample(const double*x,int i,int ty,int nx,double*q){
  int a=(ty&1)?1:0,b=(ty&2)?nx:0;for(int c=0;c<3;c++)q[c]=.25*(x[3*i+c]+x[3*(i+a)+c]+x[3*(i+b)+c]+x[3*(i+a+b)+c]);}
/* move a contact point by u through its nodes, momentum shared by weight */
static inline void spread(double*x,int i,int ty,int nx,const double*u){
  int a=(ty&1)?1:0,b=(ty&2)?nx:0;if(ty==0){for(int c=0;c<3;c++)x[3*i+c]+=u[c];return;}
  if(ty<3){int k=i+a+b;for(int c=0;c<3;c++){x[3*i+c]+=u[c];x[3*k+c]+=u[c];}return;}
  for(int c=0;c<3;c++){x[3*i+c]+=u[c];x[3*(i+1)+c]+=u[c];x[3*(i+nx)+c]+=u[c];x[3*(i+nx+1)+c]+=u[c];}}
/* pose: nstep*nbody*12 (R row major, p); planes: nbody*MAXP*4 ; out: nframe*n*3 */
int simulate(const Par*P,int nx,int ny,const double*x0,int nbody,const int*npl,const double*planes,
             int nstep,const double*pose,int every,double*out,double*fout){
  int n=nx*ny;double dt=P->dt;
  double*x=malloc(24*n),*o=malloc(24*n),*v=calloc(3*n,8);memcpy(x,x0,24*n);
  double *Lh=malloc(8*n),*Lv=malloc(8*n),*L1=malloc(8*n),*L2=malloc(8*n);
#define I(i,j) ((j)*nx+(i))
#define D(a,b) sqrt(pow(x0[3*(a)]-x0[3*(b)],2)+pow(x0[3*(a)+1]-x0[3*(b)+1],2)+pow(x0[3*(a)+2]-x0[3*(b)+2],2))
  for(int j=0;j<ny;j++)for(int i=0;i<nx;i++){int a=I(i,j);
    if(i+1<nx)Lh[a]=D(a,a+1); if(j+1<ny)Lv[a]=D(a,a+nx);
    if(i+1<nx&&j+1<ny){L1[a]=D(a,a+nx+1);L2[a]=D(a+1,a+nx);}}
  double cs=P->kst_c,ch=P->ksh_c,cb=P->kb_c;
  int maxpair=n*60,np=0;int*pa=malloc(4*maxpair),*pb=malloc(4*maxpair);
  int*head=malloc(4*65536),*next=malloc(4*n);
  double r=P->thick*0.5,mg=dt*dt*-9.81,dr=exp(-P->drag*dt);
  double margin=0.004;double*xl=malloc(24*n);int need=1;
  int maxc=n*8;Con*con=malloc(sizeof(Con)*maxc);double*tp=malloc(8*n);
  signed char*face=malloc((size_t)n*nbody*4);memset(face,-1,(size_t)n*nbody*4);
  double give[4]={0,0,0,0},T0[12*12];int f=0,asleep=0;
  for(int s=0;s<nstep;s++){
    if(s%every==0){memcpy(out+(size_t)f*3*n,x,24*n);f++;}
    /* sleeping: nothing touches the cloth and it is at rest */
    if(s%8==0){int near=0;for(int b=0;b<nbody;b++)if(pose[(size_t)s*nbody*12+12*b+11]<0.06)near=1;
      double vm2=0;if(!near)for(int i=0;i<3*n;i++)vm2=fmax(vm2,fabs(v[i]));
      asleep=!near&&(vm2<4e-3);if(asleep)memset(v,0,24*n);}
    if(asleep){memcpy(T0,pose+(size_t)(s+1<nstep?s+1:s)*nbody*12,sizeof(double)*12*nbody);continue;}
    memcpy(o,x,24*n);
    for(int i=0;i<n;i++){x[3*i]+=v[3*i]*dt*dr;x[3*i+1]+=v[3*i+1]*dt*dr;x[3*i+2]+=v[3*i+2]*dt*dr+mg;}
    /* inner forces, sweep direction alternates */
    int fw=s&1;
    for(int jj=0;jj<ny;jj++){int j=fw?jj:ny-1-jj;for(int ii=0;ii<nx;ii++){int i=fw?ii:nx-1-ii;int a=I(i,j);
      if(i+1<nx)edge(x,a,a+1,Lh[a],cs); if(j+1<ny)edge(x,a,a+nx,Lv[a],cs);
      if(i+1<nx&&j+1<ny){edge(x,a,a+nx+1,L1[a],ch);edge(x,a+1,a+nx,L2[a],ch);}
      if(i+2<nx)bend(x,a,a+1,a+2,cb); if(j+2<ny)bend(x,a,a+nx,a+2*nx,cb);}}
    /* self contact */
    if(!need){for(int i=0;i<3*n;i++)if(fabs(x[i]-xl[i])>margin*.28){need=1;break;}}
    if(need){need=0;memcpy(xl,x,24*n);np=0;double h=P->dself+margin,h2=h*h;
      memset(head,-1,4*65536);
#define CELL(q) ((int)floor((q)/h))
#define HH(a,b,c) ((unsigned)((a)*73856093^(b)*19349663^(c)*83492791)&65535)
      for(int i=0;i<n;i++){
        int c0=CELL(x[3*i]),c1=CELL(x[3*i+1]),c2=CELL(x[3*i+2]);
        for(int a=-1;a<2;a++)for(int b=-1;b<2;b++)for(int c=-1;c<2;c++)
          for(int k=head[HH(c0+a,c1+b,c2+c)];k>=0;k=next[k]){
            if(CELL(x[3*k])!=c0+a||CELL(x[3*k+1])!=c1+b||CELL(x[3*k+2])!=c2+c)continue;
            if(abs(i%nx-k%nx)<=2&&abs(i/nx-k/nx)<=2)continue;
            double d0=x[3*i]-x[3*k],d1=x[3*i+1]-x[3*k+1],d2=x[3*i+2]-x[3*k+2];
            if(d0*d0+d1*d1+d2*d2<h2&&np<maxpair){pa[np]=i;pb[np++]=k;}}
        unsigned q=HH(c0,c1,c2);next[i]=head[q];head[q]=i;}
    }
    double ds=P->dself;
    for(int k=0;k<np;k++){double*a=x+3*pa[k],*b=x+3*pb[k];double d[3]={a[0]-b[0],a[1]-b[1],a[2]-b[2]};
      double l2=dot(d,d);if(l2>=ds*ds)continue;double l=sqrt(l2)+1e-9,pen=ds-l;
      double q=.5*(pen>P->maxself?P->maxself:pen);double nn[3]={d[0]/l,d[1]/l,d[2]/l};
      double*oa=o+3*pa[k],*ob=o+3*pb[k];double t[3],tn;
      for(int c=0;c<3;c++)t[c]=(a[c]-oa[c])-(b[c]-ob[c]);tn=dot(t,nn);for(int c=0;c<3;c++)t[c]-=tn*nn[c];
      double tl=sqrt(dot(t,t))+1e-12,m=P->mu_self*2*q;double w=.5*(tl<m?1:m/tl);
      for(int c=0;c<3;c++){a[c]+=q*nn[c]-w*t[c];b[c]-=q*nn[c]-w*t[c];}}
    /* robot contact */
    /* the grip motor has a limited force: when the cloth between the pads pushes back harder, the fingers yield (give[]) */
    const double*Tc=pose+(size_t)(s+1<nstep?s+1:s)*nbody*12;double T[12*12];memcpy(T,Tc,sizeof(double)*12*nbody);
    if(s==0)memcpy(T0,pose,sizeof(double)*12*nbody);
    for(int b=0;b<nbody;b++)if(b%3<2)for(int c=0;c<3;c++)T[12*b+9+c]+=(b%3==0?1:-1)*give[b/3]*T[12*b+3*c+1];
    double fpad[4]={0,0,0,0};
    int nc=0;
    for(int b=0;b<nbody;b++){const double*A=T+12*b,*B=T0+12*b;const double*pl=planes+b*MAXP*4;
      if(A[11]>0.35)continue;
      double ff[3]={0,0,0};const double*bs=pl+4*(MAXP-1);double bc[3],br=(bs[3]+.02)*(bs[3]+.02); /* bounding ball */
      for(int c=0;c<3;c++)bc[c]=dot(A+3*c,bs)+A[9+c];
      /* contact points: nodes, edge middles and cell centres (type 0..3) */
      for(int i=0;i<n;i++){double*q0=x+3*i;double e0=q0[0]-bc[0],e1=q0[1]-bc[1],e2=q0[2]-bc[2];
       if(e0*e0+e1*e1+e2*e2>br){memset(face+((size_t)b*n+i)*4,-1,4);continue;}
       for(int ty=0;ty<4;ty++){if(((ty&1)&&i%nx==nx-1)||((ty&2)&&i/nx==ny-1))continue;
        double q[3];sample(x,i,ty,nx,q);double e[3]={q[0]-A[9],q[1]-A[10],q[2]-A[11]};
        
        double y[3];for(int c=0;c<3;c++)y[c]=A[c]*e[0]+A[3+c]*e[1]+A[6+c]*e[2];
        double best=-1e9;int bk=0;for(int k=0;k<npl[b];k++){double d=dot(pl+4*k,y)-pl[4*k+3];if(d>best){best=d;bk=k;if(d>r)break;}}
        signed char*K=face+((size_t)b*n+i)*4+ty;
        if(best>=r){*K=-1;continue;}
        /* a contact keeps the face it began on, so a squeezed point is not thrown out sideways */
        if(*K<0)*K=bk;else{double d=dot(pl+4* *K,y)-pl[4* *K+3];if(d>-P->keep){bk=*K;best=d;}else *K=bk;}
        if(r-best>P->dmax){*K=-1;continue;} /* the mesh lies across the thin finger: no meaningful contact side */
        double pen=r-best;if(pen>P->maxpush)pen=P->maxpush;
        const double*nl=pl+4*bk;if(nc>=maxc)continue;Con*c_=con+nc++;c_->i=i;c_->ty=ty;c_->b=b;c_->pen=pen;c_->mu=(b%3<2&&*K==0)?P->mu_finger:P->mu_out; /* face 0 of a finger is the rubber pad */
       
        for(int c=0;c<3;c++){double now=dot(A+3*c,y)+A[9+c],was=dot(B+3*c,y)+B[9+c];
          c_->n[c]=dot(A+3*c,nl);c_->m[c]=now-was;}
        double u[3];if(b%3<2&&*K==0)fpad[b/3]+=.5*pen;
        for(int c=0;c<3;c++){u[c]=pen*c_->n[c];ff[c]+=u[c];}spread(x,i,ty,nx,u);
      }}
      if(fout&&s%every==0)for(int c=0;c<3;c++)fout[(size_t)(f-1)*nbody*3+b*3+c]=ff[c]/(dt*dt);
    }
    for(int a=0;a<nbody/3;a++){double F=fpad[a]*P->pmass/(dt*dt);give[a]+=(F>P->grip_f?1:-1)*P->grip_v*dt;
      if(give[a]<0)give[a]=0;if(give[a]>.02)give[a]=.02;}
    memcpy(T0,T,sizeof(double)*12*nbody);
    /* table: normal part */
    for(int i=0;i<n;i++){double pen=r-x[3*i+2];tp[i]=0;if(pen>0){x[3*i+2]=r;tp[i]=pen>P->cap_table?P->cap_table:pen;}}
    /* Coulomb friction of the fingers, then of the table, on the resulting motion */
    for(int k=0;k<nc;k++){Con*c_=con+k;double q[3],p[3],t[3];sample(x,c_->i,c_->ty,nx,q);sample(o,c_->i,c_->ty,nx,p);
      for(int c=0;c<3;c++)t[c]=q[c]-p[c]-c_->m[c];
      double tn=dot(t,c_->n);for(int c=0;c<3;c++)t[c]-=tn*c_->n[c];
      double tl=sqrt(dot(t,t))+1e-15,m=c_->mu*c_->pen,w=tl<m?1:m/tl;for(int c=0;c<3;c++)t[c]*=-w;spread(x,c_->i,c_->ty,nx,t);}
    for(int i=0;i<n;i++){double*q=x+3*i;if(q[2]<r){tp[i]+=r-q[2];q[2]=r;}if(tp[i]<=0)continue;
      double t0=q[0]-o[3*i],t1=q[1]-o[3*i+1],tl=sqrt(t0*t0+t1*t1)+1e-15,m=P->mu_table*tp[i],w=tl<m?1:m/tl;q[0]-=w*t0;q[1]-=w*t1;}
    double vm=3.0*dt; 
    for(int i=0;i<n;i++){double*q=x+3*i,*p=o+3*i;double d[3]={q[0]-p[0],q[1]-p[1],q[2]-p[2]};
      double l=sqrt(dot(d,d));double k=l>vm?vm/l:1;for(int c=0;c<3;c++)v[3*i+c]=d[c]*k/dt;}
    /* inner friction of the material: neighbours exchange momentum in proportion to their relative velocity */
    double kd=P->visc*dt;if(kd>.2)kd=.2;
    if(kd>0)for(int j=0;j<ny;j++)for(int i=0;i<nx;i++){int a=I(i,j);
      if(i+1<nx)for(int c=0;c<3;c++){double w=kd*(v[3*a+c]-v[3*a+3+c]);v[3*a+c]-=w;v[3*a+3+c]+=w;}
      if(j+1<ny)for(int c=0;c<3;c++){double w=kd*(v[3*a+c]-v[3*(a+nx)+c]);v[3*a+c]-=w;v[3*(a+nx)+c]+=w;}}
  }
  free(x);free(con);free(tp);free(face);free(o);free(v);free(Lh);free(Lv);free(L1);free(L2);free(pa);free(pb);free(head);free(next);free(xl);
  return f;
}
/* triangles: screen verts (x,y,1/z), 5 attributes per vertex; attr buffer h*w*na, z buffer holds 1/z, id buffer */
void raster(int W,int H,int nt,const double*V,int na,const float*A,const int*id,float*zb,float*ab,int*ib){
  for(int t=0;t<nt;t++){const double*p=V+9*t;
    double x0=p[0],y0=p[1],x1=p[3],y1=p[4],x2=p[6],y2=p[7];
    double ar=(x1-x0)*(y2-y0)-(x2-x0)*(y1-y0);if(fabs(ar)<1e-9||p[2]<=0||p[5]<=0||p[8]<=0)continue;
    double mnx=fmin(x0,fmin(x1,x2)),mxx=fmax(x0,fmax(x1,x2)),mny=fmin(y0,fmin(y1,y2)),mxy=fmax(y0,fmax(y1,y2));
    if(mxx<0||mxy<0||mnx>W-1||mny>H-1)continue;
    int a=(int)ceil(fmax(mnx,0)),b=(int)floor(fmin(mxx,W-1)),c=(int)ceil(fmax(mny,0)),d=(int)floor(fmin(mxy,H-1));
    for(int y=c;y<=d;y++)for(int x=a;x<=b;x++){
      double w1=((x-x0)*(y2-y0)-(x2-x0)*(y-y0))/ar,w2=((x1-x0)*(y-y0)-(x-x0)*(y1-y0))/ar,w0=1-w1-w2;
      if(w0<0||w1<0||w2<0)continue;double iz=w0*p[2]+w1*p[5]+w2*p[8];int q=y*W+x;
      if(iz<=zb[q])continue;zb[q]=iz;ib[q]=id[t];
      double u0=w0*p[2]/iz,u1=w1*p[5]/iz,u2=w2*p[8]/iz;const float*at=A+3*na*t;
      for(int k=0;k<na;k++)ab[q*na+k]=u0*at[k]+u1*at[na+k]+u2*at[2*na+k];}}
}
