// Elastic ribbon (closed loop, N columns x R rows of equal-mass particles) as a thin shell, small-step XPBD.
// The loop is cut into 4 equal segments that are swept at the same time (SIMD lanes); N must be a multiple of 8.
// Forces on the ribbon: gravity, air drag, stretch/shear/width springs, dihedral bending, contact with Coulomb friction. Nothing else.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef double D;
typedef struct{ int type; D tr[12]; D mu; int nl; D lv[12][5]; } Col;
// type 0: half space  n=lv[0][0..2], offset lv[0][3]  (static)
// type 1: pillar along +x: lv[0]={x_front,y,z}, lv[1]={r_shaft,r_cap,cap_thickness}  (static)
// type 2: box in the collider frame: lv[0]={x0,x1,y0,y1,z0}, lv[1][0]=z1
// type 3: finger in the collider frame: nl levels (z descending; x0,x1,y0,y1)
static inline D dot(const D*a,const D*b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
static inline void cross(const D*a,const D*b,D*c){c[0]=a[1]*b[2]-a[2]*b[1];c[1]=a[2]*b[0]-a[0]*b[2];c[2]=a[0]*b[1]-a[1]*b[0];}
static inline void sub(const D*a,const D*b,D*c){c[0]=a[0]-b[0];c[1]=a[1]-b[1];c[2]=a[2]-b[2];}

// signed penetration (>0 inside, expanded by t) and outward normal for a point in the collider's own frame
static D pen_box(const D*q,const D*b0,D z1,D t,D*n){
  D d[6]={q[0]-(b0[0]-t),(b0[1]+t)-q[0],q[1]-(b0[2]-t),(b0[3]+t)-q[1],q[2]-(b0[4]-t),(z1+t)-q[2]};int m=0;
  for(int i=0;i<6;i++){if(d[i]<=0)return 0;if(d[i]<d[m])m=i;}
  n[0]=n[1]=n[2]=0;n[m/2]=(m&1)?1:-1;return d[m];
}
static D pen_finger(const D*q,const Col*c,D t,D*n){
  int L=c->nl;D ztop=c->lv[0][0],zb=c->lv[L-1][0];
  if(q[2]>ztop+t||q[2]<zb-t)return 0;
  D z=q[2]>ztop?ztop:(q[2]<zb?zb:q[2]);int i=0;while(i<L-2&&z<c->lv[i+1][0])i++;
  const D*a=c->lv[i],*b=c->lv[i+1];D w=(a[0]-z)/(a[0]-b[0]);
  D f[4],s[4];for(int k=0;k<4;k++){f[k]=a[k+1]*(1-w)+b[k+1]*w;s[k]=(a[k+1]-b[k+1])/(a[0]-b[0]);}  // s = d f / d z
  D d[5];
  for(int k=0;k<2;k++){ // axis x,y
    d[2*k]  =(q[k]-f[2*k])/sqrt(1+s[2*k]*s[2*k])+t;
    d[2*k+1]=(f[2*k+1]-q[k])/sqrt(1+s[2*k+1]*s[2*k+1])+t;}
  d[4]=q[2]-zb+t; int m=0;
  for(int k=0;k<5;k++){if(d[k]<=0)return 0;if(d[k]<d[m])m=k;}
  if(m==4){n[0]=n[1]=0;n[2]=-1;return d[4];}
  int ax=m/2,hi=m&1;D q_=1/sqrt(1+s[m]*s[m]);n[0]=n[1]=n[2]=0;n[ax]=(hi?1:-1)*q_;n[2]=(hi?-1:1)*s[m]*q_;return d[m];
}
static D pen_pillar(const D*p,const Col*c,D t,D*n){
  D x=p[0]-c->lv[0][0],y=p[1]-c->lv[0][1],z=p[2]-c->lv[0][2],rs=c->lv[1][0],rc=c->lv[1][1],h=c->lv[1][2],r=sqrt(y*y+z*z)+1e-12;
  if(x<-t||r>rc+t)return 0;
  D ny=y/r,nz=z/r;
  if(x<h+t){ D dr=rc+t-r,df=x+t,db=h+t-x; // cap
    if(r>rs+t*0.999){ if(dr<=df&&dr<=db){n[0]=0;n[1]=ny;n[2]=nz;return dr;} if(df<db){n[0]=-1;n[1]=n[2]=0;return df;} n[0]=1;n[1]=n[2]=0;return db;}
    if(x<h*0.5){ n[0]=-1;n[1]=n[2]=0;return df;} }
  if(r<rs+t){n[0]=0;n[1]=ny;n[2]=nz;return rs+t-r;}
  return 0;
}
typedef double V __attribute__((vector_size(32)));
typedef long long I4 __attribute__((vector_size(32)));
typedef struct{V x,y,z;} V3;
static inline V set1(D a){V r={a,a,a,a};return r;}
static inline V vsqrt(V a){V r;for(int i=0;i<4;i++)r[i]=sqrt(a[i]);return r;}
static inline V sel(I4 m,V a,V b){return (V)(((I4)a&m)|((I4)b&~m));}
static inline V vabs(V a){return (V)((I4)a&0x7fffffffffffffffLL);}
static inline V up(V a){return __builtin_shuffle(a,(I4){1,2,3,0});}   // segment l -> l+1
static inline V dn(V a){return __builtin_shuffle(a,(I4){3,0,1,2});}
static inline V3 sub3(V3 a,V3 b){return (V3){a.x-b.x,a.y-b.y,a.z-b.z};}
static inline V dot3(V3 a,V3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static inline V3 cr3(V3 a,V3 b){return (V3){a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
static inline V3 mul3(V3 a,V s){return (V3){a.x*s,a.y*s,a.z*s};}
static inline V3 add3(V3 a,V3 b){return (V3){a.x+b.x,a.y+b.y,a.z+b.z};}
static inline V vatan2(V y,V x){ // error < 1e-7
  V ax=vabs(x),ay=vabs(y);I4 sw=ay>ax;V n=sel(sw,ax,ay),d=sel(sw,ay,ax)+1e-300,t=n/d;
  I4 big=t>0.4142135623730950;V t2=sel(big,(t-1)/(t+1),t),z=t2*t2;
  V p=t2*(1+z*(-1./3+z*(1./5+z*(-1./7+z*(1./9+z*(-1./11+z*(1./13+z*(-1./15+z*(1./17)))))))));
  p=sel(big,p+M_PI/4,p);p=sel(sw,M_PI/2-p,p);p=sel(x<0,M_PI-p,p);return sel(y<0,-p,p);
}
typedef struct{int M,R;V3*p;} Sheet;   // p[r*M+k]
static inline V3 get(const Sheet*s,int k,int r){int M=s->M;if(k<0){V3 a=s->p[r*M+k+M];return (V3){dn(a.x),dn(a.y),dn(a.z)};}if(k>=M){V3 a=s->p[r*M+k-M];return (V3){up(a.x),up(a.y),up(a.z)};}return s->p[r*M+k];}
static inline void put(Sheet*s,int k,int r,V3 a){int M=s->M;if(k<0){s->p[r*M+k+M]=(V3){up(a.x),up(a.y),up(a.z)};return;}if(k>=M){s->p[r*M+k-M]=(V3){dn(a.x),dn(a.y),dn(a.z)};return;}s->p[r*M+k]=a;}
static inline V dih(V3 p0,V3 p1,V3 p2,V3 p3,V3*g){ // hinge p0-p1, wings p2,p3; angle and gradients
  V3 e=sub3(p1,p0),a=sub3(p2,p0),b=sub3(p3,p0),n1=cr3(e,a),n2=cr3(b,e),c=sub3(p2,p1),d=sub3(p3,p1);
  V l=vsqrt(dot3(e,e)),il=1/(l+1e-12),q1=1/(dot3(n1,n1)+1e-22),q2=1/(dot3(n2,n2)+1e-22);
  V th=vatan2(dot3(cr3(n1,n2),e)*il,dot3(n1,n2));
  V u0=dot3(c,e)*il*q1,u1=dot3(d,e)*il*q2,w0=-dot3(a,e)*il*q1,w1=-dot3(b,e)*il*q2;
  g[2]=mul3(n1,-l*q1);g[3]=mul3(n2,-l*q2);
  g[0]=(V3){-(u0*n1.x+u1*n2.x),-(u0*n1.y+u1*n2.y),-(u0*n1.z+u1*n2.z)};g[1]=(V3){-(w0*n1.x+w1*n2.x),-(w0*n1.y+w1*n2.y),-(w0*n1.z+w1*n2.z)};
  return th;
}
typedef struct{int k0,r0,k1,r1;V l,a;} Spr;            // spring, a = compliance/h^2
typedef struct{int k[4],r[4];V th,a,tm,y;} Hin;        // hinge: th elastic rest angle; tm rest angle of the share with internal friction, y its yield angle
/* par: 0 h, 1 gravity, 2 air drag (1/s), 3 node mass, 4 k_long, 5 k_width, 6 k_shear (N/m per spring), 7 plate rigidity (J), 8 half thickness,
        9 internal viscosity (1/s), 10 self contact distance, 11 bending damping (s), 12 share of the start curvature kept as rest shape,
        13/14 stiffness of the hinges along the band / on the cell diagonals relative to those across it,
        15 share of the bending stiffness that acts through internal friction, 16 its creep time (s), 17 its yield curvature (1/m);
           this share is preloaded so that the lying start shape is in equilibrium
   poses: ncol x nt x 12 (row-major 3x4 collider->board) sampled every dtp. out: nframes x n x 3 at times tf. */
int band_sim(int N,int R,const D*x0,const D*xrest,const D*par,int ncol,const int32_t*ctype,const int32_t*cnl,const D*clv,const D*cmu,
             int nt,D dtp,const D*poses,int nf,const D*tf,D tstart,D*out,D*stat){
  int n=N*R,M=N/4;D h=par[0],g=par[1],m=par[3],im=1/m,th=par[8],h2=h*h,ih=1/h;
  if(N%8)return -1;
  D*x=malloc(n*24),*v=calloc(n*3,8),*p=malloc(n*24);memcpy(x,x0,n*24);
  Sheet P={M,R,aligned_alloc(32,n/4*sizeof(V3))},X0={M,R,aligned_alloc(32,n/4*sizeof(V3))},W={M,R,aligned_alloc(32,n/4*sizeof(V3))},Q={M,R,aligned_alloc(32,n/4*sizeof(V3))};
  #define LOAD(S,a) for(int r_=0;r_<R;r_++)for(int k_=0;k_<M;k_++){V3 q_;for(int l_=0;l_<4;l_++){const D*b_=(a)+3*((l_*M+k_)*R+r_);q_.x[l_]=b_[0];q_.y[l_]=b_[1];q_.z[l_]=b_[2];}(S).p[r_*M+k_]=q_;}
  #define STORE(S,a) for(int r_=0;r_<R;r_++)for(int k_=0;k_<M;k_++){V3 q_=(S).p[r_*M+k_];for(int l_=0;l_<4;l_++){D*b_=(a)+3*((l_*M+k_)*R+r_);b_[0]=q_.x[l_];b_[1]=q_.y[l_];b_[2]=q_.z[l_];}}
  LOAD(Q,xrest)
  // springs: along, across, both diagonals of every cell
  Spr*S=aligned_alloc(32,(size_t)M*R*4*sizeof(Spr));int ns=0;
  #define ADDS(ka,ra,kb,rb,K) {V3 d_=sub3(get(&Q,ka,ra),get(&Q,kb,rb));S[ns].k0=ka;S[ns].r0=ra;S[ns].k1=kb;S[ns].r1=rb;S[ns].l=vsqrt(dot3(d_,d_));S[ns].a=set1(1/((K)*h2));ns++;}
  for(int pr=0;pr<2;pr++)for(int k=pr;k<M;k+=2)for(int r=0;r<R;r++)ADDS(k,r,k+1,r,par[4]*((r==0||r==R-1)?.5:1))
  for(int k=0;k<M;k++)for(int r=0;r+1<R;r++){ADDS(k,r,k,r+1,par[5]) ADDS(k,r,k+1,r+1,par[6]) ADDS(k,r+1,k+1,r,par[6])}
  // hinges on every inner edge of the triangulation (cells split along alternating diagonals)
  Hin*H=aligned_alloc(32,(size_t)M*R*3*sizeof(Hin));int nh=0;
  #define ADDH(ka,ra,kb,rb,kc,rc,kd,rd,F) {Hin*q=H+nh++;int kk[4]={ka,kb,kc,kd},rr[4]={ra,rb,rc,rd};memcpy(q->k,kk,16);memcpy(q->r,rr,16);V3 g_[4],a=get(&Q,ka,ra),b=get(&Q,kb,rb),c=get(&Q,kc,rc),d=get(&Q,kd,rd);\
     q->tm=dih(a,b,c,d,g_);q->th=par[12]*q->tm;if(par[15]>0)q->tm*=1+(1-par[15])/par[15]*(1-par[12]);V3 e=sub3(b,a),c1=cr3(e,sub3(c,a)),c2=cr3(e,sub3(d,a));V A=.5*(vsqrt(dot3(c1,c1))+vsqrt(dot3(c2,c2)));q->y=par[17]*A/vsqrt(dot3(e,e));q->a=A/(par[7]*(F)*3*dot3(e,e)*h2);}
  for(int k=0;k<M;k++)for(int r=0;r+1<R;r++){int ev=((k+r)&1)==0,el=((k-1+r)&1)==0;
    if(ev)ADDH(k,r,k+1,r+1,k+1,r,k,r+1,par[14]) else ADDH(k+1,r,k,r+1,k+1,r+1,k,r,par[14])
    if(el){if(ev)ADDH(k,r,k,r+1,k-1,r,k+1,r+1,1) else ADDH(k,r,k,r+1,k-1,r,k+1,r,1)} else {if(ev)ADDH(k,r,k,r+1,k-1,r+1,k+1,r+1,1) else ADDH(k,r,k,r+1,k-1,r+1,k+1,r,1)}
    if(r>0){int ed=((k+r-1)&1)==0,kc=ed?k:k+1;if(ev)ADDH(k,r,k+1,r,kc,r-1,k+1,r+1,par[13]) else ADDH(k,r,k+1,r,kc,r-1,k,r+1,par[13])}
  }
  Col*C=calloc(ncol,sizeof(Col));
  for(int c=0;c<ncol;c++){C[c].type=ctype[c];C[c].nl=cnl[c];C[c].mu=cmu[c];memcpy(C[c].lv,clv+60*c,60*8);}
  D*T0=malloc(ncol*96),*T1=malloc(ncol*96),*cc=malloc(ncol*24),*cr=malloc(ncol*8);
  for(int c=0;c<ncol;c++){D lo[3]={1e9,1e9,1e9},hi[3]={-1e9,-1e9,-1e9};  // bounding spheres
    if(C[c].type==2){D*b=C[c].lv[0];lo[0]=b[0];hi[0]=b[1];lo[1]=b[2];hi[1]=b[3];lo[2]=b[4];hi[2]=C[c].lv[1][0];}
    if(C[c].type==3)for(int l=0;l<C[c].nl;l++){D*b=C[c].lv[l];lo[0]=fmin(lo[0],b[1]);hi[0]=fmax(hi[0],b[2]);lo[1]=fmin(lo[1],b[3]);hi[1]=fmax(hi[1],b[4]);lo[2]=fmin(lo[2],b[0]);hi[2]=fmax(hi[2],b[0]);}
    D s=0;for(int k=0;k<3;k++){cc[3*c+k]=(lo[k]+hi[k])/2;s+=(hi[k]-lo[k])*(hi[k]-lo[k])/4;}cr[c]=sqrt(s)+th+1e-3;}
  int*cand=malloc(sizeof(int)*ncol*n),*nc=calloc(ncol,sizeof(int));
  int*pairs=malloc(sizeof(int)*2*200000),np=0;D sd=par[10],bd=par[11]/h;
  D t=tstart,drag=exp(-par[2]*h);long step=0;int f=0;
  #define POSE(tt,T) {D s=(tt)/dtp;if(s<0)s=0;if(s>nt-1.000001)s=nt-1.000001;int k0=(int)s;D w=s-k0;for(int c=0;c<ncol;c++){const D*A=poses+12*(c*(long)nt+k0),*B=A+12;for(int k=0;k<12;k++)T[12*c+k]=A[k]*(1-w)+B[k]*w;}}
  POSE(t,T0)
  V vim=set1(im);D rs=par[15],rl=par[16]>0?1-exp(-h/par[16]):0;
  while(f<nf){
    while(f<nf&&t>=tf[f]-h*.5){memcpy(out+3L*n*f,x,n*24);f++;}
    if(f>=nf)break;
    POSE(t+h,T1)
    for(int i=0;i<n;i++){v[3*i+2]-=g*h;for(int k=0;k<3;k++){v[3*i+k]*=drag;p[3*i+k]=x[3*i+k]+h*v[3*i+k];}}
    LOAD(P,p) LOAD(X0,x)
    for(int q=0;q<ns;q++){Spr*s=S+q;V3 a=get(&P,s->k0,s->r0),b=get(&P,s->k1,s->r1),d=sub3(a,b);V l=vsqrt(dot3(d,d));V u=-(l-s->l)/(2*vim+s->a)*vim/l;V3 w=mul3(d,u);put(&P,s->k0,s->r0,add3(a,w));put(&P,s->k1,s->r1,sub3(b,w));}
    for(int q=0;q<nh;q++){Hin*s=H+q;V3 a[4],gg[4];for(int k=0;k<4;k++)a[k]=get(&P,s->k[k],s->r[k]);
      V tc=dih(a[0],a[1],a[2],a[3],gg),dm=tc-s->tm;dm=sel(dm>M_PI,dm-2*M_PI,dm);dm=sel(dm<-M_PI,dm+2*M_PI,dm);V sl=sel(dm>s->y,dm-s->y,sel(dm<-s->y,dm+s->y,set1(0)))+rl*dm;dm-=sl;s->tm+=sl; // internal friction: slides beyond the yield angle, creeps slowly
      V e=tc-s->th;e=sel(e>M_PI,e-2*M_PI,e);e=sel(e<-M_PI,e+2*M_PI,e);e=(1-rs)*e+rs*dm;
      V w=set1(0),cd=set1(0);for(int k=0;k<4;k++){w+=dot3(gg[k],gg[k]);if(bd>0)cd+=dot3(gg[k],sub3(a[k],get(&X0,s->k[k],s->r[k])));}
      V l=-(e+bd*cd)/((1+bd)*w*vim+s->a)*vim;
      for(int k=0;k<4;k++)put(&P,s->k[k],s->r[k],add3(a[k],mul3(gg[k],l)));}
    STORE(P,p)
    if(sd>0){ // strands of the band against each other
      if(step%50==0){np=0;D lim=(sd+.004)*(sd+.004);for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){int di=abs(i/R-j/R);if(di>N/2)di=N-di;if(di<4)continue;D d[3];sub(x+3*i,x+3*j,d);if(dot(d,d)<lim&&np<199999){pairs[2*np]=i;pairs[2*np+1]=j;np++;}}}
      for(int q=0;q<np;q++){D*a=p+3*pairs[2*q],*b=p+3*pairs[2*q+1],d[3];sub(a,b,d);D l2=dot(d,d);if(l2<sd*sd&&l2>1e-14){D l=sqrt(l2),s=.15*(sd-l)/l;for(int k=0;k<3;k++){a[k]+=s*d[k];b[k]-=s*d[k];}}}}
    // contact + friction. Candidate lists are refreshed every 8 steps with a 6 mm margin.
    if(step%8==0)for(int c=0;c<ncol;c++){nc[c]=0;const D*A=T1+12*c;D ctr[3],lim=(cr[c]+.006)*(cr[c]+.006);int ty=C[c].type,*L=cand+c*n;
      for(int k=0;k<3;k++)ctr[k]=A[4*k]*cc[3*c]+A[4*k+1]*cc[3*c+1]+A[4*k+2]*cc[3*c+2]+A[4*k+3];
      for(int i=0;i<n;i++){const D*a=p+3*i;int in;
        if(ty>=2){D d[3];sub(a,ctr,d);in=dot(d,d)<lim;}
        else if(ty==0)in=C[c].lv[0][3]+th+.006>dot(a,C[c].lv[0]);
        else {D y=a[1]-C[c].lv[0][1],z=a[2]-C[c].lv[0][2],q=C[c].lv[1][1]+th+.006;in=a[0]>C[c].lv[0][0]-.008&&y*y+z*z<q*q;}
        if(in)L[nc[c]++]=i;}}
    for(int c=0;c<ncol;c++){ Col*K=C+c;const D*A=T1+12*c,*B=T0+12*c;
      for(int u=0;u<nc[c];u++){int i=cand[c*n+u];D*a=p+3*i,nn[3],nw[3],pn=0,prev[3]={0,0,0};
        if(K->type>=2){
          D e[3]={a[0]-A[3],a[1]-A[7],a[2]-A[11]},q[3];for(int k=0;k<3;k++)q[k]=A[k]*e[0]+A[4+k]*e[1]+A[8+k]*e[2];
          pn=K->type==2?pen_box(q,K->lv[0],K->lv[1][0],th,nn):pen_finger(q,K,th,nn);if(pn<=0)continue;
          for(int k=0;k<3;k++){nw[k]=A[4*k]*nn[0]+A[4*k+1]*nn[1]+A[4*k+2]*nn[2];
            prev[k]=a[k]-(B[4*k]*q[0]+B[4*k+1]*q[1]+B[4*k+2]*q[2]+B[4*k+3]);} // motion of the body surface at this point during the step
        }else if(K->type==0){pn=K->lv[0][3]+th-dot(a,K->lv[0]);if(pn<=0)continue;for(int k=0;k<3;k++)nw[k]=K->lv[0][k];}
        else {pn=pen_pillar(a,K,th,nw);if(pn<=0)continue;}
        if(pn>.002)pn=.002; // limit push-out speed
        for(int k=0;k<3;k++)a[k]+=pn*nw[k];
        // Coulomb friction: remove the slip relative to the body, at most mu x normal push
        D d[3];for(int k=0;k<3;k++)d[k]=a[k]-x[3*i+k]-prev[k];D dn_=dot(d,nw);for(int k=0;k<3;k++)d[k]-=dn_*nw[k];
        D l=sqrt(dot(d,d)),lim=K->mu*pn,s=l<=lim?1:lim/l;for(int k=0;k<3;k++)a[k]-=s*d[k];
      }}
    for(int i=0;i<3*n;i++){v[i]=(p[i]-x[i])*ih;x[i]=p[i];}
    // material damping along the springs (keeps momentum and angular momentum)
    D vs=par[9]*h;if(vs>0){LOAD(W,v) LOAD(P,x) V vv=set1(vs);for(int q=0;q<ns;q++){Spr*s=S+q;V3 a=get(&W,s->k0,s->r0),b=get(&W,s->k1,s->r1),e=sub3(get(&P,s->k0,s->r0),get(&P,s->k1,s->r1)),d=mul3(e,vv*dot3(sub3(a,b),e)/dot3(e,e));put(&W,s->k0,s->r0,sub3(a,d));put(&W,s->k1,s->r1,add3(b,d));}STORE(W,v)}
    D*tmp=T0;T0=T1;T1=tmp;t+=h;step++;
    if(!(x[0]==x[0]))break;
  }
  if(stat)stat[0]=step;
  free(x);free(v);free(p);free(P.p);free(X0.p);free(W.p);free(Q.p);free(S);free(H);free(C);free(T0);free(T1);free(cc);free(cr);free(cand);free(nc);free(pairs);
  return f;
}
