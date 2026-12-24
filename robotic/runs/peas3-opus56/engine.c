// Discrete-element engine for the peas + a small ray-cast rasteriser.
// Peas = spheres with normal spring-dashpot, Coulomb friction with tangential spring, and rolling friction.
// Rigid surfaces = thin triangles. Static ones: box, tray, table. Moving ones: the scoop, whose pose is prescribed.
// The ONLY forces on a pea: gravity, contacts with peas, contacts with triangles, light air drag.
#include <math.h>
#include <stdlib.h>
#include <string.h>
typedef double R;
typedef struct{R x,y,z;}V;
static inline V v3(R a,R b,R c){V r={a,b,c};return r;}
static inline V add(V a,V b){return v3(a.x+b.x,a.y+b.y,a.z+b.z);}
static inline V sub(V a,V b){return v3(a.x-b.x,a.y-b.y,a.z-b.z);}
static inline V mul(V a,R s){return v3(a.x*s,a.y*s,a.z*s);}
static inline R dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static inline V cross(V a,V b){return v3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
#define NW 6
typedef struct{int key;V t,r;}WH;
typedef struct{
  int n,ns; R dt,k,rho,g;
  R mu_pp,mu_w,mu_s,mur,murw,zeta,drag; // friction pea-pea, box/tray, scoop; rolling pea-pea, wall
  V *x,*v,*w,*f,*q,*x0; R *r,*m;
  int nt; V *T0,*T; int *surf,*mov;       // triangles (3 vertices), surface id, 1 = scoop
  V *blo,*bhi,*N; // bounds, unit normal
  int *start,*pj; V *pt,*pr; char *act; int np,cap; // half pair list with history
  int *cw,*ncw; WH *wh;
  R skin,moved,smoved; int fresh; long rebuilds; R vs,tw; float*rest; char*slp; long awake; int*L,nL,dirty; // L: peas that need work; sleeping: speed limit, time
}S;
static void setn(S*s,int t){V*T=s->T+3*t;V n=cross(sub(T[1],T[0]),sub(T[2],T[0]));s->N[t]=mul(n,1/sqrt(dot(n,n)));}
S* dem_new(int n,const R*x,const R*r,R rho,int nt,const R*T,const int*surf,const int*mov,const R*par){
  S*s=calloc(1,sizeof(S)); s->n=n;s->nt=nt;s->rho=rho;s->g=9.81;
  s->dt=par[0];s->k=par[1];s->mu_pp=par[2];s->mu_w=par[3];s->mu_s=par[4];s->mur=par[5];s->murw=par[6];s->zeta=par[7];s->drag=par[8];s->skin=par[9];s->vs=par[10];s->tw=par[11];s->rest=calloc(n,sizeof(float));s->slp=calloc(n,1);s->L=calloc(n,4);
  s->x=calloc(n,sizeof(V));s->v=calloc(n,sizeof(V));s->w=calloc(n,sizeof(V));s->f=calloc(n,sizeof(V));s->q=calloc(n,sizeof(V));s->x0=calloc(n,sizeof(V));
  s->r=calloc(n,sizeof(R));s->m=calloc(n,sizeof(R));
  for(int i=0;i<n;i++){s->x[i]=v3(x[3*i],x[3*i+1],x[3*i+2]);s->r[i]=r[i];s->m[i]=rho*4./3*M_PI*r[i]*r[i]*r[i];}
  s->T0=malloc(3*nt*sizeof(V));s->T=malloc(3*nt*sizeof(V));memcpy(s->T0,T,3*nt*sizeof(V));memcpy(s->T,T,3*nt*sizeof(V));
  s->surf=malloc(nt*4);s->mov=malloc(nt*4);memcpy(s->surf,surf,nt*4);memcpy(s->mov,mov,nt*4);
  s->N=malloc(nt*sizeof(V));for(int t=0;t<nt;t++)setn(s,t);s->blo=malloc(nt*sizeof(V));s->bhi=malloc(nt*sizeof(V));
  s->start=calloc(n+1,4);s->cap=n*16;s->pj=malloc(s->cap*4);s->pt=calloc(s->cap,sizeof(V));s->pr=calloc(s->cap,sizeof(V));
  s->cw=malloc(n*12*4);s->ncw=calloc(n,4);s->wh=calloc(n*NW,sizeof(WH));for(int i=0;i<n*NW;i++)s->wh[i].key=-1;
  return s;}
void dem_free(S*s){free(s->x);free(s->v);free(s->w);free(s->f);free(s->q);free(s->x0);free(s->r);free(s->m);free(s->T0);free(s->T);free(s->surf);free(s->mov);free(s->blo);free(s->N);free(s->bhi);free(s->start);free(s->pj);free(s->pt);free(s->pr);free(s->cw);free(s->ncw);free(s->wh);free(s->rest);free(s->slp);free(s->L);free(s);}
void dem_get(S*s,R*x,R*v){memcpy(x,s->x,s->n*sizeof(V));memcpy(v,s->v,s->n*sizeof(V));}
static V closest(V p,V a,V b,V c){ // closest point on a triangle (Ericson)
  V ab=sub(b,a),ac=sub(c,a),ap=sub(p,a);R d1=dot(ab,ap),d2=dot(ac,ap);if(d1<=0&&d2<=0)return a;
  V bp=sub(p,b);R d3=dot(ab,bp),d4=dot(ac,bp);if(d3>=0&&d4<=d3)return b;
  R vc=d1*d4-d3*d2;if(vc<=0&&d1>=0&&d3<=0)return add(a,mul(ab,d1/(d1-d3)));
  V cp=sub(p,c);R d5=dot(ab,cp),d6=dot(ac,cp);if(d6>=0&&d5<=d6)return c;
  R vb=d5*d2-d1*d6;if(vb<=0&&d2>=0&&d6<=0)return add(a,mul(ac,d2/(d2-d6)));
  R va=d3*d6-d5*d4;if(va<=0&&d4-d3>=0&&d5-d6>=0)return add(b,mul(sub(c,b),(d4-d3)/((d4-d3)+(d5-d6))));
  R q=1/(va+vb+vc);return add(a,add(mul(ab,vb*q),mul(ac,vc*q)));}
static void rebuild(S*s){
  int n=s->n;R rm=0;V lo=s->x[0],hi=lo;s->rebuilds++;
  for(int i=0;i<n;i++){V p=s->x[i];if(s->r[i]>rm)rm=s->r[i];
    lo.x=fmin(lo.x,p.x);lo.y=fmin(lo.y,p.y);lo.z=fmin(lo.z,p.z);hi.x=fmax(hi.x,p.x);hi.y=fmax(hi.y,p.y);hi.z=fmax(hi.z,p.z);}
  R h=2*rm+s->skin;int nx=(hi.x-lo.x)/h+1,ny=(hi.y-lo.y)/h+1,nz=(hi.z-lo.z)/h+1;
  int*head=malloc((size_t)nx*ny*nz*4),*nxt=malloc(n*4);memset(head,-1,(size_t)nx*ny*nz*4);
#define CX(p) ((int)(((p).x-lo.x)/h))
#define CY(p) ((int)(((p).y-lo.y)/h))
#define CZ(p) ((int)(((p).z-lo.z)/h))
  for(int i=n-1;i>=0;i--){int c=(CZ(s->x[i])*ny+CY(s->x[i]))*nx+CX(s->x[i]);nxt[i]=head[c];head[c]=i;}
  int*st=malloc((n+1)*4),cap=n*16,np=0;int*pj=malloc(cap*4);V*pt=malloc(cap*sizeof(V)),*pr=malloc(cap*sizeof(V));
  for(int i=0;i<n;i++){st[i]=np;V p=s->x[i];int a=CX(p),b=CY(p),c=CZ(p);
    for(int kz=c?c-1:0;kz<=c+1&&kz<nz;kz++)for(int ky=b?b-1:0;ky<=b+1&&ky<ny;ky++)for(int kx=a?a-1:0;kx<=a+1&&kx<nx;kx++)
      for(int j=head[(kz*ny+ky)*nx+kx];j>=0;j=nxt[j])if(j>i){V d=sub(s->x[j],p);R l=s->r[i]+s->r[j]+s->skin;if(dot(d,d)<l*l){
        if(np==cap){cap*=2;pj=realloc(pj,cap*4);pt=realloc(pt,cap*sizeof(V));pr=realloc(pr,cap*sizeof(V));}
        pj[np]=j;pt[np]=pr[np]=v3(0,0,0);
        for(int q=s->start[i];q<s->start[i+1];q++)if(s->pj[q]==j){pt[np]=s->pt[q];pr[np]=s->pr[q];break;}
        np++;}}
    s->x0[i]=p;}
  st[n]=np;free(s->start);free(s->pj);free(s->pt);free(s->pr);free(head);free(nxt);s->start=st;s->pj=pj;s->pt=pt;s->pr=pr;s->cap=cap;s->np=np;
  R mg=rm+s->skin;
  for(int t=0;t<s->nt;t++){V*T=s->T+3*t;
    s->blo[t]=v3(fmin(T[0].x,fmin(T[1].x,T[2].x))-mg,fmin(T[0].y,fmin(T[1].y,T[2].y))-mg,fmin(T[0].z,fmin(T[1].z,T[2].z))-mg);
    s->bhi[t]=v3(fmax(T[0].x,fmax(T[1].x,T[2].x))+mg,fmax(T[0].y,fmax(T[1].y,T[2].y))+mg,fmax(T[0].z,fmax(T[1].z,T[2].z))+mg);}
  for(int i=0;i<n;i++){V p=s->x[i];int c=0;
    for(int t=0;t<s->nt&&c<12;t++){V a=s->blo[t],b=s->bhi[t];if(p.x<a.x||p.x>b.x||p.y<a.y||p.y>b.y||p.z<a.z||p.z>b.z)continue;
      V d=sub(p,closest(p,s->T[3*t],s->T[3*t+1],s->T[3*t+2]));R l=s->r[i]+s->skin;if(dot(d,d)<l*l)s->cw[12*i+c++]=t;}
    s->ncw[i]=c;}
  s->moved=s->smoved=0;}
// contact law. nn: unit normal pointing to the pea "i"; returns force on i in F, torque part in tq (= friction force) and rolling torque
static inline void law(S*s,R d,V nn,V vr,V wr,R meff,R reff,R mu,R mur,V*ht,V*hr,V*F,V*Ft,V*Mr){
  R k=s->k,c=2*s->zeta*sqrt(meff*k),vn=dot(vr,nn),fn=k*d-c*vn;if(fn<0)fn=0;
  R kt=.5*k,ct=.7*c;V vt=sub(vr,mul(nn,vn));
  V h=sub(*ht,mul(nn,dot(*ht,nn)));h=add(h,mul(vt,s->dt));
  V ft=sub(mul(h,-kt),mul(vt,ct));R l2=dot(ft,ft),lim=mu*fn;
  if(l2>lim*lim){R q=lim/sqrt(l2);ft=mul(ft,q);h=mul(ft,-1/kt);}
  *ht=h;
  R kr=.5*kt*reff*reff*2,cr=.1*ct*reff*reff;V wt=sub(wr,mul(nn,dot(wr,nn)));
  V g=add(*hr,mul(wt,s->dt));V M=sub(mul(g,-kr),mul(wt,cr));l2=dot(M,M);lim=mur*reff*fn;
  if(l2>lim*lim){R q=lim/sqrt(l2);M=mul(M,q);g=mul(M,-1/kr);}
  *hr=g;*Mr=M;*Ft=ft;*F=add(mul(nn,fn),ft);}
// advance nsub steps; scoop moves from pose (p0, quaternion q0) with constant linear velocity vs and world angular velocity ws
// Sleeping (as in rigid-body engines): a pea slower than vs for tw seconds is frozen until something moving touches it or the moving scoop comes near.
static int scoop_near(S*s,int i,R vt){if(vt<1e-3)return 0;for(int c=0;c<s->ncw[i];c++)if(s->mov[s->cw[12*i+c]]){s->rest[i]=0;return 1;}return 0;}
static V rot(R*q,V a){V u=v3(q[1],q[2],q[3]);V t=mul(cross(u,a),2);return add(a,add(mul(t,q[0]),cross(u,t)));}
void dem_step(S*s,int nsub,const R*p0,const R*q0,const R*vs_,const R*ws_){
  int n=s->n;R dt=s->dt;V P=v3(p0[0],p0[1],p0[2]),vs=v3(vs_[0],vs_[1],vs_[2]),ws=v3(ws_[0],ws_[1],ws_[2]);
  R q[4]={q0[0],q0[1],q0[2],q0[3]};R wl=sqrt(dot(ws,ws));
  R sc=cos(wl*dt/2),ss=wl>1e-12?sin(wl*dt/2)/wl:0;R vtip=sqrt(dot(vs,vs))+.26*wl;
  char*slp=s->slp;long na=0;s->dirty=1;
  for(int it=0;it<nsub;it++){
    P=add(P,mul(vs,dt));{R a=sc,b=ws.x*ss,c=ws.y*ss,d=ws.z*ss,e=q[0],f=q[1],g=q[2],h=q[3];
      q[0]=a*e-b*f-c*g-d*h;q[1]=a*f+b*e+c*h-d*g;q[2]=a*g-b*h+c*e+d*f;q[3]=a*h+b*g-c*f+d*e;}
    for(int t=0;t<s->nt;t++)if(s->mov[t]){for(int j=0;j<3;j++)s->T[3*t+j]=add(P,rot(q,s->T0[3*t+j]));setn(s,t);}
    s->smoved+=vtip*dt;
    if(!s->fresh||2*s->moved>s->skin||s->moved+s->smoved>s->skin){rebuild(s);s->fresh=1;s->dirty=1;}
    if(s->dirty||it%40==0){s->dirty=0;s->nL=0;char*on=calloc(n,1);
      for(int i=0;i<n;i++){char wi=!slp[i];if(wi||scoop_near(s,i,vtip))on[i]=1;
        for(int c=s->start[i];c<s->start[i+1];c++){int j=s->pj[c];if(wi)on[j]=1;else if(!slp[j])on[i]=1;}}
      for(int i=0;i<n;i++)if(on[i])s->L[s->nL++]=i;free(on);}
    for(int a=0;a<s->nL;a++){int i=s->L[a];s->f[i]=v3(0,0,-s->g*s->m[i]);s->q[i]=v3(0,0,0);}
    for(int a=0;a<s->nL;a++){int i=s->L[a];char si=slp[i];
     V xi=s->x[i],vi=s->v[i],wi=s->w[i],fi=s->f[i],qi=s->q[i];R ri=s->r[i],mi=s->m[i];
      for(int c=s->start[i];c<s->start[i+1];c++){int j=s->pj[c];if(si&&slp[j])continue;V d=sub(xi,s->x[j]);R rj=s->r[j],l=ri+rj,d2=dot(d,d);
        if(d2>=l*l){if(s->pt[c].x!=0||s->pr[c].x!=0)s->pt[c]=s->pr[c]=v3(0,0,0);continue;}
        R dd=sqrt(d2);V nn=mul(d,1/dd);V wj=s->w[j];
        V vr=sub(sub(vi,s->v[j]),cross(add(mul(wi,ri),mul(wj,rj)),nn));if(si|slp[j]){R sp=dot(vr,vr);if(sp>4*s->vs*s->vs){s->rest[i]=s->rest[j]=0;}}V F,Ft,M;
        law(s,l-dd,nn,vr,sub(wi,wj),mi*s->m[j]/(mi+s->m[j]),ri*rj/l,s->mu_pp,s->mur,&s->pt[c],&s->pr[c],&F,&Ft,&M);
        V tq=cross(Ft,nn);fi=add(fi,F);qi=add(qi,add(mul(tq,ri),M));
        s->f[j]=sub(s->f[j],F);s->q[j]=add(s->q[j],sub(mul(tq,rj),M));}
      int nc=s->ncw[i];if(nc&&!si){V seen[12];int ns=0,used[NW]={0};WH*wh=s->wh+NW*i;
        for(int c=0;c<nc;c++){int t=s->cw[12*i+c];R pd=dot(sub(xi,s->T[3*t]),s->N[t]);if(pd>=ri||pd<=-ri)continue; // too far from the plane
          V cp=closest(xi,s->T[3*t],s->T[3*t+1],s->T[3*t+2]);V d=sub(xi,cp);R d2=dot(d,d);
          if(d2>=ri*ri||d2<1e-16)continue;int dup=0;for(int a=0;a<ns;a++){V e=sub(seen[a],cp);if(dot(e,e)<1e-8)dup=1;}
          if(dup)continue;seen[ns++]=cp;int key=s->surf[t],sl=-1;
          for(int a=0;a<NW;a++)if(wh[a].key==key){sl=a;break;}
          if(sl<0)for(int a=0;a<NW;a++)if(wh[a].key<0){sl=a;wh[a].key=key;wh[a].t=wh[a].r=v3(0,0,0);break;}
          if(sl<0)continue;used[sl]=1;
          R dd=sqrt(d2);V nn=mul(d,1/dd);V vw=v3(0,0,0),ww=vw;if(s->mov[t]){vw=add(vs,cross(ws,sub(cp,P)));ww=ws;}
          V vr=sub(sub(vi,cross(mul(wi,ri),nn)),vw);V F,Ft,M;
          law(s,ri-dd,nn,vr,sub(wi,ww),mi,ri,s->mov[t]?s->mu_s:s->mu_w,s->murw,&wh[sl].t,&wh[sl].r,&F,&Ft,&M);
          fi=add(fi,F);qi=add(qi,add(mul(cross(Ft,nn),ri),M));}
        for(int a=0;a<NW;a++)if(!used[a])wh[a].key=-1;}
      s->f[i]=fi;s->q[i]=qi;}
    R mm=0;
    for(int a=0;a<s->nL;a++){int i=s->L[a];if(slp[i]){if(s->rest[i]<s->tw){slp[i]=0;s->dirty=1;}continue;}na++;
      R im=dt/s->m[i];V v=add(s->v[i],mul(s->f[i],im));v=mul(v,1-s->drag*dt);
      s->w[i]=add(s->w[i],mul(s->q[i],im/(.4*s->r[i]*s->r[i])));s->v[i]=v;s->x[i]=add(s->x[i],mul(v,dt));
      R sp=dot(v,v)+dot(s->w[i],s->w[i])*s->r[i]*s->r[i];if(sp>s->vs*s->vs)s->rest[i]=0;else if((s->rest[i]+=dt)>=s->tw){slp[i]=1;s->v[i]=s->w[i]=v3(0,0,0);}
      V d=sub(s->x[i],s->x0[i]);R l=dot(d,d);if(l>mm)mm=l;}
    s->moved=sqrt(mm);
  }
  s->awake+=na/nsub;}
long dem_awake(S*s){long a=s->awake;s->awake=0;return a;}
long dem_rebuilds(S*s){return s->rebuilds;}
// ---- renderer: nearest hit per pixel by ray casting inside projected bounds. cam: R(9), pos(3), f, k1, cx, cy
static void pr(const R*c,V X,R*u,R*vv,R*z){V Y=sub(X,v3(c[9],c[10],c[11]));R a=c[0]*Y.x+c[1]*Y.y+c[2]*Y.z,b=c[3]*Y.x+c[4]*Y.y+c[5]*Y.z;*z=c[6]*Y.x+c[7]*Y.y+c[8]*Y.z;
  a/=*z;b/=*z;R d=1+c[13]*(a*a+b*b);*u=a*d*c[12]+c[14];*vv=b*d*c[12]+c[15];}
// zb: ray parameter (depth along the optical axis), id: >=0 triangle, <=-2 sphere -(i+2), -1 none; nr: normal
void raster(int W,int H,const R*c,int nt,const R*T_,int ns,const R*X_,const R*r,float*zb,int*id,float*nr){
  R*ray=malloc(sizeof(R)*3*W*H);V o=v3(c[9],c[10],c[11]);
  for(int y=0;y<H;y++)for(int x=0;x<W;x++){R a=(x-c[14])/c[12],b=(y-c[15])/c[12],e=a,g=b;for(int q=0;q<6;q++){R d=1+c[13]*(e*e+g*g);e=a/d;g=b/d;}
    R*p=ray+3*(y*W+x);p[0]=c[0]*e+c[3]*g+c[6];p[1]=c[1]*e+c[4]*g+c[7];p[2]=c[2]*e+c[5]*g+c[8];}
  for(int i=0;i<W*H;i++){zb[i]=1e9;id[i]=-1;}
  for(int t=0;t<nt;t++){const V*T=(const V*)T_+3*t;R u,v,z,x0=1e9,x1=-1e9,y0=1e9,y1=-1e9;int beh=0;
    for(int j=0;j<3;j++){pr(c,T[j],&u,&v,&z);if(z<.02)beh=1;x0=fmin(x0,u);x1=fmax(x1,u);y0=fmin(y0,v);y1=fmax(y1,v);}
    int a0=x0-2,a1=x1+3,b0=y0-2,b1=y1+3;if(beh){a0=b0=0;a1=W-1;b1=H-1;}
    if(a0<0||x0<0)a0=0;if(b0<0||y0<0)b0=0;if(a1>W-1||x1>W)a1=W-1;if(b1>H-1||y1>H)b1=H-1;
    V e1=sub(T[1],T[0]),e2=sub(T[2],T[0]),N=cross(e1,e2);R nl=sqrt(dot(N,N));if(nl<1e-14)continue;V s=sub(o,T[0]);V q=cross(s,e1);R tq=dot(e2,q);
    for(int y=b0;y<=b1;y++)for(int x=a0;x<=a1;x++){int i=y*W+x;V d=v3(ray[3*i],ray[3*i+1],ray[3*i+2]);R det=-dot(d,N);if(fabs(det)<1e-15)continue;
      V h=cross(d,e2);R uu=dot(s,h)/det;if(uu<0||uu>1)continue;R w=dot(d,q)/det;if(w<0||uu+w>1)continue;R tt=tq/det;if(tt<.02||tt>=zb[i])continue;
      zb[i]=tt;id[i]=t;R sg=det>0?1/nl:-1/nl;nr[3*i]=N.x*sg;nr[3*i+1]=N.y*sg;nr[3*i+2]=N.z*sg;}}
  for(int j=0;j<ns;j++){V X=v3(X_[3*j],X_[3*j+1],X_[3*j+2]);R u,v,z;pr(c,X,&u,&v,&z);if(z<.03)continue;R pr_=r[j]/z*c[12]*1.25+1;
    if(!(u>-50&&u<W+50&&v>-50&&v<H+50))continue;
    int a0=fmax(0,u-pr_),a1=fmin(W-1,u+pr_+1),b0=fmax(0,v-pr_),b1=fmin(H-1,v+pr_+1);V s=sub(o,X);R cc=dot(s,s)-r[j]*r[j];
    for(int y=b0;y<=b1;y++)for(int x=a0;x<=a1;x++){int i=y*W+x;V d=v3(ray[3*i],ray[3*i+1],ray[3*i+2]);R a=dot(d,d),b=dot(d,s),D=b*b-a*cc;if(D<0)continue;
      R tt=(-b-sqrt(D))/a;if(tt<.02||tt>=zb[i])continue;zb[i]=tt;id[i]=-(j+2);V N=mul(add(s,mul(d,tt)),1/r[j]);nr[3*i]=N.x;nr[3*i+1]=N.y;nr[3*i+2]=N.z;}}
  free(ray);}
// is each surface point P visible from the lamp? (shadow map z of N x N, pinhole cam c, tolerance tol)
void shadow(int N,const R*c,const float*z,int n,const float*P,float tol,float*out){
  float r[9],o[3];for(int i=0;i<9;i++)r[i]=c[i];for(int i=0;i<3;i++)o[i]=c[9+i];float f=c[12],cx=c[14],cy=c[15];
  for(int i=0;i<n;i++){float a=P[3*i]-o[0],b=P[3*i+1]-o[1],d=P[3*i+2]-o[2];float Z=r[6]*a+r[7]*b+r[8]*d,u=(r[0]*a+r[1]*b+r[2]*d)/Z*f+cx+.5f,v=(r[3]*a+r[4]*b+r[5]*d)/Z*f+cy+.5f;
    out[i]=1;if(u>=0&&v>=0&&u<N&&v<N)out[i]=z[(int)v*N+(int)u]>Z-tol;}}
