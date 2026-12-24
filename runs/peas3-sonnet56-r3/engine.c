/* Granular contact engine (position-based dynamics with Coulomb friction) and a
   small software rasteriser. Single thread. Build: see sim.py:build(). */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

typedef struct { float x0,x1,y0,y1,rc,zf,zr,w,taper,mu; } Box;   /* open container, rounded corners */
typedef struct {
  float dt, g, mu_s, mu_k, mu_scoop, th, sleep, omega, zt, mu_table;
  int iters;
} Par;

/* ---------------- neighbour grid ---------------- */
#define GX0 0.05f
#define GY0 -0.30f
#define GZ0 -0.12f
#define NX 70
#define NY 80
#define NZ 52
static int head[NX*NY*NZ], *nxt=0, *pairs=0, npairs=0, cap=0;

static inline int cl(int v,int n){return v<0?0:(v>=n?n-1:v);}
static void build_pairs(int n,const float*x,const float*r,float cell,float skin){
  static int inited=0,*cid=0,ncid=0; float ic=1.f/cell;
  if(!inited){memset(head,-1,sizeof(head)); inited=1;}
  if(n>ncid){ncid=n; nxt=realloc(nxt,n*sizeof(int)); cid=realloc(cid,n*sizeof(int));}
  for(int i=n-1;i>=0;i--){
    int a=cl((int)((x[4*i]-GX0)*ic),NX-2),b=cl((int)((x[4*i+1]-GY0)*ic),NY-2),c=cl((int)((x[4*i+2]-GZ0)*ic),NZ-2);
    if(a<1)a=1; if(b<1)b=1; if(c<1)c=1;
    cid[i]=(a*NY+b)*NZ+c; nxt[i]=head[cid[i]]; head[cid[i]]=i;
  }
  npairs=0;
  static const int half[14]={0,1,NZ-1,NZ,NZ+1,NY*NZ-NZ-1,NY*NZ-NZ,NY*NZ-NZ+1,NY*NZ-1,NY*NZ,NY*NZ+1,NY*NZ+NZ-1,NY*NZ+NZ,NY*NZ+NZ+1};
  for(int i=0;i<n;i++){
    if(npairs+2048>cap){cap=cap*2+n*16+4096; pairs=realloc(pairs,cap*2*sizeof(int));}
    float xi=x[4*i],yi=x[4*i+1],zi=x[4*i+2],ri=r[i]+skin;
    for(int k=0;k<14;k++){
      for(int j=(k==0?nxt[i]:head[cid[i]+half[k]]);j>=0;j=nxt[j]){
        float dx=xi-x[4*j],dy=yi-x[4*j+1],dz=zi-x[4*j+2], m=ri+r[j];
        pairs[2*npairs]=i; pairs[2*npairs+1]=j;
        npairs+=(dx*dx+dy*dy+dz*dz<m*m)&(npairs<cap-1);
      }
    }
  }
  for(int i=0;i<n;i++) head[cid[i]]=-1;
}

/* order particles by grid cell so that neighbours are close in memory */
typedef struct {int key,i;} KV;
static int kvcmp(const void*a,const void*b){const KV*u=a,*v=b; return u->key!=v->key?(u->key>v->key)-(u->key<v->key):u->i-v->i;}

/* push particle out along n by pen and apply Coulomb friction against motion d (relative to surface) */
static inline void contact(float*p,const float*n,float pen,const float*d,float mu){
  float dn=d[0]*n[0]+d[1]*n[1]+d[2]*n[2];
  float t0=d[0]-dn*n[0],t1=d[1]-dn*n[1],t2=d[2]-dn*n[2];
  float tl=sqrtf(t0*t0+t1*t1+t2*t2), s=1.f;
  if(tl>mu*pen && tl>0) s=mu*pen*0.9f/tl;
  p[0]+=n[0]*pen - s*t0; p[1]+=n[1]*pen - s*t1; p[2]+=n[2]*pen - s*t2;
}

static inline void container(float*p,const float*prev,float r,const Box*B){
  float z=p[2];
  if(z>B->zr+r || z<B->zf-B->w-r) return;
  float m=r+B->w+0.001f;
  if(p[0]<B->x0-m||p[0]>B->x1+m||p[1]<B->y0-m||p[1]>B->y1+m) return;
  float cx=0.5f*(B->x0+B->x1),cy=0.5f*(B->y0+B->y1);
  float hx=0.5f*(B->x1-B->x0),hy=0.5f*(B->y1-B->y0);
  float in=r+B->taper+B->rc*0.3f;
  if(z>B->zf+r && p[0]>B->x0+in && p[0]<B->x1-in && p[1]>B->y0+in && p[1]<B->y1-in) return;
  float t=(B->zr-z)/(B->zr-B->zf); t=t<0?0:(t>1?1:t);
  hx-=B->taper*t; hy-=B->taper*t;
  float px=p[0]-cx,py=p[1]-cy, qx=fabsf(px)-(hx-B->rc), qy=fabsf(py)-(hy-B->rc);
  float s,gx,gy;
  if(qx>0&&qy>0){ float l=sqrtf(qx*qx+qy*qy); s=l-B->rc; gx=qx/l; gy=qy/l; }
  else if(qx>qy){ s=qx-B->rc; gx=1; gy=0; } else { s=qy-B->rc; gx=0; gy=1; }
  if(px<0) gx=-gx;
  if(py<0) gy=-gy;
  if(s<-r && z>B->zf+r) return;
  float d[3]={p[0]-prev[0],p[1]-prev[1],p[2]-prev[2]};
  float w=B->w;
  /* floor */
  if(s<0.5f*w && z<B->zf+r && z>B->zf-0.5f*w-r){
    float n[3]={0,0,1}; contact(p,n,B->zf+r-z,d,B->mu); z=p[2];
  }
  /* wall: cross-section rectangle [0,w] x [zf-w,zr] in (s,z) */
  float zlo=B->zf-w;
  float cs=s<0?0:(s>w?w:s), cz=z<zlo?zlo:(z>B->zr?B->zr:z);
  float ds=s-cs,dz=z-cz, dd=ds*ds+dz*dz;
  float ns,nz,pen;
  if(dd>0){ if(dd>=r*r) return; float l=sqrtf(dd); ns=ds/l; nz=dz/l; pen=r-l; }
  else {
    float a=s, b=w-s, c=B->zr-z;          /* inside the wall: leave by the nearest face */
    if(c<a&&c<b){ns=0;nz=1;pen=c+r;} else if(a<b){ns=-1;nz=0;pen=a+r;} else {ns=1;nz=0;pen=b+r;}
  }
  float n[3]={ns*gx,ns*gy,nz};
  contact(p,n,pen,d,B->mu);
}

/* closest point on triangle (Ericson); returns 1 if it is in the face interior */
static inline int closest_tri(const float*p,const float*a,const float*b,const float*c,float*q){
  float ab[3],ac[3],ap[3];
  for(int k=0;k<3;k++){ab[k]=b[k]-a[k];ac[k]=c[k]-a[k];ap[k]=p[k]-a[k];}
#define DOT(u,v) (u[0]*v[0]+u[1]*v[1]+u[2]*v[2])
  float d1=DOT(ab,ap),d2=DOT(ac,ap);
  if(d1<=0&&d2<=0){memcpy(q,a,12);return 0;}
  float bp[3]={p[0]-b[0],p[1]-b[1],p[2]-b[2]};
  float d3=DOT(ab,bp),d4=DOT(ac,bp);
  if(d3>=0&&d4<=d3){memcpy(q,b,12);return 0;}
  float vc=d1*d4-d3*d2;
  if(vc<=0&&d1>=0&&d3<=0){float v=d1/(d1-d3); for(int k=0;k<3;k++)q[k]=a[k]+v*ab[k]; return 0;}
  float cp[3]={p[0]-c[0],p[1]-c[1],p[2]-c[2]};
  float d5=DOT(ab,cp),d6=DOT(ac,cp);
  if(d6>=0&&d5<=d6){memcpy(q,c,12);return 0;}
  float vb=d5*d2-d1*d6;
  if(vb<=0&&d2>=0&&d6<=0){float w=d2/(d2-d6); for(int k=0;k<3;k++)q[k]=a[k]+w*ac[k]; return 0;}
  float va=d3*d6-d5*d4;
  if(va<=0&&(d4-d3)>=0&&(d5-d6)>=0){float w=(d4-d3)/((d4-d3)+(d5-d6)); for(int k=0;k<3;k++)q[k]=b[k]+w*(c[k]-b[k]); return 0;}
  float den=1.f/(va+vb+vc), v=vb*den, w=vc*den;
  for(int k=0;k<3;k++)q[k]=a[k]+ab[k]*v+ac[k]*w;
  return 1;
}

/* pose: 12 floats = rotation (row major, hand->world) then translation */
static inline void to_local(const float*T,const float*x,float*q){
  float d[3]={x[0]-T[9],x[1]-T[10],x[2]-T[11]};
  for(int k=0;k<3;k++) q[k]=T[k]*d[0]+T[3+k]*d[1]+T[6+k]*d[2];
}

/* x: n*4, v: n*4.  poses: (nsteps+1)*12.  tris: nt*9 hand frame.  caps: nc*7 (a,b,radius) */
static void sim_sorted(int n,float*x,float*v,const float*r,int nsteps,const float*poses,
              int nt,const float*tris,int nc,const float*caps,int nb,const Box*boxes,const Par*P,
              int every,float*out){
  float *prev=malloc(n*16), *ref=malloc(n*16);
  float rmax=0; for(int i=0;i<n;i++) if(r[i]>rmax) rmax=r[i];
  float skin=0.0022f, cell=2*rmax+skin;
  float lo[3]={1e9,1e9,1e9},hi[3]={-1e9,-1e9,-1e9};
  for(int i=0;i<nt*3;i++) for(int k=0;k<3;k++){float a=tris[3*i+k]; if(a<lo[k])lo[k]=a; if(a>hi[k])hi[k]=a;}
  int rebuild=1; float dt=P->dt;
  for(int i=0;i<n;i++) v[4*i+3]=x[4*i+3]=0;
  for(int s=0;s<nsteps;s++){
    const float *T0=poses+12*s,*T1=poses+12*(s+1);
    for(int i=0;i<n;i++){
      memcpy(prev+4*i,x+4*i,16);
      v[4*i+2]-=P->g*dt;
      for(int k=0;k<3;k++) x[4*i+k]+=v[4*i+k]*dt;
    }
    if(!rebuild){
      float lim=0.25f*skin*skin;
      for(int i=0;i<n;i++){
        float a=x[4*i]-ref[4*i],b=x[4*i+1]-ref[4*i+1],c=x[4*i+2]-ref[4*i+2];
        if(a*a+b*b+c*c>lim){rebuild=1;break;}
      }
    }
    if(rebuild){build_pairs(n,x,r,cell,skin); memcpy(ref,x,n*16); rebuild=0;}
    for(int it=0;it<P->iters;it++){
      for(int m=0;m<npairs;m++){
        int i=pairs[2*m],j=pairs[2*m+1];
        float *a=x+4*i,*b=x+4*j;
        float dx=a[0]-b[0],dy=a[1]-b[1],dz=a[2]-b[2], md=r[i]+r[j];
        float d2=dx*dx+dy*dy+dz*dz;
        if(d2>=md*md||d2<1e-14f) continue;
        float d=sqrtf(d2), id=1.f/d, pen=md-d;
        float nx=dx*id,ny=dy*id,nz=dz*id;
        float ex=(a[0]-prev[4*i])-(b[0]-prev[4*j]), ey=(a[1]-prev[4*i+1])-(b[1]-prev[4*j+1]), ez=(a[2]-prev[4*i+2])-(b[2]-prev[4*j+2]);
        float en=ex*nx+ey*ny+ez*nz; ex-=en*nx; ey-=en*ny; ez-=en*nz;
        float tl=sqrtf(ex*ex+ey*ey+ez*ez), f=1.f;
        if(tl>P->mu_s*pen) f=P->mu_k*pen/(tl+1e-12f);
        float c=0.5f*pen*P->omega; f*=0.5f;
        a[0]+=c*nx-f*ex; a[1]+=c*ny-f*ey; a[2]+=c*nz-f*ez;
        b[0]-=c*nx-f*ex; b[1]-=c*ny-f*ey; b[2]-=c*nz-f*ez;
      }
      for(int i=0;i<n;i++){
        float *p=x+4*i, ri=r[i];
        for(int b=0;b<nb;b++) container(p,prev+4*i,ri,boxes+b);
        if(p[2]<P->zt+ri){
          float nn[3]={0,0,1},d[3]={p[0]-prev[4*i],p[1]-prev[4*i+1],p[2]-prev[4*i+2]};
          contact(p,nn,P->zt+ri-p[2],d,P->mu_table);
        }
        /* scoop and hand, in the hand frame */
        float q[3]; to_local(T1,p,q);
        float m=ri+P->th+0.004f;
        if(q[0]<lo[0]-0.06f||q[0]>hi[0]+m||q[1]<lo[1]-m||q[1]>hi[1]+m||q[2]<lo[2]-m||q[2]>hi[2]+0.04f) continue;
        float q0[3]; to_local(T0,prev+4*i,q0);
        int hit=0; float qn[3]={q[0],q[1],q[2]};
        float rad=ri+P->th;
        for(int t=0;t<nt;t++){
          const float*a=tris+9*t,*b=a+3,*c=a+6;
          float cp[3]; int face=closest_tri(qn,a,b,c,cp);
          float e[3]={qn[0]-cp[0],qn[1]-cp[1],qn[2]-cp[2]};
          float d2=e[0]*e[0]+e[1]*e[1]+e[2]*e[2];
          float nrm[3]={(b[1]-a[1])*(c[2]-a[2])-(b[2]-a[2])*(c[1]-a[1]),
                        (b[2]-a[2])*(c[0]-a[0])-(b[0]-a[0])*(c[2]-a[2]),
                        (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])};
          float il=1.f/sqrtf(DOT(nrm,nrm)); nrm[0]*=il;nrm[1]*=il;nrm[2]*=il;
          float e0[3]={q0[0]-a[0],q0[1]-a[1],q0[2]-a[2]};
          float s0=DOT(e0,nrm), s1=DOT(e,nrm);
          float e1[3]={qn[0]-a[0],qn[1]-a[1],qn[2]-a[2]}; float sp=DOT(e1,nrm);
          float nn[3],pen;
          if(face && s0*sp<0 && fabsf(sp)<0.008f){ /* crossed the sheet: return to the old side */
            float sg=s0>0?1:-1; nn[0]=sg*nrm[0];nn[1]=sg*nrm[1];nn[2]=sg*nrm[2]; pen=rad+fabsf(sp);
          } else {
            if(d2>=rad*rad) continue;
            float d=sqrtf(d2);
            if(d<1e-7f){float sg=s0>=0?1:-1; nn[0]=sg*nrm[0];nn[1]=sg*nrm[1];nn[2]=sg*nrm[2];}
            else {nn[0]=e[0]/d;nn[1]=e[1]/d;nn[2]=e[2]/d;}
            pen=rad-d; (void)s1;
          }
          float dl[3]={qn[0]-q0[0],qn[1]-q0[1],qn[2]-q0[2]};
          contact(qn,nn,pen,dl,P->mu_scoop); hit=1;
        }
        for(int k=0;k<nc;k++){
          const float*C=caps+7*k; float ab[3]={C[3]-C[0],C[4]-C[1],C[5]-C[2]}, ap[3]={qn[0]-C[0],qn[1]-C[1],qn[2]-C[2]};
          float t=DOT(ap,ab)/(DOT(ab,ab)+1e-12f); t=t<0?0:(t>1?1:t);
          float e[3]={ap[0]-t*ab[0],ap[1]-t*ab[1],ap[2]-t*ab[2]}; float d2=DOT(e,e), R=ri+C[6];
          if(d2>=R*R||d2<1e-12f) continue;
          float d=sqrtf(d2), nn[3]={e[0]/d,e[1]/d,e[2]/d}, dl[3]={qn[0]-q0[0],qn[1]-q0[1],qn[2]-q0[2]};
          contact(qn,nn,R-d,dl,P->mu_scoop); hit=1;
        }
        if(hit) for(int k=0;k<3;k++) p[k]=T1[9+k]+T1[3*k]*qn[0]+T1[3*k+1]*qn[1]+T1[3*k+2]*qn[2];
      }
    }
    float iv=1.f/dt, sl=P->sleep*P->g*dt*dt, sl2=sl*sl;
    for(int i=0;i<n;i++){
      float d[3]; for(int k=0;k<3;k++) d[k]=x[4*i+k]-prev[4*i+k];
      float l=d[0]*d[0]+d[1]*d[1]+d[2]*d[2];
      if(l<sl2){ for(int k=0;k<3;k++){x[4*i+k]=prev[4*i+k]; v[4*i+k]=0;} continue; }
      float sp=sqrtf(l)*iv, f=iv; if(sp>1.8f) f*=1.8f/sp;
      for(int k=0;k<3;k++) v[4*i+k]=d[k]*f;
    }
    if(every && (s+1)%every==0){
      float*o=out+3*n*((s+1)/every-1);
      for(int i=0;i<n;i++) memcpy(o+3*i,x+4*i,12);
    }
  }
  free(prev); free(ref);
}

void simulate(int n,float*x,float*v,const float*r,int nsteps,const float*poses,
              int nt,const float*tris,int nc,const float*caps,int nb,const Box*boxes,const Par*P,
              int every,float*out){
  KV*o=malloc(n*sizeof(KV)); float*xs=malloc(n*16),*vs=malloc(n*16),*rs=malloc(n*4);
  for(int i=0;i<n;i++){
    int a=(int)((x[4*i]-GX0)*60),b=(int)((x[4*i+1]-GY0)*60),c=(int)((x[4*i+2]-GZ0)*120);
    o[i].key=(a*1000+b)*1000+c; o[i].i=i;
  }
  qsort(o,n,sizeof(KV),kvcmp);
  for(int k=0;k<n;k++){int i=o[k].i; memcpy(xs+4*k,x+4*i,16); memcpy(vs+4*k,v+4*i,16); rs[k]=r[i];}
  sim_sorted(n,xs,vs,rs,nsteps,poses,nt,tris,nc,caps,nb,boxes,P,every,out);
  for(int k=0;k<n;k++){int i=o[k].i; memcpy(x+4*i,xs+4*k,16); memcpy(v+4*i,vs+4*k,16);}
  free(o); free(xs); free(vs); free(rs);
}

/* ---------------- rasteriser ---------------- */
/* tri: camera coords (9 floats). img may be NULL. depth holds z, id holds object id */
void raster_tris(int n,const float*t,const uint8_t*col,const uint8_t*ids,float f,int W,int H,float*depth,uint8_t*img,uint8_t*id){
  for(int k=0;k<n;k++){
    const float*a=t+9*k; float u[3],v[3],iz[3]; int bad=0;
    for(int i=0;i<3;i++){ if(a[3*i+2]<0.03f){bad=1;break;} iz[i]=1.f/a[3*i+2]; u[i]=f*a[3*i]*iz[i]+W/2; v[i]=f*a[3*i+1]*iz[i]+H/2; }
    if(bad) continue;
    float area=(u[1]-u[0])*(v[2]-v[0])-(v[1]-v[0])*(u[2]-u[0]);
    if(fabsf(area)<1e-6f) continue;
    float umin=fminf(u[0],fminf(u[1],u[2])),umax=fmaxf(u[0],fmaxf(u[1],u[2]));
    float vmin=fminf(v[0],fminf(v[1],v[2])),vmax=fmaxf(v[0],fmaxf(v[1],v[2]));
    int x0=cl((int)umin,W),x1=cl((int)umax+1,W),y0=cl((int)vmin,H),y1=cl((int)vmax+1,H);
    if(umax<0||vmax<0||umin>W||vmin>H) continue;
    float ia=1.f/area;
    for(int y=y0;y<=y1;y++) for(int x=x0;x<=x1;x++){
      float w1=((x-u[0])*(v[2]-v[0])-(y-v[0])*(u[2]-u[0]))*ia;
      float w2=((u[1]-u[0])*(y-v[0])-(v[1]-v[0])*(x-u[0]))*ia;
      float w0=1-w1-w2;
      if(w0<-1e-4f||w1<-1e-4f||w2<-1e-4f) continue;
      float z=1.f/(w0*iz[0]+w1*iz[1]+w2*iz[2]);
      int p=y*W+x;
      if(z<depth[p]){depth[p]=z; id[p]=ids[k]; if(img) memcpy(img+3*p,col+3*k,3);}
    }
  }
}
/* spheres drawn as shaded discs; c: camera coords n*3 */
void raster_spheres(int n,const float*c,const float*r,const uint8_t*col,float grow,const float*L,float f,int W,int H,float*depth,uint8_t*img,uint8_t*id){
  for(int i=0;i<n;i++){
    float z=c[3*i+2]; if(z<0.05f) continue;
    float u=f*c[3*i]/z+W/2,v=f*c[3*i+1]/z+H/2, rp=f*r[i]*grow/z;
    int x0=(int)floorf(u-rp),x1=(int)ceilf(u+rp),y0=(int)floorf(v-rp),y1=(int)ceilf(v+rp);
    if(x1<0||y1<0||x0>=W||y0>=H) continue;
    if(x0<0)x0=0;
    if(y0<0)y0=0;
    if(x1>=W)x1=W-1;
    if(y1>=H)y1=H-1;
    for(int y=y0;y<=y1;y++) for(int x=x0;x<=x1;x++){
      float a=(x-u)/rp,b=(y-v)/rp,q=a*a+b*b; if(q>1) continue;
      float h=sqrtf(1-q), zz=z-h*r[i]; int p=y*W+x;
      if(zz<depth[p]){
        depth[p]=zz; id[p]=255;
        if(img){ float l=a*L[0]+b*L[1]-h*L[2]; l=0.55f+0.55f*(l>0?l:0);
          for(int k=0;k<3;k++){float s=col[3*i+k]*l; img[3*p+k]=s>255?255:(uint8_t)s;} }
      }
    }
  }
}
