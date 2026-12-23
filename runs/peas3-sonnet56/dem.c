/* Position-based granular solver: equal spheres, Coulomb friction, gravity,
   a kinematic open pyramid (the scoop, 4 triangles), two rounded-rectangle containers and a table. */
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct { float cx,cy,c,s,hx0,hy0,hx1,hy1,floor,h,rad,thick; } Box;
typedef struct { float r,mu,mus,muw,mub,damp,mubs,dt,th,zt; int iters; } Par;

static const int TRI[4][3]={{4,0,1},{4,1,2},{4,2,3},{4,3,0}};  /* keel = 4; rim A,M,B,T = 0..3 */

static inline void friction(float *dx,float *dy,float *dz,float nx,float ny,float nz,float pen,float mus,float muk){
    float dn=*dx*nx+*dy*ny+*dz*nz, tx=*dx-dn*nx, ty=*dy-dn*ny, tz=*dz-dn*nz;
    float t=sqrtf(tx*tx+ty*ty+tz*tz), k=1.f;
    if(t>mus*pen && t>0) { k=muk*pen/t; if(k>1) k=1; }
    *dx=k*tx; *dy=k*ty; *dz=k*tz;                 /* displacement to remove */
}

static void closest(const float *p,const float *a,const float *b,const float *c,float *out,float *w){
    float ab[3],ac[3],ap[3],bp[3],cp[3];
    for(int k=0;k<3;k++){ab[k]=b[k]-a[k];ac[k]=c[k]-a[k];ap[k]=p[k]-a[k];bp[k]=p[k]-b[k];cp[k]=p[k]-c[k];}
#define D(u,v) (u[0]*v[0]+u[1]*v[1]+u[2]*v[2])
    float d1=D(ab,ap),d2=D(ac,ap),d3=D(ab,bp),d4=D(ac,bp),d5=D(ab,cp),d6=D(ac,cp);
    float u=1,v=0,t=0;
    float va=d3*d6-d5*d4,vb=d5*d2-d1*d6,vc=d1*d4-d3*d2;
    if(d1<=0&&d2<=0){}
    else if(d3>=0&&d4<=d3){u=0;v=1;}
    else if(vc<=0&&d1>=0&&d3<=0){v=d1/(d1-d3);u=1-v;}
    else if(d6>=0&&d5<=d6){u=0;t=1;}
    else if(vb<=0&&d2>=0&&d6<=0){t=d2/(d2-d6);u=1-t;}
    else if(va<=0&&(d4-d3)>=0&&(d5-d6)>=0){t=(d4-d3)/((d4-d3)+(d5-d6));v=1-t;u=0;}
    else {float den=1.f/(va+vb+vc);v=vb*den;t=vc*den;u=1-v-t;}
    w[0]=u;w[1]=v;w[2]=t;
    for(int k=0;k<3;k++) out[k]=u*a[k]+v*b[k]+t*c[k];
}

static void container(const Box *b,const Par *P,float *x,const float *o){
    float r=P->r;
    float dx=x[0]-b->cx,dy=x[1]-b->cy, lx=dx*b->c+dy*b->s, ly=-dx*b->s+dy*b->c;
    if(fabsf(lx)>b->hx1+b->thick+r+0.01f || fabsf(ly)>b->hy1+b->thick+r+0.01f || x[2]>b->h+r) return;
    float ox=o[0]-b->cx,oy=o[1]-b->cy, plx=ox*b->c+oy*b->s, ply=-ox*b->s+oy*b->c;
    float zz=(x[2]-b->floor)/(b->h-b->floor); if(zz<0)zz=0; if(zz>1)zz=1;
    float hx=b->hx0+(b->hx1-b->hx0)*zz, hy=b->hy0+(b->hy1-b->hy0)*zz, rad=b->rad;
    float qx=fabsf(lx)-(hx-rad), qy=fabsf(ly)-(hy-rad), d,gx,gy;
    if(qx>0&&qy>0){float l=sqrtf(qx*qx+qy*qy);d=l-rad;gx=qx/l;gy=qy/l;}
    else if(qx>qy){d=qx-rad;gx=1;gy=0;} else {d=qy-rad;gx=0;gy=1;}
    if(lx<0)gx=-gx; if(ly<0)gy=-gy;
    float wx=gx*b->c-gy*b->s, wy=gx*b->s+gy*b->c;
    int inside_before = (fabsf(plx)<b->hx1+b->thick*0.5f && fabsf(ply)<b->hy1+b->thick*0.5f);
    float pen=0,nx=0,ny=0,nz=0;
    if(o[2]>b->h && d>-r && d<b->thick+r && x[2]<b->h+r){ /* rim top */
        pen=b->h+r-x[2]; if(pen>r) pen=r; x[2]+=pen; nz=1;
    } else if(inside_before && d>-r && x[2]<b->h){
        pen=d+r; x[0]-=pen*wx; x[1]-=pen*wy; nx=-wx;ny=-wy;
    } else if(!inside_before && d<b->thick+r && x[2]<b->h){
        pen=b->thick+r-d; x[0]+=pen*wx; x[1]+=pen*wy; nx=wx;ny=wy;
    }
    if(pen>0){float ex=x[0]-o[0],ey=x[1]-o[1],ez=x[2]-o[2]; friction(&ex,&ey,&ez,nx,ny,nz,pen,P->muw,P->muw); x[0]-=ex;x[1]-=ey;x[2]-=ez;}
    if(d<0 && inside_before && x[2]<b->floor+r){
        pen=b->floor+r-x[2]; x[2]+=pen;
        float ex=x[0]-o[0],ey=x[1]-o[1],ez=x[2]-o[2]; friction(&ex,&ey,&ez,0,0,1,pen,P->muw,P->muw); x[0]-=ex;x[1]-=ey;x[2]-=ez;
    }
}

/* cell hash for neighbour lists */
#define HB 16384
static inline unsigned hsh(int i,int j,int k){return ((unsigned)(i*73856093)^(unsigned)(j*19349663)^(unsigned)(k*83492791))&(HB-1);}

void run(int n,float *x,float *v,int nstep,const float *verts /*nstep x 5 x 3*/,const Box *box,int nbox,
         const Par *P,int nrec,const int *recstep,float *out){
    float r=P->r,d=2*r,dt=P->dt,skin=0.35f*r,cut=d+skin;
    float *o=malloc(sizeof(float)*3*n),*ref=malloc(sizeof(float)*3*n);
    int *head=malloc(sizeof(int)*HB),*next=malloc(sizeof(int)*n),*start=malloc(sizeof(int)*(n+1)),cap=n*40,*nb=malloc(sizeof(int)*cap);
    int rec=0,dirty=1;
    for(int s=0;s<nstep;s++){
        while(rec<nrec && recstep[rec]<=s){memcpy(out+3*n*rec,x,sizeof(float)*3*n);rec++;}
        for(int i=0;i<n;i++){
            float *p=x+3*i,*u=v+3*i; memcpy(o+3*i,p,12);
            u[2]-=9.81f*dt; p[0]+=u[0]*dt;p[1]+=u[1]*dt;p[2]+=u[2]*dt;
        }
        if(!dirty) for(int i=0;i<n;i++){float a=x[3*i]-ref[3*i],b=x[3*i+1]-ref[3*i+1],c=x[3*i+2]-ref[3*i+2]; if(a*a+b*b+c*c>0.25f*skin*skin){dirty=1;break;}}
        if(dirty){
            memcpy(ref,x,sizeof(float)*3*n); memset(head,-1,sizeof(int)*HB);
            for(int i=0;i<n;i++){unsigned h=hsh((int)floorf(x[3*i]/cut),(int)floorf(x[3*i+1]/cut),(int)floorf(x[3*i+2]/cut));next[i]=head[h];head[h]=i;}
            int m=0;
            for(int i=0;i<n;i++){
                start[i]=m; int ci=(int)floorf(x[3*i]/cut),cj=(int)floorf(x[3*i+1]/cut),ck=(int)floorf(x[3*i+2]/cut);
                unsigned seen[27];int ns=0;
                for(int a=-1;a<=1;a++)for(int b=-1;b<=1;b++)for(int c=-1;c<=1;c++){
                    unsigned h=hsh(ci+a,cj+b,ck+c); int dup=0; for(int q=0;q<ns;q++) if(seen[q]==h){dup=1;break;} if(dup)continue; seen[ns++]=h;
                    for(int j=head[h];j>=0;j=next[j]) if(j<i){
                        float ex=x[3*i]-x[3*j],ey=x[3*i+1]-x[3*j+1],ez=x[3*i+2]-x[3*j+2];
                        if(ex*ex+ey*ey+ez*ez<cut*cut && m<cap) nb[m++]=j;
                    }
                }
            }
            start[n]=m; dirty=0;
        }
        const float *V=verts+15*s,*V0=verts+15*(s>0?s-1:0);
        float lo[3]={1e9,1e9,1e9},hi[3]={-1e9,-1e9,-1e9};
        for(int a=0;a<5;a++)for(int k=0;k<3;k++){float q=V[3*a+k];if(q<lo[k])lo[k]=q;if(q>hi[k])hi[k]=q;}
        float rs=r+P->th;
        for(int it=0;it<P->iters;it++){
            for(int i=0;i<n;i++){
                float *p=x+3*i;
                for(int q=start[i];q<start[i+1];q++){
                    int j=nb[q]; float *pj=x+3*j;
                    float ex=p[0]-pj[0],ey=p[1]-pj[1],ez=p[2]-pj[2],l2=ex*ex+ey*ey+ez*ez;
                    if(l2>=d*d||l2<1e-12f) continue;
                    float l=sqrtf(l2),pen=d-l,nx=ex/l,ny=ey/l,nz=ez/l;
                    float half=0.5f*pen;
                    p[0]+=half*nx;p[1]+=half*ny;p[2]+=half*nz; pj[0]-=half*nx;pj[1]-=half*ny;pj[2]-=half*nz;
                    float rx=(p[0]-o[3*i])-(pj[0]-o[3*j]),ry=(p[1]-o[3*i+1])-(pj[1]-o[3*j+1]),rz=(p[2]-o[3*i+2])-(pj[2]-o[3*j+2]);
                    friction(&rx,&ry,&rz,nx,ny,nz,pen,P->mus,P->mu);
                    p[0]-=0.5f*rx;p[1]-=0.5f*ry;p[2]-=0.5f*rz; pj[0]+=0.5f*rx;pj[1]+=0.5f*ry;pj[2]+=0.5f*rz;
                }
            }
            for(int i=0;i<n;i++){
                float *p=x+3*i,*po=o+3*i;
                if(p[0]>lo[0]-rs&&p[0]<hi[0]+rs&&p[1]>lo[1]-rs&&p[1]<hi[1]+rs&&p[2]>lo[2]-rs&&p[2]<hi[2]+rs){
                    for(int t=0;t<4;t++){
                        const float *a=V+3*TRI[t][0],*b=V+3*TRI[t][1],*c=V+3*TRI[t][2];
                        float cp[3],w[3]; closest(p,a,b,c,cp,w);
                        float e[3]={p[0]-cp[0],p[1]-cp[1],p[2]-cp[2]},l2=e[0]*e[0]+e[1]*e[1]+e[2]*e[2];
                        /* side of the wall the particle was on at the previous step */
                        float e1[3],e2[3],nn[3]; const float *a0=V0+3*TRI[t][0],*b0=V0+3*TRI[t][1],*c0=V0+3*TRI[t][2];
                        for(int k=0;k<3;k++){e1[k]=b0[k]-a0[k];e2[k]=c0[k]-a0[k];}
                        nn[0]=e1[1]*e2[2]-e1[2]*e2[1];nn[1]=e1[2]*e2[0]-e1[0]*e2[2];nn[2]=e1[0]*e2[1]-e1[1]*e2[0];
                        float side0=(po[0]-a0[0])*nn[0]+(po[1]-a0[1])*nn[1]+(po[2]-a0[2])*nn[2];
                        for(int k=0;k<3;k++){e1[k]=b[k]-a[k];e2[k]=c[k]-a[k];}
                        nn[0]=e1[1]*e2[2]-e1[2]*e2[1];nn[1]=e1[2]*e2[0]-e1[0]*e2[2];nn[2]=e1[0]*e2[1]-e1[1]*e2[0];
                        float nl=sqrtf(nn[0]*nn[0]+nn[1]*nn[1]+nn[2]*nn[2]); for(int k=0;k<3;k++)nn[k]/=nl;
                        float sd=e[0]*nn[0]+e[1]*nn[1]+e[2]*nn[2], sg=side0>=0?1.f:-1.f;
                        int interior=(w[0]>1e-4f&&w[1]>1e-4f&&w[2]>1e-4f);
                        float l=sqrtf(l2),pen,nx,ny,nz;
                        if(interior && sd*sg<rs && sd*sg>-1.5f*rs){ pen=rs-sd*sg; nx=nn[0]*sg;ny=nn[1]*sg;nz=nn[2]*sg; }
                        else if(!interior && l<rs && l>1e-6f){ pen=rs-l; nx=e[0]/l;ny=e[1]/l;nz=e[2]/l; }
                        else continue;
                        p[0]+=pen*nx;p[1]+=pen*ny;p[2]+=pen*nz;
                        float rx=p[0]-po[0],ry=p[1]-po[1],rz=p[2]-po[2];
                        for(int m=0;m<3;m++){const float *q1=V+3*TRI[t][m],*q0=V0+3*TRI[t][m]; rx-=w[m]*(q1[0]-q0[0]);ry-=w[m]*(q1[1]-q0[1]);rz-=w[m]*(q1[2]-q0[2]);}
                        friction(&rx,&ry,&rz,nx,ny,nz,pen,P->mubs,P->mub);
                        p[0]-=rx;p[1]-=ry;p[2]-=rz;
                    }
                }
                for(int b=0;b<nbox;b++) container(box+b,P,p,po);
                if(p[2]<P->zt+r){float pen=P->zt+r-p[2];p[2]=P->zt+r; float ex=p[0]-po[0],ey=p[1]-po[1],ez=p[2]-po[2]; friction(&ex,&ey,&ez,0,0,1,pen,P->muw,P->muw);p[0]-=ex;p[1]-=ey;p[2]-=ez;}
            }
        }
        float idt=1.f/dt,keep=1.f-P->damp*dt,vmax=1.6f;
        for(int i=0;i<3*n;i++) v[i]=(x[i]-o[i])*idt*keep;
        for(int i=0;i<n;i++){float *u=v+3*i,l2=u[0]*u[0]+u[1]*u[1]+u[2]*u[2]; if(l2>vmax*vmax){float k=vmax/sqrtf(l2);u[0]*=k;u[1]*=k;u[2]*=k;}}
    }
    while(rec<nrec){memcpy(out+3*n*rec,x,sizeof(float)*3*n);rec++;}
    free(o);free(ref);free(head);free(next);free(start);free(nb);
}
