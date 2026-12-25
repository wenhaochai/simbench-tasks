// 2D discrete-element simulation of beads on a table, pushed by moving rigid boxes (brush heads).
// Forces: bead-bead contact (spring-dashpot + Coulomb-capped tangential friction),
// bead-box contact (penalty + damping + Coulomb friction), table Coulomb friction (gravity * mu).
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    double r;        // bead radius
    double zc;       // height of bead centres (table z + r)
    double kn, gn;   // bead-bead normal stiffness / damping (per unit mass)
    double mu_bb, gt;// bead-bead friction coefficient, tangential viscous coefficient
    double mu_t_g;   // table friction deceleration  mu_table * g
    double kb, gb;   // box-bead stiffness / damping (per unit mass)
    double mu_b;     // box-bead friction coefficient
    double vmax;     // speed clamp (safety)
    double fbmax;    // max normal force one bristle box can exert on one bead (bristles yield)
} Params;

static int *cell_head=0,*cell_next=0; static int cell_cap=0, next_cap=0;

// boxes: (nsteps+1) * nbox * 12 : R (row-major 3x3, columns = box axes in world) then centre
// halfs: nbox*3 half sizes ; active: (nsteps+1)*nbox flags
int simulate(int N, double *x, double *y, double *vx, double *vy,
             int nsteps, double dt, int nbox, const double *boxes, const double *halfs,
             const Params *P, double *fbox_out)
{
    double r=P->r, d=2*r;
    double *fx=(double*)malloc(sizeof(double)*N), *fy=(double*)malloc(sizeof(double)*N);
    if(next_cap<N){ free(cell_next); cell_next=(int*)malloc(sizeof(int)*N); next_cap=N; }
    int moving=0;
    for(int s=0;s<nsteps;s++){
        memset(fx,0,sizeof(double)*N); memset(fy,0,sizeof(double)*N);
        // ---- cell list
        double minx=1e9,miny=1e9,maxx=-1e9,maxy=-1e9;
        for(int i=0;i<N;i++){ if(x[i]<minx)minx=x[i]; if(x[i]>maxx)maxx=x[i]; if(y[i]<miny)miny=y[i]; if(y[i]>maxy)maxy=y[i]; }
        int nx=(int)((maxx-minx)/d)+1, ny=(int)((maxy-miny)/d)+1;
        if(nx<1)nx=1; if(ny<1)ny=1;
        if((long)nx*ny>4000000){ nx=2000; ny=2000; }
        double cdx=(maxx-minx)/nx+1e-12, cdy=(maxy-miny)/ny+1e-12;
        if(cdx<d) cdx=d; if(cdy<d) cdy=d;
        nx=(int)((maxx-minx)/cdx)+1; ny=(int)((maxy-miny)/cdy)+1;
        if(cell_cap<nx*ny){ free(cell_head); cell_cap=nx*ny*2; cell_head=(int*)malloc(sizeof(int)*cell_cap); }
        for(int c=0;c<nx*ny;c++) cell_head[c]=-1;
        for(int i=0;i<N;i++){ int cx=(int)((x[i]-minx)/cdx), cy=(int)((y[i]-miny)/cdy); if(cx>=nx)cx=nx-1; if(cy>=ny)cy=ny-1; int c=cy*nx+cx; cell_next[i]=cell_head[c]; cell_head[c]=i; }
        // ---- bead-bead
        for(int i=0;i<N;i++){
            int cx=(int)((x[i]-minx)/cdx), cy=(int)((y[i]-miny)/cdy); if(cx>=nx)cx=nx-1; if(cy>=ny)cy=ny-1;
            for(int oy=-1;oy<=1;oy++){ int yy=cy+oy; if(yy<0||yy>=ny) continue;
            for(int ox=-1;ox<=1;ox++){ int xx=cx+ox; if(xx<0||xx>=nx) continue;
                for(int j=cell_head[yy*nx+xx];j>=0;j=cell_next[j]){
                    if(j<=i) continue;
                    double dx=x[j]-x[i], dy=y[j]-y[i]; double q=dx*dx+dy*dy;
                    if(q>=d*d||q<1e-18) continue;
                    double dist=sqrt(q), nxn=dx/dist, nyn=dy/dist, ov=d-dist;
                    double rvx=vx[j]-vx[i], rvy=vy[j]-vy[i];
                    double vn=rvx*nxn+rvy*nyn;
                    double fn=P->kn*ov - P->gn*vn; if(fn<0) fn=0;
                    double tvx=rvx-vn*nxn, tvy=rvy-vn*nyn; double vt=sqrt(tvx*tvx+tvy*tvy);
                    double ftx=0,fty=0;
                    if(vt>1e-9){ double ft=P->gt*vt, cap=P->mu_bb*fn; if(ft>cap) ft=cap; ftx=-ft*tvx/vt; fty=-ft*tvy/vt; }
                    double Fx=fn*nxn-ftx, Fy=fn*nyn-fty; // force on j is +F... (normal pushes j away)
                    fx[j]+=fn*nxn+ftx; fy[j]+=fn*nyn+fty;
                    fx[i]-=fn*nxn+ftx; fy[i]-=fn*nyn+fty;
                    (void)Fx;(void)Fy;
                }
            }}
        }
        // ---- boxes
        for(int b=0;b<nbox;b++){
            const double *B0=boxes+((long)s*nbox+b)*12, *B1=boxes+((long)(s+1)*nbox+b)*12;
            const double *h=halfs+b*3;
            // quick reject: lowest point of box above beads
            double low=B0[11]-(fabs(B0[8])*h[2]+fabs(B0[7])*h[1]+fabs(B0[6])*h[0]);
            if(low>P->zc+r) continue;
            double ext=fabs(B0[0])*h[0]+fabs(B0[1])*h[1]+fabs(B0[2])*h[2]+r;
            double eyt=fabs(B0[3])*h[0]+fabs(B0[4])*h[1]+fabs(B0[5])*h[2]+r;
            for(int i=0;i<N;i++){
                double px=x[i]-B0[9], py=y[i]-B0[10], pz=P->zc-B0[11];
                if(fabs(px)>ext||fabs(py)>eyt) continue;
                double l[3]; for(int k=0;k<3;k++) l[k]=B0[k]*px+B0[3+k]*py+B0[6+k]*pz; // R^T p
                if(fabs(l[0])>h[0]+r||fabs(l[1])>h[1]+r||fabs(l[2])>h[2]+r) continue;
                double q[3], nl[3], depth; int inside=1;
                for(int k=0;k<3;k++){ q[k]=l[k]; if(q[k]>h[k]){q[k]=h[k];inside=0;} if(q[k]<-h[k]){q[k]=-h[k];inside=0;} }
                if(!inside){
                    double dd[3]={l[0]-q[0],l[1]-q[1],l[2]-q[2]}; double dist=sqrt(dd[0]*dd[0]+dd[1]*dd[1]+dd[2]*dd[2]);
                    if(dist>=r) continue;
                    depth=r-dist; for(int k=0;k<3;k++) nl[k]=dd[k]/(dist+1e-12);
                }else{
                    int kb=0; double best=1e9;
                    for(int k=0;k<3;k++){ double m=h[k]-fabs(l[k]); if(m<best){best=m;kb=k;} }
                    nl[0]=nl[1]=nl[2]=0; nl[kb]=l[kb]>=0?1:-1; depth=best+r;
                    q[kb]=nl[kb]*h[kb];
                }
                // world normal and contact point velocity
                double nwx=B0[0]*nl[0]+B0[1]*nl[1]+B0[2]*nl[2];
                double nwy=B0[3]*nl[0]+B0[4]*nl[1]+B0[5]*nl[2];
                double c0x=B0[0]*q[0]+B0[1]*q[1]+B0[2]*q[2]+B0[9], c0y=B0[3]*q[0]+B0[4]*q[1]+B0[5]*q[2]+B0[10];
                double c1x=B1[0]*q[0]+B1[1]*q[1]+B1[2]*q[2]+B1[9], c1y=B1[3]*q[0]+B1[4]*q[1]+B1[5]*q[2]+B1[10];
                double bvx=(c1x-c0x)/dt, bvy=(c1y-c0y)/dt;
                double rvx=vx[i]-bvx, rvy=vy[i]-bvy;
                double fn=P->kb*depth;                 // full normal force magnitude
                if(fn>P->fbmax) fn=P->fbmax;            // flexible bristles bend away
                double hx=nwx*fn, hy=nwy*fn;           // horizontal part (table carries vertical part)
                double nh=sqrt(nwx*nwx+nwy*nwy);
                if(nh>1e-9){ double ux=nwx/nh, uy=nwy/nh; double vn=rvx*ux+rvy*uy; if(vn<0){ hx-=P->gb*vn*ux*nh; hy-=P->gb*vn*uy*nh; } }
                // friction with the box (tangential to normal, horizontal)
                double un_x=nh>1e-9?nwx/nh:0, un_y=nh>1e-9?nwy/nh:0;
                double vn2=rvx*un_x+rvy*un_y; double tvx=rvx-vn2*un_x, tvy=rvy-vn2*un_y; double vt=sqrt(tvx*tvx+tvy*tvy);
                if(vt>1e-9){ double ft=P->gt*vt, cap=P->mu_b*fn; if(ft>cap) ft=cap; hx-=ft*tvx/vt; hy-=ft*tvy/vt; }
                fx[i]+=hx; fy[i]+=hy;
                if(fbox_out){ fbox_out[b]+=fn; }
            }
        }
        // ---- integrate with table friction
        moving=0;
        double dv=P->mu_t_g*dt;
        for(int i=0;i<N;i++){
            double ux=vx[i]+dt*fx[i], uy=vy[i]+dt*fy[i];
            double sp=sqrt(ux*ux+uy*uy);
            if(sp<=dv){ ux=uy=0; } else { double f=1-dv/sp; ux*=f; uy*=f; sp*=f; moving=1; }
            if(sp>P->vmax){ ux*=P->vmax/sp; uy*=P->vmax/sp; }
            vx[i]=ux; vy[i]=uy; x[i]+=dt*ux; y[i]+=dt*uy;
        }
    }
    free(fx); free(fy);
    return moving;
}

// ======================================================================
// 3-D discrete-element simulation of spherical beads on a table (plane z = z0), pushed by kinematic boxes.
// Forces: gravity, table contact (penalty + damping + Coulomb friction), bead-bead contact
// (spring-dashpot + Coulomb-capped tangential friction), bead-box contact (penalty + damping + Coulomb friction).

typedef struct {
    double r, z0;
    double kn, gn, mu_bb, gt;   // bead-bead (per unit mass)
    double kt, gtab, mu_t;      // table normal stiffness / damping, table friction coefficient
    double kb, gb, mu_b;        // box
    double g, vmax;
} P3;

static int *h3=0,*n3=0; static long hcap=0; static int ncap=0;

static inline void box_contact(const double *B0,const double *B1,const double *h,double px,double py,double pz,
    double vx,double vy,double vz,double r,double dt,const P3*P,double *F){
    double dx=px-B0[9], dy=py-B0[10], dz=pz-B0[11];
    double l[3]; for(int k=0;k<3;k++) l[k]=B0[k]*dx+B0[3+k]*dy+B0[6+k]*dz;
    if(fabs(l[0])>h[0]+r||fabs(l[1])>h[1]+r||fabs(l[2])>h[2]+r) return;
    double q[3],nl[3],depth; int inside=1;
    for(int k=0;k<3;k++){ q[k]=l[k]; if(q[k]>h[k]){q[k]=h[k];inside=0;} if(q[k]<-h[k]){q[k]=-h[k];inside=0;} }
    if(!inside){
        double d0=l[0]-q[0],d1=l[1]-q[1],d2=l[2]-q[2]; double dist=sqrt(d0*d0+d1*d1+d2*d2);
        if(dist>=r) return; depth=r-dist; nl[0]=d0/(dist+1e-12); nl[1]=d1/(dist+1e-12); nl[2]=d2/(dist+1e-12);
    } else {
        int kb=0; double best=1e9; for(int k=0;k<3;k++){ double m=h[k]-fabs(l[k]); if(m<best){best=m;kb=k;} }
        nl[0]=nl[1]=nl[2]=0; nl[kb]=l[kb]>=0?1:-1; depth=best+r; q[kb]=nl[kb]*h[kb];
    }
    double n[3]; for(int k=0;k<3;k++) n[k]=B0[3*k]*nl[0]+B0[3*k+1]*nl[1]+B0[3*k+2]*nl[2];
    double c0[3],c1[3]; for(int k=0;k<3;k++){ c0[k]=B0[3*k]*q[0]+B0[3*k+1]*q[1]+B0[3*k+2]*q[2]+B0[9+k]; c1[k]=B1[3*k]*q[0]+B1[3*k+1]*q[1]+B1[3*k+2]*q[2]+B1[9+k]; }
    double rv[3]={vx-(c1[0]-c0[0])/dt, vy-(c1[1]-c0[1])/dt, vz-(c1[2]-c0[2])/dt};
    double vn=rv[0]*n[0]+rv[1]*n[1]+rv[2]*n[2];
    double fn=P->kb*depth-P->gb*vn; if(fn<0) fn=0;
    double t[3]={rv[0]-vn*n[0],rv[1]-vn*n[1],rv[2]-vn*n[2]}; double vt=sqrt(t[0]*t[0]+t[1]*t[1]+t[2]*t[2]);
    double ft=0; if(vt>1e-9){ ft=P->gt*vt; double cap=P->mu_b*fn; if(ft>cap) ft=cap; }
    for(int k=0;k<3;k++) F[k]+=fn*n[k]-(vt>1e-9?ft*t[k]/vt:0);
}

int simulate3d(int N,double *x,double *y,double *z,double *vx,double *vy,double *vz,int nsteps,double dt,
               int nbox,const double *boxes,const double *halfs,const P3 *P)
{
    double r=P->r, d=2*r, d2=d*d;
    double *fx=(double*)malloc(sizeof(double)*N*3), *fy=fx+N, *fz=fy+N;
    if(ncap<N){ free(n3); n3=(int*)malloc(sizeof(int)*N); ncap=N; }
    int moving=0;
    for(int s=0;s<nsteps;s++){
        for(int i=0;i<N;i++){ fx[i]=0; fy[i]=0; fz[i]=-P->g; }
        double minx=1e9,miny=1e9,maxx=-1e9,maxy=-1e9;
        for(int i=0;i<N;i++){ if(x[i]<minx)minx=x[i]; if(x[i]>maxx)maxx=x[i]; if(y[i]<miny)miny=y[i]; if(y[i]>maxy)maxy=y[i]; }
        double cs=d; int nx=(int)((maxx-minx)/cs)+1, ny=(int)((maxy-miny)/cs)+1;
        while((long)nx*ny>4000000){ cs*=2; nx=(int)((maxx-minx)/cs)+1; ny=(int)((maxy-miny)/cs)+1; }
        if(hcap<(long)nx*ny){ free(h3); hcap=(long)nx*ny*2; h3=(int*)malloc(sizeof(int)*hcap); }
        for(long c=0;c<(long)nx*ny;c++) h3[c]=-1;
        for(int i=0;i<N;i++){ int cx=(int)((x[i]-minx)/cs), cy=(int)((y[i]-miny)/cs); long c=(long)cy*nx+cx; n3[i]=h3[c]; h3[c]=i; }
        for(int i=0;i<N;i++){
            int cx=(int)((x[i]-minx)/cs), cy=(int)((y[i]-miny)/cs);
            for(int oy=-1;oy<=1;oy++){ int yy=cy+oy; if(yy<0||yy>=ny) continue;
            for(int ox=-1;ox<=1;ox++){ int xx=cx+ox; if(xx<0||xx>=nx) continue;
                for(int j=h3[(long)yy*nx+xx];j>=0;j=n3[j]){
                    if(j<=i) continue;
                    double ddx=x[j]-x[i], ddy=y[j]-y[i], ddz=z[j]-z[i]; double q=ddx*ddx+ddy*ddy+ddz*ddz;
                    if(q>=d2||q<1e-18) continue;
                    double dist=sqrt(q), nx_=ddx/dist, ny_=ddy/dist, nz_=ddz/dist, ov=d-dist;
                    double rx=vx[j]-vx[i], ry=vy[j]-vy[i], rz=vz[j]-vz[i]; double vn=rx*nx_+ry*ny_+rz*nz_;
                    double fn=P->kn*ov-P->gn*vn; if(fn<0) fn=0;
                    double tx=rx-vn*nx_, ty=ry-vn*ny_, tz=rz-vn*nz_; double vt=sqrt(tx*tx+ty*ty+tz*tz);
                    double ftx=0,fty=0,ftz=0;
                    if(vt>1e-9){ double ft=P->gt*vt, cap=P->mu_bb*fn; if(ft>cap) ft=cap; ftx=-ft*tx/vt; fty=-ft*ty/vt; ftz=-ft*tz/vt; }
                    fx[j]+=fn*nx_+ftx; fy[j]+=fn*ny_+fty; fz[j]+=fn*nz_+ftz;
                    fx[i]-=fn*nx_+ftx; fy[i]-=fn*ny_+fty; fz[i]-=fn*nz_+ftz;
                }
            }}
        }
        // table: normal penalty, friction handled implicitly below
        for(int b=0;b<nbox;b++){
            const double *B0=boxes+((long)s*nbox+b)*12, *B1=boxes+((long)(s+1)*nbox+b)*12; const double *h=halfs+b*3;
            double ext=fabs(B0[0])*h[0]+fabs(B0[1])*h[1]+fabs(B0[2])*h[2]+r;
            double eyt=fabs(B0[3])*h[0]+fabs(B0[4])*h[1]+fabs(B0[5])*h[2]+r;
            double ezt=fabs(B0[6])*h[0]+fabs(B0[7])*h[1]+fabs(B0[8])*h[2]+r;
            if(B0[11]-ezt>P->z0+6*r) continue;
            for(int i=0;i<N;i++){
                if(fabs(x[i]-B0[9])>ext||fabs(y[i]-B0[10])>eyt||fabs(z[i]-B0[11])>ezt) continue;
                double F[3]={0,0,0};
                box_contact(B0,B1,h,x[i],y[i],z[i],vx[i],vy[i],vz[i],r,dt,P,F);
                fx[i]+=F[0]; fy[i]+=F[1]; fz[i]+=F[2];
            }
        }
        moving=0;
        for(int i=0;i<N;i++){
            double pen=P->z0+r-z[i]; double fnt=0;
            if(pen>0){ fnt=P->kt*pen-P->gtab*vz[i]; if(fnt<0) fnt=0; fz[i]+=fnt; }
            double ux=vx[i]+dt*fx[i], uy=vy[i]+dt*fy[i], uz=vz[i]+dt*fz[i];
            if(fnt>0){ // Coulomb friction with the table, impulse limited by mu * normal impulse
                double dv=P->mu_t*fnt*dt; double sp=sqrt(ux*ux+uy*uy);
                if(sp<=dv){ ux=uy=0; } else { double f=1-dv/sp; ux*=f; uy*=f; }
            }
            double sp=sqrt(ux*ux+uy*uy+uz*uz);
            if(sp>P->vmax){ ux*=P->vmax/sp; uy*=P->vmax/sp; uz*=P->vmax/sp; }
            if(sp>2e-3) moving=1;
            vx[i]=ux; vy[i]=uy; vz[i]=uz; x[i]+=dt*ux; y[i]+=dt*uy; z[i]+=dt*uz;
        }
    }
    free(fx);
    return moving;
}
