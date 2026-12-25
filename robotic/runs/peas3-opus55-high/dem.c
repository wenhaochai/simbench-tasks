// Soft-sphere DEM (discrete element method) engine for the pea simulator.
// - spheres (no rotation), linear spring-dashpot normal force, Cundall-Strack tangential
//   spring with a Coulomb limit, gravity, symplectic Euler.
// - static geometry: thick triangles (box, tray, table), each with its own friction.
// - one kinematic body (the scoop): thick triangles in its body frame; it gets a pose for each
//   substep, the contact velocity of the body comes from the pose change.
// - sleeping: a particle that stays slow for a while and is not near the scoop is frozen
//   (an engine optimisation like in rigid-body engines). It is woken by the scoop coming near
//   or by a moving particle touching it.
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define K 16
#define MAXKT 128

static int n;
static double *x, *v, *f, *r, *m;
static int *hid; static double *hs; static unsigned char *hu;
static unsigned char *awake; static int *slowcnt;
static double lo[3], cs; static int g[3];
static int *cell_start, *cell_next, *pcell;
static int nst; static double *st, *sth, *stmu; static int *stc_start, *stc_list;
static int nkt; static double *kt, *kth; static double kc[3], krad;
static double kn, gn, ktan, gt, mu, muk, knw, gnw, grav, coh=0;
static double v_sleep, v_wake, wake_margin; static int sleep_steps;

static inline void sub(const double*a,const double*b,double*c){c[0]=a[0]-b[0];c[1]=a[1]-b[1];c[2]=a[2]-b[2];}
static inline double dot(const double*a,const double*b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}

static void closest_tri(const double*p,const double*a,const double*b,const double*c,double*out){
    double ab[3],ac[3],ap[3],bp[3],cp[3];
    sub(b,a,ab);sub(c,a,ac);sub(p,a,ap);
    double d1=dot(ab,ap),d2=dot(ac,ap);
    if(d1<=0&&d2<=0){memcpy(out,a,24);return;}
    sub(p,b,bp); double d3=dot(ab,bp),d4=dot(ac,bp);
    if(d3>=0&&d4<=d3){memcpy(out,b,24);return;}
    double vc=d1*d4-d3*d2;
    if(vc<=0&&d1>=0&&d3<=0){double t=d1/(d1-d3);for(int k=0;k<3;k++)out[k]=a[k]+t*ab[k];return;}
    sub(p,c,cp); double d5=dot(ab,cp),d6=dot(ac,cp);
    if(d6>=0&&d5<=d6){memcpy(out,c,24);return;}
    double vb=d5*d2-d1*d6;
    if(vb<=0&&d2>=0&&d6<=0){double w=d2/(d2-d6);for(int k=0;k<3;k++)out[k]=a[k]+w*ac[k];return;}
    double va=d3*d6-d5*d4;
    if(va<=0&&(d4-d3)>=0&&(d5-d6)>=0){double w=(d4-d3)/((d4-d3)+(d5-d6));for(int k=0;k<3;k++)out[k]=b[k]+w*(c[k]-b[k]);return;}
    double den=1.0/(va+vb+vc); double t=vb*den,w=vc*den;
    for(int k=0;k<3;k++)out[k]=a[k]+ab[k]*t+ac[k]*w;
}

static inline int cellof(const double*p){
    int ci[3];
    for(int k=0;k<3;k++){int c=(int)floor((p[k]-lo[k])/cs); if(c<0)c=0; if(c>=g[k])c=g[k]-1; ci[k]=c;}
    return (ci[2]*g[1]+ci[1])*g[0]+ci[0];
}

void dem_init(int n_,double*x_,double*v_,double*f_,double*r_,double*m_,int*hid_,double*hs_,unsigned char*hu_,
              unsigned char*awake_,int*slowcnt_,
              double*lo_,double cs_,int*g_,int*cell_start_,int*cell_next_,int*pcell_,
              int nst_,double*st_,double*sth_,double*stmu_,int*stc_start_,int*stc_list_,
              int nkt_,double*kt_,double*kth_,double*kc_,double krad_){
    n=n_;x=x_;v=v_;f=f_;r=r_;m=m_;hid=hid_;hs=hs_;hu=hu_;awake=awake_;slowcnt=slowcnt_;
    memcpy(lo,lo_,24);cs=cs_;memcpy(g,g_,12);cell_start=cell_start_;cell_next=cell_next_;pcell=pcell_;
    nst=nst_;st=st_;sth=sth_;stmu=stmu_;stc_start=stc_start_;stc_list=stc_list_;
    nkt=nkt_>MAXKT?MAXKT:nkt_;kt=kt_;kth=kth_;memcpy(kc,kc_,24);krad=krad_;
}
void dem_params(double*p){
    kn=p[0];gn=p[1];ktan=p[2];gt=p[3];mu=p[4];muk=p[5];knw=p[6];gnw=p[7];grav=p[8];
    v_sleep=p[9];v_wake=p[10];sleep_steps=(int)p[11];wake_margin=p[12];coh=p[13];
}

static inline int slot(int i,int id){
    int*h=hid+i*K; int fr=-1;
    for(int s=0;s<K;s++){ if(h[s]==id) return s; if(fr<0&&h[s]==-1) fr=s; }
    if(fr>=0){h[fr]=id; double*z=hs+(i*K+fr)*3; z[0]=z[1]=z[2]=0;}
    return fr;
}

static inline void contact(int i,int id,const double*nrm,double d,const double*vrel,double me,
                           double kn_,double gn_,double mu_,double coh_,double dt,double*F){
    double vn=dot(vrel,nrm);
    double fn=kn_*d-gn_*me*vn; if(fn<0)fn=0;
    double vt[3]={vrel[0]-vn*nrm[0],vrel[1]-vn*nrm[1],vrel[2]-vn*nrm[2]};
    int s=slot(i,id);
    double ft[3]={0,0,0};
    if(s>=0){
        hu[i*K+s]=1;
        double*z=hs+(i*K+s)*3;
        double zn=dot(z,nrm); double zl0=sqrt(dot(z,z));
        z[0]-=zn*nrm[0];z[1]-=zn*nrm[1];z[2]-=zn*nrm[2];
        double zl1=sqrt(dot(z,z)); if(zl1>1e-15){double sc=zl0/zl1;z[0]*=sc;z[1]*=sc;z[2]*=sc;}
        for(int k=0;k<3;k++) z[k]+=vt[k]*dt;
        for(int k=0;k<3;k++) ft[k]=-ktan*z[k]-gt*me*vt[k];
        double fl=sqrt(dot(ft,ft)), fmax=mu_*fn;
        if(fl>fmax){
            double zl=sqrt(dot(z,z));
            // keep the spring at the slip limit
            if(zl>1e-15){ double sc=fmax/(ktan*zl); if(sc<1) for(int k=0;k<3;k++) z[k]*=sc; }
            if(fl>1e-15){ double sc=fmax/fl; for(int k=0;k<3;k++) ft[k]*=sc; }
        }
    } else {
        double vl=sqrt(dot(vt,vt)); double fl=gt*me*vl, fmax=mu_*fn; if(fl>fmax)fl=fmax;
        if(vl>1e-12) for(int k=0;k<3;k++) ft[k]=-fl*vt[k]/vl;
    }
    for(int k=0;k<3;k++) F[k]=(fn-coh_)*nrm[k]+ft[k];
}

static inline void mark_used(int i,int id){
    int*h=hid+i*K; for(int s=0;s<K;s++) if(h[s]==id){hu[i*K+s]=1;return;}
}

// poses: (nsub+1)*12 doubles (R row-major, p), body->world. body_on=0: no body.
// returns number of awake particles at the end
int dem_run(int nsub,double dt,double*poses,int body_on){
    int ncell=g[0]*g[1]*g[2];
    static double tw[MAXKT*9];
    static const int OFF[27][3]={{-1,-1,-1},{0,-1,-1},{1,-1,-1},{-1,0,-1},{0,0,-1},{1,0,-1},{-1,1,-1},{0,1,-1},{1,1,-1},
        {-1,-1,0},{0,-1,0},{1,-1,0},{-1,0,0},{0,0,0},{1,0,0},{-1,1,0},{0,1,0},{1,1,0},
        {-1,-1,1},{0,-1,1},{1,-1,1},{-1,0,1},{0,0,1},{1,0,1},{-1,1,1},{0,1,1},{1,1,1}};
    int nawake=0;
    for(int step=0;step<nsub;step++){
        double*P0=poses+step*12,*P1=poses+(step+1)*12;
        double kcw[3]={1e9,1e9,1e9};
        if(body_on){
            for(int t=0;t<nkt;t++) for(int a=0;a<3;a++){ double*b=kt+t*9+a*3; double*o=tw+t*9+a*3;
                for(int k=0;k<3;k++) o[k]=P0[k*3]*b[0]+P0[k*3+1]*b[1]+P0[k*3+2]*b[2]+P0[9+k]; }
            for(int k=0;k<3;k++) kcw[k]=P0[k*3]*kc[0]+P0[k*3+1]*kc[1]+P0[k*3+2]*kc[2]+P0[9+k];
        }
        for(int c=0;c<ncell;c++) cell_start[c]=-1;
        for(int i=n-1;i>=0;i--){int c=cellof(x+3*i); pcell[i]=c; cell_next[i]=cell_start[c]; cell_start[c]=i;}
        for(int i=0;i<n;i++) if(!awake[i]&&slowcnt[i]<0){awake[i]=1;slowcnt[i]=0;}
        // wake particles near the body
        if(body_on){
            for(int i=0;i<n;i++){
                if(awake[i]) continue;
                double d[3]; sub(x+3*i,kcw,d); double lim=krad+r[i]+wake_margin;
                if(dot(d,d)>lim*lim) continue;
                for(int t=0;t<nkt;t++){
                    double*T=tw+t*9; double cp[3]; closest_tri(x+3*i,T,T+3,T+6,cp);
                    double dd[3]; sub(x+3*i,cp,dd); double rr=r[i]+kth[t]+wake_margin;
                    if(dot(dd,dd)<rr*rr){awake[i]=1;slowcnt[i]=0;break;}
                }
            }
        }
        for(int i=0;i<n;i++){
            if(awake[i]){ memset(hu+i*K,0,K); f[3*i]=0;f[3*i+1]=0;f[3*i+2]=-grav*m[i]; }
        }
        for(int i=0;i<n;i++){
            if(!awake[i]) continue;
            int c0=pcell[i]; int ci[3]={c0%g[0],(c0/g[0])%g[1],c0/(g[0]*g[1])};
            for(int o=0;o<27;o++){
                int cx=ci[0]+OFF[o][0],cy=ci[1]+OFF[o][1],cz=ci[2]+OFF[o][2];
                if(cx<0||cy<0||cz<0||cx>=g[0]||cy>=g[1]||cz>=g[2]) continue;
                int c=(cz*g[1]+cy)*g[0]+cx;
                for(int j=cell_start[c];j>=0;j=cell_next[j]){
                    if(j==i) continue;
                    if(awake[j] && j<i) continue;   // pair done from j
                    double d[3]; sub(x+3*i,x+3*j,d); double rr=r[i]+r[j]; double d2=dot(d,d);
                    if(d2>=rr*rr||d2<1e-20) continue;
                    if(!awake[j]){
                        // moving particle touches a sleeping one: wake it (takes part from next step)
                        double vr[3]; sub(v+3*i,v+3*j,vr);
                        if(dot(vr,vr)>v_wake*v_wake) slowcnt[j]=-1;  // wake at the start of the next step
                    }
                    double dist=sqrt(d2); double nrm[3]={d[0]/dist,d[1]/dist,d[2]/dist};
                    double vrel[3]; sub(v+3*i,v+3*j,vrel);
                    double me=m[i]*m[j]/(m[i]+m[j]); double F[3];
                    int a=i,b=j;
                    if(a>b){a=j;b=i; for(int k=0;k<3;k++){nrm[k]=-nrm[k];vrel[k]=-vrel[k];}}
                    contact(a,b,nrm,rr-dist,vrel,me,kn,gn,mu,coh,dt,F);
                    for(int k=0;k<3;k++){f[3*a+k]+=F[k]; f[3*b+k]-=F[k];}
                }
            }
            // static triangles
            int c=pcell[i];
            for(int q=stc_start[c];q<stc_start[c+1];q++){
                int t=stc_list[q]; double*T=st+t*9; double cp[3];
                closest_tri(x+3*i,T,T+3,T+6,cp);
                double d[3]; sub(x+3*i,cp,d); double rr=r[i]+sth[t]; double d2=dot(d,d);
                if(d2>=rr*rr||d2<1e-20) continue;
                double dist=sqrt(d2); double nrm[3]={d[0]/dist,d[1]/dist,d[2]/dist};
                double F[3];
                contact(i,-(t+2),nrm,rr-dist,v+3*i,m[i],knw,gnw,stmu[t],0.0,dt,F);
                for(int k=0;k<3;k++) f[3*i+k]+=F[k];
            }
            if(body_on){
                double d[3]; sub(x+3*i,kcw,d);
                double lim=krad+r[i];
                if(dot(d,d)<lim*lim){
                    for(int t=0;t<nkt;t++){
                        double*T=tw+t*9; double cp[3]; closest_tri(x+3*i,T,T+3,T+6,cp);
                        double dd[3]; sub(x+3*i,cp,dd); double rr=r[i]+kth[t]; double d2=dot(dd,dd);
                        if(d2>=rr*rr||d2<1e-20) continue;
                        double dist=sqrt(d2); double nrm[3]={dd[0]/dist,dd[1]/dist,dd[2]/dist};
                        double q[3],lb[3],vb[3];
                        for(int k=0;k<3;k++) q[k]=cp[k]-P0[9+k];
                        for(int k=0;k<3;k++) lb[k]=P0[k]*q[0]+P0[3+k]*q[1]+P0[6+k]*q[2];
                        for(int k=0;k<3;k++) vb[k]=(P1[k*3]*lb[0]+P1[k*3+1]*lb[1]+P1[k*3+2]*lb[2]+P1[9+k]-cp[k])/dt;
                        double vrel[3]; sub(v+3*i,vb,vrel); double F[3];
                        contact(i,-(1000000+t),nrm,rr-dist,vrel,m[i],knw,gnw,muk,0.0,dt,F);
                        for(int k=0;k<3;k++) f[3*i+k]+=F[k];
                    }
                }
            }
        }
        nawake=0;
        for(int i=0;i<n;i++){
            if(!awake[i]) continue;
            for(int s=0;s<K;s++) if(!hu[i*K+s]) hid[i*K+s]=-1;
            double im=dt/m[i];
            for(int k=0;k<3;k++){ v[3*i+k]+=f[3*i+k]*im; x[3*i+k]+=v[3*i+k]*dt; }
            double sp2=dot(v+3*i,v+3*i);
            if(sp2<v_sleep*v_sleep){
                if(++slowcnt[i]>=sleep_steps){
                    // do not sleep near the body
                    int near=0;
                    if(body_on){ double d[3]; sub(x+3*i,kcw,d); double lim=krad+r[i]+wake_margin; near=dot(d,d)<lim*lim; }
                    if(!near){awake[i]=0; v[3*i]=v[3*i+1]=v[3*i+2]=0;}
                    else slowcnt[i]=0;
                }
            } else slowcnt[i]=0;
            if(awake[i]) nawake++;
        }
    }
    return nawake;
}

// ---------- rendering helpers ------------
void render_tris(int ntri,double*uvz,int H,int Wd,float*zbuf,int*idbuf,int id0){
    for(int t=0;t<ntri;t++){
        double*a=uvz+t*9,*b=a+3,*c=a+6;
        if(a[2]<=0||b[2]<=0||c[2]<=0) continue;
        double minx=fmin(a[0],fmin(b[0],c[0])),maxx=fmax(a[0],fmax(b[0],c[0]));
        double miny=fmin(a[1],fmin(b[1],c[1])),maxy=fmax(a[1],fmax(b[1],c[1]));
        int x0=(int)floor(minx),x1=(int)ceil(maxx),y0=(int)floor(miny),y1=(int)ceil(maxy);
        if(x0<0)x0=0; if(y0<0)y0=0; if(x1>Wd-1)x1=Wd-1; if(y1>H-1)y1=H-1;
        double den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1]);
        if(fabs(den)<1e-12) continue;
        // perspective-correct depth: interpolate 1/z
        double ia=1/a[2],ib=1/b[2],ic=1/c[2];
        for(int y=y0;y<=y1;y++) for(int xx=x0;xx<=x1;xx++){
            double px=xx+0.5,py=y+0.5;
            double l1=((b[1]-c[1])*(px-c[0])+(c[0]-b[0])*(py-c[1]))/den;
            double l2=((c[1]-a[1])*(px-c[0])+(a[0]-c[0])*(py-c[1]))/den;
            double l3=1-l1-l2;
            if(l1<0||l2<0||l3<0) continue;
            float z=(float)(1.0/(l1*ia+l2*ib+l3*ic));
            int k=y*Wd+xx;
            if(z<zbuf[k]){ zbuf[k]=z; if(idbuf) idbuf[k]=id0+t; }
        }
    }
}
// spheres as shaded discs: n*(u,v,z,rad); writes depth and id where nearer
void render_discs(int nd,double*d,int H,int Wd,float*zbuf,int*idbuf,int id0){
    for(int i=0;i<nd;i++){
        double u=d[4*i],vv=d[4*i+1],z=d[4*i+2],rad=d[4*i+3];
        if(z<=0) continue;
        int x0=(int)floor(u-rad),x1=(int)ceil(u+rad),y0=(int)floor(vv-rad),y1=(int)ceil(vv+rad);
        if(x0<0)x0=0; if(y0<0)y0=0; if(x1>Wd-1)x1=Wd-1; if(y1>H-1)y1=H-1;
        double r2=rad*rad;
        for(int y=y0;y<=y1;y++) for(int xx=x0;xx<=x1;xx++){
            double dx=xx+0.5-u,dy=y+0.5-vv; double q=dx*dx+dy*dy; if(q>r2) continue;
            // sphere bulge toward the camera (approx.)
            float zz=(float)(z - d[4*i+3]*0.0+0.0);
            int k=y*Wd+xx;
            if(zz<zbuf[k]){zbuf[k]=zz; if(idbuf) idbuf[k]=id0+i;}
        }
    }
}
