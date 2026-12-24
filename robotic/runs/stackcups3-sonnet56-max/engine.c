/* Small rigid-body engine for the cup scene.
 * Three cups (6 DOF each, solid truncated cones for collision, thin-shell inertia) are moved only by
 * gravity and contact forces: penalty normal force with damping, and Coulomb friction with a
 * tangential spring per contact point (stick / slip). The table is a plane. The hand parts are
 * kinematic convex polyhedra that follow the recorded robot motion; they are never affected by the
 * cups and never hold them except through the same contact + friction law. */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define NC 3
#define MAXK 16
#define MAXPL 24

typedef struct { double x, y, z; } V;
static inline V v3(double x, double y, double z) { V r = {x, y, z}; return r; }
static inline V add(V a, V b) { return v3(a.x+b.x, a.y+b.y, a.z+b.z); }
static inline V sub(V a, V b) { return v3(a.x-b.x, a.y-b.y, a.z-b.z); }
static inline V mul(V a, double s) { return v3(a.x*s, a.y*s, a.z*s); }
static inline double dot(V a, V b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
static inline V cross(V a, V b) { return v3(a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x); }
typedef struct { double m[9]; } M;                      /* row major, body -> world */
static inline V rot(const M *R, V a) { const double *m=R->m; return v3(m[0]*a.x+m[1]*a.y+m[2]*a.z, m[3]*a.x+m[4]*a.y+m[5]*a.z, m[6]*a.x+m[7]*a.y+m[8]*a.z); }
static inline V irot(const M *R, V a) { const double *m=R->m; return v3(m[0]*a.x+m[3]*a.y+m[6]*a.z, m[1]*a.x+m[4]*a.y+m[7]*a.z, m[2]*a.x+m[5]*a.y+m[8]*a.z); }
static void quat2mat(const double *q, M *R) {
    double w=q[0],x=q[1],y=q[2],z=q[3];
    double *m=R->m;
    m[0]=1-2*(y*y+z*z); m[1]=2*(x*y-w*z);   m[2]=2*(x*z+w*y);
    m[3]=2*(x*y+w*z);   m[4]=1-2*(x*x+z*z); m[5]=2*(y*z-w*x);
    m[6]=2*(x*z-w*y);   m[7]=2*(y*z+w*x);   m[8]=1-2*(x*x+y*y);
}

typedef struct {
    V x, v, w; double q[4]; M R; V f, t;
} Cup;

typedef struct {                /* kinematic convex polyhedron */
    int npl, npt; double pl[MAXPL][4]; const double *pts; double rad; V c;  /* c: local centre of bounding sphere */
    V x, v, w; M R; V xc;
} Kin;

typedef struct {
    double dt, k, c, kt, ct, mu_table, mu_cup, mu_hand, mass, k_hand, c_hand, k_table;
} Par;

typedef struct { double rb, rt, H, zc, Ixx, Izz; double z_table; double nr, nz_side, h2; } Geo;

/* penetration of point p (cone frame: origin at mouth centre, z along the axis) into the solid truncated cone */
static inline int cone_pen(const Geo *g, V p, double *depth, V *n) {
    if (p.z <= 0 || p.z >= g->H) return 0;
    double r2 = p.x*p.x+p.y*p.y;
    if (r2 >= g->rb*g->rb) return 0;
    double r = sqrt(r2);
    double nr = g->nr, nz = g->nz_side;
    double ds = (r - g->rb)*nr + p.z*nz;       /* signed distance to the side surface */
    if (ds >= 0) return 0;
    double db = p.z, dtp = g->H - p.z, d = -ds;
    int face = 0;
    if (db < d) { d = db; face = 1; }
    if (dtp < d) { d = dtp; face = 2; }
    *depth = d;
    if (face == 1) *n = v3(0,0,-1);
    else if (face == 2) *n = v3(0,0,1);
    else if (r > 1e-9) *n = v3(nr*p.x/r, nr*p.y/r, nz);
    else *n = v3(0,0,1);
    return 1;
}

/* cup against cup: like cone_pen, but among nearly equal faces take the one that faces the other cup.
 * u = unit vector (in this cone's frame) from this cup's centre of mass to the other cup's. Without this, a
 * resting contact micrometres deep near an edge picks faces at random and the pair creeps. */
static inline int cone_pen_cup(const Geo *g, V p, V u, double *depth, V *n) {
    if (p.z <= 0 || p.z >= g->H) return 0;
    double r2 = p.x*p.x+p.y*p.y;
    if (r2 >= g->rb*g->rb) return 0;
    double r = sqrt(r2);
    double ds = (r - g->rb)*g->nr + p.z*g->nz_side;
    if (ds >= 0) return 0;
    const double w = 0.004;                     /* metres of depth that alignment is worth */
    V side = r > 1e-9 ? v3(g->nr*p.x/r, g->nr*p.y/r, g->nz_side) : v3(0,0,1);
    double best = -ds - w*dot(side, u); *depth = -ds; *n = side;
    double s = p.z - w*(-u.z);
    if (s < best) { best = s; *depth = p.z; *n = v3(0,0,-1); }
    s = (g->H - p.z) - w*u.z;
    if (s < best) { *depth = g->H - p.z; *n = v3(0,0,1); }
    return 1;
}

static inline int poly_pen(const Kin *o, V p, double *depth, V *n) {
    double best = 1e9; int bi = -1;
    for (int i=0;i<o->npl;i++) {
        double d = o->pl[i][3] - (o->pl[i][0]*p.x + o->pl[i][1]*p.y + o->pl[i][2]*p.z);
        if (d <= 0) return 0;
        if (d < best) { best = d; bi = i; }
    }
    *depth = best; *n = v3(o->pl[bi][0], o->pl[bi][1], o->pl[bi][2]);
    return 1;
}

/* contact force on A at world point p. n points from the obstacle towards A.
 * vrel = velocity of A's point minus velocity of the obstacle's point. xi = stored tangential stretch. */
static inline V contact(const Par *P, double k, double c, double mu, double depth, V n, V vrel, V wob, double *xi) {
    double vn = dot(vrel, n);
    double fn = k*depth - c*vn;
    if (fn <= 0) return v3(0,0,0);       /* still touching but separating fast: keep the anchor */
    V vt = sub(vrel, mul(n, vn));
    V s = v3(xi[0], xi[1], xi[2]);
    s = add(s, mul(cross(wob, s), P->dt));         /* the anchor turns with the obstacle */
    s = sub(s, mul(n, dot(s, n)));
    s = add(s, mul(vt, P->dt));
    double kt = P->kt*k, ct = P->ct*c;
    V ft = sub(mul(s, -kt), mul(vt, ct));
    double mag = sqrt(dot(ft, ft)), lim = mu*fn;
    if (mag > lim) {                                 /* slip: clamp to the friction cone */
        ft = mul(ft, lim/(mag+1e-12));
        s = mul(add(ft, mul(vt, ct)), -1.0/kt);
    }
    xi[0]=s.x; xi[1]=s.y; xi[2]=s.z;
    return add(mul(n, fn), ft);
}

/* traj: nt x nkin x 12 (position 3, rotation matrix 9) sampled every tick seconds.
 * out: nout x NC x 7 (mouth-centre position 3, quaternion 4) at times tout. */
int simulate(const double *par, const double *geo, const double *cup_pts, int npts,
             int nkin, const int *kin_npl, const double *kin_planes, const int *kin_npt, const double *kin_pts,
             const double *kin_sphere, const double *traj, int nt, double tick,
             const double *init, const double *tout, int nout, double *out)
{
    Par P; memcpy(&P, par, sizeof(P));
    Geo G; G.rb=geo[0]; G.rt=geo[1]; G.H=geo[2]; G.zc=geo[3]; G.Ixx=geo[4]; G.Izz=geo[5]; G.z_table=geo[6];
    { double l = hypot(G.H, G.rb-G.rt); G.nr = G.H/l; G.nz_side = (G.rb-G.rt)/l; }
    double crad = 0;
    for (int i=0;i<npts;i++) { double a=hypot(hypot(cup_pts[3*i],cup_pts[3*i+1]), cup_pts[3*i+2]-G.zc); if (a>crad) crad=a; }

    Cup cup[NC];
    for (int i=0;i<NC;i++) {
        const double *s = init + 7*i;              /* mouth centre position + quaternion */
        memcpy(cup[i].q, s+3, 4*sizeof(double));
        quat2mat(cup[i].q, &cup[i].R);
        cup[i].x = add(v3(s[0],s[1],s[2]), rot(&cup[i].R, v3(0,0,G.zc)));
        cup[i].v = cup[i].w = v3(0,0,0);
    }
    Kin kin[MAXK];
    { int off=0, offp=0;
      for (int j=0;j<nkin;j++) {
        kin[j].npl=kin_npl[j];
        for (int i=0;i<kin[j].npl;i++) memcpy(kin[j].pl[i], kin_planes+4*(off+i), 4*sizeof(double));
        off+=kin[j].npl;
        kin[j].npt=kin_npt[j]; kin[j].pts=kin_pts+3*offp; offp+=kin[j].npt;
        kin[j].c=v3(kin_sphere[4*j],kin_sphere[4*j+1],kin_sphere[4*j+2]); kin[j].rad=kin_sphere[4*j+3];
      } }
    int ntot_kpt = 0; for (int j=0;j<nkin;j++) ntot_kpt += kin[j].npt;
    int nob = 1 + NC + nkin;                        /* obstacles for a cup point: table, cups, kinematic parts */
    double *xiA = (double*)calloc((size_t)NC*npts*nob*3, sizeof(double));
    double *xiB = (double*)calloc((size_t)NC*(ntot_kpt>0?ntot_kpt:1)*3, sizeof(double));
    V *wp = (V*)malloc(sizeof(V)*NC*npts);

    double T = tick*(nt-1);
    long nstep = (long)ceil(T/P.dt)+1;
    int io = 0;
    for (long st=0; st<=nstep && io<nout; st++) {
        double t = st*P.dt;
        while (io<nout && tout[io] <= t+1e-12) {
            for (int i=0;i<NC;i++) {
                V m = sub(cup[i].x, rot(&cup[i].R, v3(0,0,G.zc)));
                double *o = out + (io*NC+i)*7;
                o[0]=m.x; o[1]=m.y; o[2]=m.z; memcpy(o+3, cup[i].q, 4*sizeof(double));
            }
            io++;
        }
        if (io>=nout) break;

        /* kinematic poses and velocities */
        double s = t/tick; long a = (long)s; if (a>nt-2) a = nt-2; if (a<0) a = 0;
        double u = s-a; if (u>1) u=1;
        for (int j=0;j<nkin;j++) {
            const double *p0 = traj + (a*nkin+j)*12, *p1 = traj + ((a+1)*nkin+j)*12;
            Kin *o = &kin[j];
            o->x = v3(p0[0]+(p1[0]-p0[0])*u, p0[1]+(p1[1]-p0[1])*u, p0[2]+(p1[2]-p0[2])*u);
            o->v = mul(v3(p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2]), 1.0/tick);
            for (int i=0;i<9;i++) o->R.m[i] = p0[3+i]+(p1[3+i]-p0[3+i])*u;
            /* angular velocity from the skew part of R1 R0^T */
            double S[9];
            for (int r=0;r<3;r++) for (int c=0;c<3;c++) S[3*r+c]=p1[3+3*r]*p0[3+3*c]+p1[4+3*r]*p0[4+3*c]+p1[5+3*r]*p0[5+3*c];
            o->w = mul(v3(S[7]-S[5], S[2]-S[6], S[3]-S[1]), 0.5/tick);
            if (u>=1) { o->v=v3(0,0,0); o->w=v3(0,0,0); }
            o->xc = add(o->x, rot(&o->R, o->c));
        }
        for (int i=0;i<NC;i++) {
            cup[i].f = v3(0,0,-9.81*P.mass); cup[i].t = v3(0,0,0);
            for (int n=0;n<npts;n++) {
                V b = v3(cup_pts[3*n], cup_pts[3*n+1], cup_pts[3*n+2]-G.zc);
                wp[i*npts+n] = add(cup[i].x, rot(&cup[i].R, b));
            }
        }
        for (int i=0;i<NC;i++) {
            Cup *A = &cup[i];
            double *xi = xiA + (size_t)i*npts*nob*3;
            /* table */
            if (A->x.z - crad < G.z_table) {
                for (int n=0;n<npts;n++) {
                    V p = wp[i*npts+n]; double *x = xi + (n*nob+0)*3;
                    double d = G.z_table - p.z;
                    if (d <= 0) { x[0]=x[1]=x[2]=0; continue; }
                    V r = sub(p, A->x), vr = add(A->v, cross(A->w, r));
                    V f = contact(&P, P.k_table, P.c, P.mu_table, d, v3(0,0,1), vr, v3(0,0,0), x);
                    A->f = add(A->f, f); A->t = add(A->t, cross(r, f));
                }
            }
            /* other cups */
            for (int j=0;j<NC;j++) {
                if (j==i) continue;
                Cup *B = &cup[j];
                V dc = sub(A->x, B->x);
                if (dot(dc,dc) > 4*crad*crad) continue;
                V ub = irot(&B->R, mul(dc, 1.0/(sqrt(dot(dc,dc))+1e-9)));
                for (int n=0;n<npts;n++) {
                    V p = wp[i*npts+n]; double *x = xi + (n*nob+1+j)*3;
                    V q = irot(&B->R, sub(p, B->x)); q.z += G.zc;
                    double d; V nl;
                    if (!cone_pen_cup(&G, q, ub, &d, &nl)) { x[0]=x[1]=x[2]=0; continue; }
                    V nw = rot(&B->R, nl);
                    V ra = sub(p, A->x), rb = sub(p, B->x);
                    V vr = sub(add(A->v, cross(A->w, ra)), add(B->v, cross(B->w, rb)));
                    V f = contact(&P, P.k, P.c, P.mu_cup, d, nw, vr, B->w, x);
                    A->f = add(A->f, f); A->t = add(A->t, cross(ra, f));
                    B->f = sub(B->f, f); B->t = sub(B->t, cross(rb, f));
                }
            }
            /* kinematic parts: cup points inside the part, then part points inside the cup */
            int kp = 0;
            for (int j=0;j<nkin;j++) {
                Kin *o = &kin[j];
                V dc = sub(A->x, o->xc);
                if (dot(dc,dc) > (crad+o->rad)*(crad+o->rad)) { kp += o->npt; continue; }
                for (int n=0;n<npts;n++) {
                    V p = wp[i*npts+n]; double *x = xi + (n*nob+1+NC+j)*3;
                    V q = irot(&o->R, sub(p, o->x));
                    double d; V nl;
                    if (!poly_pen(o, q, &d, &nl)) { x[0]=x[1]=x[2]=0; continue; }
                    V nw = rot(&o->R, nl);
                    V ra = sub(p, A->x);
                    V vr = sub(add(A->v, cross(A->w, ra)), add(o->v, cross(o->w, sub(p, o->x))));
                    V f = contact(&P, P.k_hand, P.c_hand, P.mu_hand, d, nw, vr, o->w, x);
                    A->f = add(A->f, f); A->t = add(A->t, cross(ra, f));
                }
                for (int n=0;n<o->npt;n++, kp++) {
                    V p = add(o->x, rot(&o->R, v3(o->pts[3*n], o->pts[3*n+1], o->pts[3*n+2])));
                    double *x = xiB + ((size_t)i*ntot_kpt+kp)*3;
                    V q = irot(&A->R, sub(p, A->x)); q.z += G.zc;
                    double d; V nl;
                    if (!cone_pen(&G, q, &d, &nl)) { x[0]=x[1]=x[2]=0; continue; }
                    /* force on the cup points against the cup's outward normal */
                    V nw = mul(rot(&A->R, nl), -1.0);
                    V ra = sub(p, A->x);
                    V vr = sub(add(A->v, cross(A->w, ra)), add(o->v, cross(o->w, sub(p, o->x))));
                    V f = contact(&P, P.k_hand, P.c_hand, P.mu_hand, d, nw, vr, o->w, x);
                    A->f = add(A->f, f); A->t = add(A->t, cross(ra, f));
                }
            }
        }
        /* integrate (semi-implicit Euler) */
        for (int i=0;i<NC;i++) {
            Cup *A = &cup[i];
            A->v = add(A->v, mul(A->f, P.dt/P.mass));
            V wb = irot(&A->R, A->w), tb = irot(&A->R, A->t);
            V Iw = v3(G.Ixx*wb.x, G.Ixx*wb.y, G.Izz*wb.z);
            V gy = cross(wb, Iw);
            wb.x += P.dt*(tb.x-gy.x)/G.Ixx; wb.y += P.dt*(tb.y-gy.y)/G.Ixx; wb.z += P.dt*(tb.z-gy.z)/G.Izz;
            A->w = rot(&A->R, wb);
            A->x = add(A->x, mul(A->v, P.dt));
            double *q = A->q, wx=A->w.x, wy=A->w.y, wz=A->w.z, h=0.5*P.dt;
            double nq[4] = { q[0]+h*(-wx*q[1]-wy*q[2]-wz*q[3]), q[1]+h*( wx*q[0]+wy*q[3]-wz*q[2]),
                             q[2]+h*(-wx*q[3]+wy*q[0]+wz*q[1]), q[3]+h*( wx*q[2]-wy*q[1]+wz*q[0]) };
            double nn = sqrt(nq[0]*nq[0]+nq[1]*nq[1]+nq[2]*nq[2]+nq[3]*nq[3]);
            for (int r=0;r<4;r++) q[r]=nq[r]/nn;
            quat2mat(q, &A->R);
        }
    }
    while (io<nout) {   /* requested times past the end of the motion: repeat the last state */
        for (int i=0;i<NC;i++) {
            V m = sub(cup[i].x, rot(&cup[i].R, v3(0,0,G.zc)));
            double *o = out + (io*NC+i)*7;
            o[0]=m.x; o[1]=m.y; o[2]=m.z; memcpy(o+3, cup[i].q, 4*sizeof(double));
        }
        io++;
    }
    free(xiA); free(xiB); free(wp);
    return 0;
}

/* ---------------------------------------------------------------- z-buffer triangle rasteriser.
 * tri: n x 3 x 3 (u, v, depth>0), col: n x 3 x 3 (colour per vertex), id: n labels.
 * zbuf holds 1/depth (0 = empty); larger is closer. */
void raster(const double *tri, const float *col, const int *id, int n, int W, int H,
            float *zbuf, unsigned char *img, int *idbuf)
{
    for (int t=0;t<n;t++) {
        const double *a=tri+9*t, *b=a+3, *c=a+6;
        if (a[2]<=0.02 || b[2]<=0.02 || c[2]<=0.02) continue;
        double area=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
        if (fabs(area)<1e-9) continue;
        double mnx=fmin(a[0],fmin(b[0],c[0])), mxx=fmax(a[0],fmax(b[0],c[0]));
        double mny=fmin(a[1],fmin(b[1],c[1])), mxy=fmax(a[1],fmax(b[1],c[1]));
        if (mxx<0||mxy<0||mnx>W||mny>H) continue;
        int x0=mnx<0?0:(int)mnx, x1=mxx>W-1?W-1:(int)ceil(mxx);
        int y0=mny<0?0:(int)mny, y1=mxy>H-1?H-1:(int)ceil(mxy);
        double ia=1.0/area, za=1.0/a[2], zb=1.0/b[2], zc=1.0/c[2];
        for (int y=y0;y<=y1;y++) for (int x=x0;x<=x1;x++) {
            double px=x, py=y;
            double wa=((b[0]-px)*(c[1]-py)-(b[1]-py)*(c[0]-px))*ia;
            double wb=((c[0]-px)*(a[1]-py)-(c[1]-py)*(a[0]-px))*ia;
            double wc=1-wa-wb;
            if (wa<-1e-7||wb<-1e-7||wc<-1e-7) continue;
            float z=(float)(wa*za+wb*zb+wc*zc);
            int k=y*W+x;
            if (z<=zbuf[k]) continue;
            zbuf[k]=z;
            if (idbuf) idbuf[k]=id[t];
            if (img) {
                const float *ca=col+9*t;
                for (int d=0;d<3;d++) {
                    float v=(float)(wa*ca[d]+wb*ca[3+d]+wc*ca[6+d]);
                    img[3*k+d]=(unsigned char)(v<0?0:v>255?255:v);
                }
            }
        }
    }
}
