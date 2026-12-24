/* Physics and rasteriser core of the simulator (XPBD ribbon, convex contacts, Coulomb friction).
 * Build: gcc -O3 -march=x86-64-v3 -ffast-math -shared -fPIC simcore.c -o simcore.so -lm
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define MAXHEX 64

typedef struct {
    double radius, mu_table, mu_peg, mu_robot, damping, mass, gravity, board_off;
    double zt, peg_len, peg_rs, peg_rc, peg_tc, mu_self, self_radius, iters, kdamp, radius_finger, mu_finger, pinch_force, mu_pinch;
} Par;

static inline void friction(double *x, const double *xp, const double *disp, const double *n, double depth, double mu) {
    double d0 = x[0] - xp[0] - disp[0], d1 = x[1] - xp[1] - disp[1], d2 = x[2] - xp[2] - disp[2];
    double dn = d0 * n[0] + d1 * n[1] + d2 * n[2];
    d0 -= dn * n[0]; d1 -= dn * n[1]; d2 -= dn * n[2];
    double tl = sqrt(d0 * d0 + d1 * d1 + d2 * d2);
    if (tl < 1e-12) return;
    double lim = mu * depth;
    double s = tl <= lim ? 1.0 : lim / tl;
    x[0] -= s * d0; x[1] -= s * d1; x[2] -= s * d2;
}

/*  X,V: np particles (N columns around the loop, R rows across the width), index = col*R+row
 *  T: nT samples x nlink x 12 (row-major 3x4) link->world, one sample every `sub` substeps
 *  planes: nhex x 6 x 4 (n, d) in link coordinates, inside when n.p-d<0
 */
void simulate(int np, double *X, double *V, int R,
              int ncons, const int *ci, const int *cj, const double *rest, const double *compl_,
              int nbend, const int *bend, const double *bendrest, const double *bendcompl,
              int ntw, const int *tw, const double *twrest, const double *twarea, const double *twcompl,
              int nhex, const double *planes, const double *bsph, const int *hexlink, const int *hexfinger,
              int nT, const double *T, int nlink, int sub, double dt,
              int npeg, const double *pegbase, const double *axis,
              const double *parv, int every, double *out)
{
    const Par *P = (const Par *)parv;
    double *Xp = (double *)malloc(sizeof(double) * np * 3);
    double w = 1.0 / P->mass;
    double *al = (double *)malloc(sizeof(double) * ncons);
    for (int c = 0; c < ncons; c++) al[c] = 1.0 / (2 * w + compl_[c] / (dt * dt));
    double *bl = (double *)malloc(sizeof(double) * (nbend > 0 ? nbend : 1));
    for (int c = 0; c < nbend; c++) bl[c] = 1.0 / (w * (2.0 / 3.0) + bendcompl[c] / (dt * dt));
    long nsteps = (long)(nT - 1) * sub;
    double Mnow[MAXHEX][12], Mprev[MAXHEX][12];
    double cw[MAXHEX][3];
    int nout = 0;
    int N = np / R;
    /* self-collision grid */
    double sr = P->self_radius;
    int *head = NULL, *next = NULL;
    const int HS = 4096;
    if (sr > 0) { head = (int *)malloc(sizeof(int) * HS); next = (int *)malloc(sizeof(int) * np); }
    int iters = (int)P->iters; if (iters < 1) iters = 1;
    double damp = 1.0 - P->damping * dt; if (damp < 0) damp = 0;
    double ax[3] = {axis[0], axis[1], axis[2]};

    for (int h = 0; h < nhex; h++) memcpy(Mnow[h], T + (size_t)hexlink[h] * 12, sizeof(double) * 12);
    if (out) { memcpy(out, X, sizeof(double) * np * 3); nout = 1; }
    for (long s = 0; s < nsteps; s++) {
        long i0 = s / sub; double f = (double)(s % sub + 1) / sub;
        for (int h = 0; h < nhex; h++) {
            const double *a = T + (size_t)(i0 * nlink + hexlink[h]) * 12;
            const double *b = T + (size_t)((i0 + 1) * nlink + hexlink[h]) * 12;
            memcpy(Mprev[h], Mnow[h], sizeof(double) * 12);
            for (int k = 0; k < 12; k++) Mnow[h][k] = a[k] + f * (b[k] - a[k]);
            const double *c = bsph + 4 * h;
            for (int r = 0; r < 3; r++)
                cw[h][r] = Mnow[h][4 * r] * c[0] + Mnow[h][4 * r + 1] * c[1] + Mnow[h][4 * r + 2] * c[2] + Mnow[h][4 * r + 3];
        }
        for (int i = 0; i < np; i++) {
            double *x = X + 3 * i, *v = V + 3 * i;
            v[2] -= P->gravity * dt;
            v[0] *= damp; v[1] *= damp; v[2] *= damp;
            Xp[3 * i] = x[0]; Xp[3 * i + 1] = x[1]; Xp[3 * i + 2] = x[2];
            x[0] += dt * v[0]; x[1] += dt * v[1]; x[2] += dt * v[2];
        }
        double lo[3] = {1e9, 1e9, 1e9}, hi[3] = {-1e9, -1e9, -1e9};
        for (int i = 0; i < 3 * np; i++) { double v = X[i]; if (v < lo[i % 3]) lo[i % 3] = v; if (v > hi[i % 3]) hi[i % 3] = v; }
        int nact = 0, act[MAXHEX];
        for (int h = 0; h < nhex; h++) {
            double br = bsph[4 * h + 3] + 0.015, d2 = 0;
            for (int a = 0; a < 3; a++) {
                double e = cw[h][a] < lo[a] ? lo[a] - cw[h][a] : (cw[h][a] > hi[a] ? cw[h][a] - hi[a] : 0);
                d2 += e * e;
            }
            if (d2 < br * br) act[nact++] = h;
        }
        for (int it = 0; it < iters; it++) {
            /* internal constraints, sweeping direction alternates to avoid drift */
            int rev = (int)((s + it) & 1);
            for (int k = 0; k < ncons; k++) {
                int c = rev ? ncons - 1 - k : k;
                double *a = X + 3 * ci[c], *b = X + 3 * cj[c];
                double d0 = a[0] - b[0], d1 = a[1] - b[1], d2 = a[2] - b[2];
                double l = sqrt(d0 * d0 + d1 * d1 + d2 * d2);
                if (l < 1e-9) continue;
                const double *ap = Xp + 3 * ci[c], *bp = Xp + 3 * cj[c];
                double dv = ((d0 - (ap[0] - bp[0])) * d0 + (d1 - (ap[1] - bp[1])) * d1 + (d2 - (ap[2] - bp[2])) * d2) / l;
                double dl = -((l - rest[c]) * al[c] * w + 0.5 * P->kdamp * dv) / l;
                a[0] += dl * d0; a[1] += dl * d1; a[2] += dl * d2;
                b[0] -= dl * d0; b[1] -= dl * d1; b[2] -= dl * d2;
            }
            /* bending: height of the middle node over the centroid of the triple (linear near the rest shape) */
            for (int k = 0; k < nbend; k++) {
                int c = rev ? nbend - 1 - k : k;
                double *a = X + 3 * bend[3 * c], *b = X + 3 * bend[3 * c + 1], *d = X + 3 * bend[3 * c + 2];
                double h0 = (2 * b[0] - a[0] - d[0]) / 3, h1 = (2 * b[1] - a[1] - d[1]) / 3, h2 = (2 * b[2] - a[2] - d[2]) / 3;
                double h = sqrt(h0 * h0 + h1 * h1 + h2 * h2);
                if (h < 1e-7) continue;
                const double *ap = Xp + 3 * bend[3 * c], *bp = Xp + 3 * bend[3 * c + 1], *dp = Xp + 3 * bend[3 * c + 2];
                double hv = ((h0 - (2 * bp[0] - ap[0] - dp[0]) / 3) * h0 + (h1 - (2 * bp[1] - ap[1] - dp[1]) / 3) * h1 +
                             (h2 - (2 * bp[2] - ap[2] - dp[2]) / 3) * h2) / h;
                double dl = -((h - bendrest[c]) + P->kdamp * hv) * bl[c] * w / h;
                double f = dl * 2.0 / 3.0;
                b[0] += f * h0; b[1] += f * h1; b[2] += f * h2;
                f *= 0.5;
                a[0] -= f * h0; a[1] -= f * h1; a[2] -= f * h2;
                d[0] -= f * h0; d[1] -= f * h1; d[2] -= f * h2;
            }
            /* torsion: the fourth corner of a cross-width quad keeps its height over the other three */
            for (int k = 0; k < ntw; k++) {
                int c = rev ? ntw - 1 - k : k;
                double *p0 = X + 3 * tw[4 * c], *p1 = X + 3 * tw[4 * c + 1], *p2 = X + 3 * tw[4 * c + 2], *p3 = X + 3 * tw[4 * c + 3];
                double a0 = p1[0] - p0[0], a1 = p1[1] - p0[1], a2 = p1[2] - p0[2];
                double b0 = p2[0] - p0[0], b1 = p2[1] - p0[1], b2 = p2[2] - p0[2];
                double d0 = p3[0] - p0[0], d1 = p3[1] - p0[1], d2 = p3[2] - p0[2];
                double ia = 1.0 / twarea[c];
                double g3[3] = {(a1 * b2 - a2 * b1) * ia, (a2 * b0 - a0 * b2) * ia, (a0 * b1 - a1 * b0) * ia};
                double g1[3] = {(b1 * d2 - b2 * d1) * ia, (b2 * d0 - b0 * d2) * ia, (b0 * d1 - b1 * d0) * ia};
                double g2[3] = {(d1 * a2 - d2 * a1) * ia, (d2 * a0 - d0 * a2) * ia, (d0 * a1 - d1 * a0) * ia};
                double g0[3] = {-g1[0] - g2[0] - g3[0], -g1[1] - g2[1] - g3[1], -g1[2] - g2[2] - g3[2]};
                double C = g3[0] * d0 + g3[1] * d1 + g3[2] * d2 - twrest[c];
                double nn = 0;
                for (int a = 0; a < 3; a++) nn += g0[a] * g0[a] + g1[a] * g1[a] + g2[a] * g2[a] + g3[a] * g3[a];
                double dl = -C * w / (w * nn + twcompl[c] / (dt * dt));
                for (int a = 0; a < 3; a++) { p0[a] += dl * g0[a]; p1[a] += dl * g1[a]; p2[a] += dl * g2[a]; p3[a] += dl * g3[a]; }
            }
            /* contacts */
            for (int i = 0; i < np; i++) {
                double *x = X + 3 * i; const double *xp = Xp + 3 * i;
                double r = P->radius;
                double zero[3] = {0, 0, 0};
                /* table */
                if (x[2] < P->zt + r) {
                    double depth = P->zt + r - x[2];
                    x[2] += depth;
                    double n[3] = {0, 0, 1};
                    friction(x, xp, zero, n, depth, P->mu_table);
                }
                /* board */
                double sb = ax[0] * x[0] + ax[1] * x[1] + ax[2] * x[2];
                if (sb > P->board_off - r) {
                    double depth = sb - (P->board_off - r);
                    x[0] -= depth * ax[0]; x[1] -= depth * ax[1]; x[2] -= depth * ax[2];
                    double n[3] = {-ax[0], -ax[1], -ax[2]};
                    friction(x, xp, zero, n, depth, P->mu_peg);
                }
                /* pegs: two stacked cylinders (shaft and retaining cap) along -axis from the board */
                if (sb > P->board_off - P->peg_len - r - 0.002) {
                    for (int q = 0; q < npeg; q++) {
                        double p0 = x[0] - pegbase[3 * q], p1 = x[1] - pegbase[3 * q + 1], p2 = x[2] - pegbase[3 * q + 2];
                        double a = -(p0 * ax[0] + p1 * ax[1] + p2 * ax[2]);
                        double u0 = p0 + a * ax[0], u1 = p1 + a * ax[1], u2 = p2 + a * ax[2];
                        double rho2 = u0 * u0 + u1 * u1 + u2 * u2;
                        if (rho2 > (P->peg_rc + r) * (P->peg_rc + r)) continue;
                        double rho = sqrt(rho2) + 1e-12;
                        for (int piece = 0; piece < 2; piece++) {
                            double a0 = piece ? P->peg_len - P->peg_tc : -0.01;
                            double a1 = piece ? P->peg_len : P->peg_len - P->peg_tc;
                            double Rr = piece ? P->peg_rc : P->peg_rs;
                            double dr = rho - Rr, d0a = a0 - a, d1a = a - a1;
                            double da = d0a > d1a ? d0a : d1a;
                            double sd = dr > da ? dr : da;
                            if (sd >= r) continue;
                            double depth = r - sd, n[3];
                            if (dr > da) { n[0] = u0 / rho; n[1] = u1 / rho; n[2] = u2 / rho; }
                            else {
                                double sg = d0a > d1a ? -1.0 : 1.0; /* sign along +a */
                                n[0] = -sg * ax[0]; n[1] = -sg * ax[1]; n[2] = -sg * ax[2];
                            }
                            x[0] += depth * n[0]; x[1] += depth * n[1]; x[2] += depth * n[2];
                            friction(x, xp, zero, n, depth, P->mu_peg);
                        }
                    }
                }
                /* robot */
                int jaws = 0; const double *Jn = NULL, *Jo = NULL;
                for (int ka = 0; ka < nact; ka++) {
                    int h = act[ka];
                    double rr = hexfinger[h] ? P->radius_finger : P->radius;
                    double e0 = x[0] - cw[h][0], e1 = x[1] - cw[h][1], e2 = x[2] - cw[h][2];
                    double br = bsph[4 * h + 3] + rr;
                    if (e0 * e0 + e1 * e1 + e2 * e2 > br * br) continue;
                    const double *M = Mnow[h];
                    double q0 = x[0] - M[3], q1 = x[1] - M[7], q2 = x[2] - M[11];
                    double l0 = M[0] * q0 + M[4] * q1 + M[8] * q2;
                    double l1 = M[1] * q0 + M[5] * q1 + M[9] * q2;
                    double l2 = M[2] * q0 + M[6] * q1 + M[10] * q2;
                    const double *pl = planes + 24 * h;
                    double best = -1e9; int bi = 0;
                    for (int k = 0; k < 6; k++) {
                        double sdv = pl[4 * k] * l0 + pl[4 * k + 1] * l1 + pl[4 * k + 2] * l2 - pl[4 * k + 3];
                        if (sdv > best) { best = sdv; bi = k; if (best >= rr) break; }
                    }
                    if (best >= rr) continue;
                    double depth = rr - best;
                    const double *nl = pl + 4 * bi;
                    double n[3];
                    for (int a = 0; a < 3; a++) n[a] = M[4 * a] * nl[0] + M[4 * a + 1] * nl[1] + M[4 * a + 2] * nl[2];
                    x[0] += depth * n[0]; x[1] += depth * n[1]; x[2] += depth * n[2];
                    /* motion of the body point under the particle */
                    const double *Mo = Mprev[h];
                    double disp[3];
                    for (int a = 0; a < 3; a++)
                        disp[a] = (M[4 * a] - Mo[4 * a]) * l0 + (M[4 * a + 1] - Mo[4 * a + 1]) * l1 +
                                  (M[4 * a + 2] - Mo[4 * a + 2]) * l2 + (M[4 * a + 3] - Mo[4 * a + 3]);
                    friction(x, xp, disp, n, depth, hexfinger[h] ? P->mu_finger : P->mu_robot);
                    if (hexfinger[h]) {
                        jaws |= hexfinger[h];
                        if (hexfinger[h] == 1) { Jn = M; Jo = Mprev[h]; }
                    }
                }
                /* Squeezed between both jaws: the servo presses with a force, not just with the overlap of this
                 * step, so Coulomb friction can hold up to mu*F against the band tension (all from contact). */
                if (jaws == 3 && P->pinch_force > 0) {
                    double q0 = x[0] - Jn[3], q1 = x[1] - Jn[7], q2 = x[2] - Jn[11];
                    double l0 = Jn[0] * q0 + Jn[4] * q1 + Jn[8] * q2;
                    double l1 = Jn[1] * q0 + Jn[5] * q1 + Jn[9] * q2;
                    double l2 = Jn[2] * q0 + Jn[6] * q1 + Jn[10] * q2;
                    double disp[3], n[3] = {Jn[0], Jn[4], Jn[8]};
                    for (int a = 0; a < 3; a++)
                        disp[a] = (Jn[4 * a] - Jo[4 * a]) * l0 + (Jn[4 * a + 1] - Jo[4 * a + 1]) * l1 +
                                  (Jn[4 * a + 2] - Jo[4 * a + 2]) * l2 + (Jn[4 * a + 3] - Jo[4 * a + 3]);
                    friction(x, xp, disp, n, P->pinch_force * dt * dt * w, P->mu_pinch);
                }
            }
        }
        /* band-band contact between points far apart along the loop */
        if (sr > 0 && (s & 1) == 0) {
            double inv = 1.0 / (2 * sr);
            memset(head, -1, sizeof(int) * HS);
            for (int i = 0; i < np; i++) {
                double *x = X + 3 * i;
                int gx = (int)floor(x[0] * inv), gy = (int)floor(x[1] * inv), gz = (int)floor(x[2] * inv);
                unsigned hk = ((unsigned)(gx * 73856093) ^ (unsigned)(gy * 19349663) ^ (unsigned)(gz * 83492791)) % HS;
                next[i] = head[hk]; head[hk] = i;
            }
            for (int i = 0; i < np; i++) {
                double *x = X + 3 * i;
                int gx = (int)floor(x[0] * inv - 0.5), gy = (int)floor(x[1] * inv - 0.5), gz = (int)floor(x[2] * inv - 0.5);
                for (int dx = 0; dx < 2; dx++) for (int dy = 0; dy < 2; dy++) for (int dz = 0; dz < 2; dz++) {
                    unsigned hk = ((unsigned)((gx + dx) * 73856093) ^ (unsigned)((gy + dy) * 19349663) ^ (unsigned)((gz + dz) * 83492791)) % HS;
                    for (int j = head[hk]; j >= 0; j = next[j]) {
                        if (j <= i) continue;
                        int dc = abs(i / R - j / R); if (dc > N / 2) dc = N - dc;
                        if (dc < 5) continue;
                        double *y = X + 3 * j;
                        double d0 = x[0] - y[0], d1 = x[1] - y[1], d2 = x[2] - y[2];
                        double l2 = d0 * d0 + d1 * d1 + d2 * d2;
                        if (l2 >= 4 * sr * sr || l2 < 1e-14) continue;
                        double l = sqrt(l2), depth = 2 * sr - l, n[3] = {d0 / l, d1 / l, d2 / l};
                        /* relative friction between the two */
                        double r0 = (x[0] - Xp[3 * i]) - (y[0] - Xp[3 * j]);
                        double r1 = (x[1] - Xp[3 * i + 1]) - (y[1] - Xp[3 * j + 1]);
                        double r2 = (x[2] - Xp[3 * i + 2]) - (y[2] - Xp[3 * j + 2]);
                        double rn = r0 * n[0] + r1 * n[1] + r2 * n[2];
                        r0 -= rn * n[0]; r1 -= rn * n[1]; r2 -= rn * n[2];
                        double tl = sqrt(r0 * r0 + r1 * r1 + r2 * r2);
                        double sc = tl > 1e-12 ? (tl <= P->mu_self * depth ? 1.0 : P->mu_self * depth / tl) : 0;
                        double c0 = 0.5 * (depth * n[0] - sc * r0), c1 = 0.5 * (depth * n[1] - sc * r1), c2 = 0.5 * (depth * n[2] - sc * r2);
                        x[0] += c0; x[1] += c1; x[2] += c2; y[0] -= c0; y[1] -= c1; y[2] -= c2;
                    }
                }
            }
        }
        for (int i = 0; i < 3 * np; i++) {
            V[i] = (X[i] - Xp[i]) / dt;
            if (V[i] > 3.0) V[i] = 3.0; else if (V[i] < -3.0) V[i] = -3.0;
        }
        if (out && (s + 1) % every == 0) { memcpy(out + (size_t)nout * np * 3, X, sizeof(double) * np * 3); nout++; }
    }
    free(Xp); free(al); free(bl); free(head); free(next);
}

/* z-buffer triangle rasteriser. v: nv x 3 (screen x, screen y, camera depth); tri: nt x 3.
 * depth must be initialised to a large value, ids to -1. Perspective-correct depth (1/z is linear). */
void raster(const double *v, int nt, const int *tri, const int *id, int W, int H, float *depth, int32_t *ids)
{
    for (int t = 0; t < nt; t++) {
        const double *a = v + 3 * tri[3 * t], *b = v + 3 * tri[3 * t + 1], *c = v + 3 * tri[3 * t + 2];
        if (a[2] < 0.02 || b[2] < 0.02 || c[2] < 0.02) continue;
        double area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        if (fabs(area) < 1e-9) continue;
        double minx = fmin(a[0], fmin(b[0], c[0])), maxx = fmax(a[0], fmax(b[0], c[0]));
        double miny = fmin(a[1], fmin(b[1], c[1])), maxy = fmax(a[1], fmax(b[1], c[1]));
        if (maxx < 0 || maxy < 0 || minx > W - 1 || miny > H - 1) continue;
        int x0 = minx < 0 ? 0 : (int)ceil(minx), x1 = maxx > W - 1 ? W - 1 : (int)floor(maxx);
        int y0 = miny < 0 ? 0 : (int)ceil(miny), y1 = maxy > H - 1 ? H - 1 : (int)floor(maxy);
        double ia = 1.0 / a[2], ib = 1.0 / b[2], ic = 1.0 / c[2], inv = 1.0 / area;
        for (int y = y0; y <= y1; y++) {
            for (int x = x0; x <= x1; x++) {
                double w0 = ((b[0] - x) * (c[1] - y) - (b[1] - y) * (c[0] - x)) * inv;
                double w1 = ((c[0] - x) * (a[1] - y) - (c[1] - y) * (a[0] - x)) * inv;
                double w2 = 1.0 - w0 - w1;
                if (w0 < -1e-7 || w1 < -1e-7 || w2 < -1e-7) continue;
                float z = (float)(1.0 / (w0 * ia + w1 * ib + w2 * ic));
                size_t o = (size_t)y * W + x;
                if (z < depth[o]) { depth[o] = z; ids[o] = id[t]; }
            }
        }
    }
}
