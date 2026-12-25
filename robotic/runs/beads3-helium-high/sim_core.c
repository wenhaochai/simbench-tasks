#include <math.h>
#include <string.h>
#include <stdlib.h>

#define MAX_CELLS (128 * 128)

typedef struct {
    double px, py, pz;     // ferrule world pos
    double ppx, ppy, ppz;  // prev ferrule world pos
    double bx, by, bz;     // brush x (width) axis
    double yx, yy, yz;     // brush y (normal) axis
    double zx, zy, zz;     // brush z (along bristles) axis
    double pyx, pyy, pyz;  // prev brush y axis
    double nhx, nhy;       // horizontal unit normal on table (parallel to yx,yy)
    double nwx, nwy;       // horizontal unit width axis
    double vx, vy, vz;     // ferrule velocity
    double cos_t;
} BrushState;

// Pure 3D/2.5D incompressible Gauss-Seidel PBD granular bead simulation!
// Obeys contact, Coulomb friction, gravity, and inelastic collisions only.
void step_beads(
    int N,
    double *pos,      // (N, 3)
    double *vel,      // (N, 3)
    double *pos_prev, // (N, 3)
    double *s_prev,   // (N, 2)
    double *lxp_prev, // (N, 2)
    int n_brushes,
    const double *br_data, // (n_brushes, 26)
    int substeps,
    double dt_frame,
    double r_bead,
    double z_table,
    double hw,
    double ht,
    double L_b,
    double mu_bb,
    double mu_tbl,
    double mu_br,
    double bb_relax,
    int bb_iters,
    double vel_damp,
    int allow_3d,
    double z_max_h,
    double br_tip_pad
) {
    double dt = dt_frame / substeps;
    double g = 9.81;
    double d_min = 2.0 * r_bead;
    double d_min2 = d_min * d_min;
    double eff_half = 0.5 * ht + r_bead;
    double z_floor = z_table + r_bead;
    double z_cap = z_floor + z_max_h;

    // Spatial hash grid bounds (covering [-0.4, 1.0] in x and [-0.3, 1.1] in y)
    const int G = 128;
    double gx0 = -0.1, gy0 = -0.1;
    double cell = d_min * 1.05;
    if (cell < 0.007) cell = 0.007;
    double inv_cell = 1.0 / cell;

    int *head = (int *)malloc(MAX_CELLS * sizeof(int));
    int *next = (int *)malloc(N * sizeof(int));
    if (!head || !next) { free(head); free(next); return; }

    for (int sub = 0; sub < substeps; sub++) {
        // Interpolate brush poses for this substep (simple linear interp provided in br_data per substep?
        // Actually caller passes start/end or per-substep; here br_data has (n_brushes, 2, 18) for a0/a1?
        // Better: caller calls step_substep once per substep, OR br_data is flat (substeps, n_brushes, 26)!)
        const double *bs = br_data + sub * n_brushes * 26;

        memcpy(pos_prev, pos, (size_t)N * 3 * sizeof(double));

        // 1. Gravity + table Coulomb friction before advancing
        for (int i = 0; i < N; i++) {
            double *v = vel + 3 * i;
            double *p = pos + 3 * i;
            v[2] -= g * dt;
            if (p[2] <= z_floor + 2e-4) {
                double vh = hypot(v[0], v[1]);
                double dv = mu_tbl * g * dt;
                if (vh > 1e-9) {
                    double sc = (vh > dv) ? ((vh - dv) / vh) : 0.0;
                    v[0] *= sc; v[1] *= sc;
                }
            }
            p[0] += v[0] * dt;
            p[1] += v[1] * dt;
            p[2] += v[2] * dt;
        }

        // Remember each bead's signed side at start of substep
        for (int b = 0; b < n_brushes; b++) {
            const double *bd = bs + b * 26;
            if (bd[25] < 0.5) continue; // inactive
            double ppx = bd[3], ppy = bd[4], ppz = bd[5];
            double pyx = bd[15], pyy = bd[16], pyz = bd[17];
            double bxx = bd[6], bxy = bd[7], bxz = bd[8];
            for (int i = 0; i < N; i++) {
                double dx = pos_prev[3*i] - ppx;
                double dy = pos_prev[3*i+1] - ppy;
                double dz = pos_prev[3*i+2] - ppz;
                s_prev[2*i + b] = dx * pyx + dy * pyy + dz * pyz;
                lxp_prev[2*i + b] = dx * bxx + dy * bxy + dz * bxz;
            }
        }

        // 2. Iterative Gauss-Seidel PBD (brush + bead-bead + table)
        for (int it = 0; it < bb_iters; it++) {
            // 2a. Swept brush-bead contact
            for (int b = 0; b < n_brushes; b++) {
                const double *bd = bs + b * 26;
                if (bd[25] < 0.5) continue;
                double px = bd[0], py = bd[1], pz = bd[2];
                double bxx = bd[6], bxy = bd[7], bxz = bd[8];
                double yx = bd[9], yy = bd[10], yz = bd[11];
                double zx = bd[12], zy = bd[13], zz = bd[14];
                double nhx = bd[18], nhy = bd[19];
                double nwx = bd[20], nwy = bd[21];
                double vx = bd[22], vy = bd[23];
                double cos_t = bd[24];
                double v_bx = vx * nwx + vy * nwy;

                for (int i = 0; i < N; i++) {
                    double *p = pos + 3 * i;
                    double dx = p[0] - px, dy = p[1] - py, dz = p[2] - pz;
                    double lx = dx * bxx + dy * bxy + dz * bxz;
                    double ly = dx * yx  + dy * yy  + dz * yz;
                    double lz = dx * zx  + dy * zy  + dz * zz;
                    if (fabs(lx) >= hw + r_bead) continue;
                    if (lz <= -0.01 || lz >= L_b + r_bead + br_tip_pad) continue;
                    double sp = s_prev[2*i + b];
                    int crossed = (sp * ly < 0.0) && (fabs(sp) < 0.045);
                    int inside = (fabs(ly) < eff_half);
                    if (!crossed && !inside) continue;

                    double sgn = (sp >= 0.0) ? 1.0 : -1.0;
                    double lxp = lxp_prev[2*i + b];
                    if (fabs(lxp) > hw + 0.001) {
                        double sx = (lxp >= 0.0) ? 1.0 : -1.0;
                        double penx = (hw + r_bead) - sx * lx;
                        if (penx > 0.0) {
                            p[0] += sx * penx * nwx;
                            p[1] += sx * penx * nwy;
                        }
                    } else {
                        double peny = eff_half - sgn * ly;
                        if (peny > 0.0) {
                            double d_push = sgn * peny / cos_t;
                            p[0] += d_push * nhx;
                            p[1] += d_push * nhy;
                            if (mu_br > 0.0) {
                                double drx = (p[0] - pos_prev[3*i]) * nwx + (p[1] - pos_prev[3*i+1]) * nwy - v_bx * dt;
                                double lim = mu_br * fabs(peny);
                                if (drx > lim) drx = lim;
                                else if (drx < -lim) drx = -lim;
                                p[0] -= drx * nwx;
                                p[1] -= drx * nwy;
                            }
                        }
                    }
                }
            }

            // 2b. Build spatial hash grid for bead-bead Gauss-Seidel
            memset(head, -1, sizeof(int) * MAX_CELLS);
            for (int i = 0; i < N; i++) {
                int cx = (int)((pos[3*i] - gx0) * inv_cell);
                int cy = (int)((pos[3*i+1] - gy0) * inv_cell);
                if (cx < 0) cx = 0; else if (cx >= G) cx = G - 1;
                if (cy < 0) cy = 0; else if (cy >= G) cy = G - 1;
                int c = cy * G + cx;
                next[i] = head[c];
                head[c] = i;
            }

            // Alternate sweep direction on even/odd iterations for symmetric wave propagation!
            int start = (it & 1) ? (N - 1) : 0;
            int end   = (it & 1) ? -1 : N;
            int inc   = (it & 1) ? -1 : 1;
            for (int i = start; i != end; i += inc) {
                double *pi = pos + 3 * i;
                double *ppi = pos_prev + 3 * i;
                int cx = (int)((pi[0] - gx0) * inv_cell);
                int cy = (int)((pi[1] - gy0) * inv_cell);
                if (cx < 0) cx = 0; else if (cx >= G) cx = G - 1;
                if (cy < 0) cy = 0; else if (cy >= G) cy = G - 1;
                int x0 = (cx > 0) ? cx - 1 : 0;
                int x1 = (cx < G - 1) ? cx + 1 : G - 1;
                int y0 = (cy > 0) ? cy - 1 : 0;
                int y1 = (cy < G - 1) ? cy + 1 : G - 1;
                for (int ny = y0; ny <= y1; ny++) {
                    int base = ny * G;
                    for (int nx = x0; nx <= x1; nx++) {
                        int j = head[base + nx];
                        while (j != -1) {
                            if (j > i) {
                                double *pj = pos + 3 * j;
                                double dx = pj[0] - pi[0];
                                double dy = pj[1] - pi[1];
                                double dz = allow_3d ? (pj[2] - pi[2]) : 0.0;
                                double d2 = dx*dx + dy*dy + dz*dz;
                                if (d2 > 1e-18 && d2 < d_min2) {
                                    double d = sqrt(d2);
                                    double inv_d = 1.0 / d;
                                    double nx_ = dx * inv_d, ny_ = dy * inv_d, nz_ = dz * inv_d;
                                    double ov = d_min - d;
                                    double corr = 0.5 * bb_relax * ov;
                                    double dcx = corr * nx_, dcy = corr * ny_, dcz = corr * nz_;
                                    pi[0] -= dcx; pi[1] -= dcy; pi[2] -= dcz;
                                    pj[0] += dcx; pj[1] += dcy; pj[2] += dcz;
                                    if (mu_bb > 0.0) {
                                        double *ppj = pos_prev + 3 * j;
                                        double rvx = (pj[0] - ppj[0]) - (pi[0] - ppi[0]);
                                        double rvy = (pj[1] - ppj[1]) - (pi[1] - ppi[1]);
                                        double rvz = allow_3d ? ((pj[2] - ppj[2]) - (pi[2] - ppi[2])) : 0.0;
                                        double rn = rvx*nx_ + rvy*ny_ + rvz*nz_;
                                        double tx = rvx - rn*nx_, ty = rvy - rn*ny_, tz = rvz - rn*nz_;
                                        double tn = sqrt(tx*tx + ty*ty + tz*tz);
                                        if (tn > 1e-9) {
                                            double fcap = mu_bb * corr;
                                            double fmag = (fcap < tn) ? fcap : tn;
                                            double fsc = 0.5 * fmag / tn;
                                            double dfx = fsc * tx, dfy = fsc * ty, dfz = fsc * tz;
                                            pi[0] += dfx; pi[1] += dfy; pi[2] += dfz;
                                            pj[0] -= dfx; pj[1] -= dfy; pj[2] -= dfz;
                                        }
                                    }
                                    if (pi[2] < z_floor) pi[2] = z_floor;
                                    else if (pi[2] > z_cap) pi[2] = z_cap;
                                    if (pj[2] < z_floor) pj[2] = z_floor;
                                    else if (pj[2] > z_cap) pj[2] = z_cap;
                                }
                            }
                            j = next[j];
                        }
                    }
                }
            }
        }

        // Final brush guard (no bead ever tunnels behind the blade)
        for (int b = 0; b < n_brushes; b++) {
            const double *bd = bs + b * 26;
            if (bd[25] < 0.5) continue;
            double px = bd[0], py = bd[1], pz = bd[2];
            double bxx = bd[6], bxy = bd[7], bxz = bd[8];
            double yx = bd[9], yy = bd[10], yz = bd[11];
            double zx = bd[12], zy = bd[13], zz = bd[14];
            double nhx = bd[18], nhy = bd[19];
            double nwx = bd[20], nwy = bd[21];
            double cos_t = bd[24];
            for (int i = 0; i < N; i++) {
                double *p = pos + 3 * i;
                double dx = p[0] - px, dy = p[1] - py, dz = p[2] - pz;
                double lx = dx * bxx + dy * bxy + dz * bxz;
                double ly = dx * yx  + dy * yy  + dz * yz;
                double lz = dx * zx  + dy * zy  + dz * zz;
                if (fabs(lx) >= hw + r_bead) continue;
                if (lz <= -0.01 || lz >= L_b + r_bead + br_tip_pad) continue;
                double sp = s_prev[2*i + b];
                if (!((sp * ly < 0.0) && (fabs(sp) < 0.045)) && !(fabs(ly) < eff_half)) continue;
                double sgn = (sp >= 0.0) ? 1.0 : -1.0;
                double lxp = lxp_prev[2*i + b];
                if (fabs(lxp) > hw + 0.001) {
                    double sx = (lxp >= 0.0) ? 1.0 : -1.0;
                    double penx = (hw + r_bead) - sx * lx;
                    if (penx > 0.0) { p[0] += sx * penx * nwx; p[1] += sx * penx * nwy; }
                } else {
                    double peny = eff_half - sgn * ly;
                    if (peny > 0.0) {
                        double d_push = sgn * peny / cos_t;
                        p[0] += d_push * nhx; p[1] += d_push * nhy;
                    }
                }
            }
        }

        // 3. Floor + velocity update
        for (int i = 0; i < N; i++) {
            double *p = pos + 3 * i;
            double *pp = pos_prev + 3 * i;
            double *v = vel + 3 * i;
            if (p[2] < z_floor) p[2] = z_floor;
            else if (p[2] > z_cap) p[2] = z_cap;
            double vx = (p[0] - pp[0]) / dt;
            double vy = (p[1] - pp[1]) / dt;
            double vz = (p[2] - pp[2]) / dt;
            if (p[2] <= z_floor + 2e-4 && vz < 0.0) vz = 0.0;
            vx *= vel_damp; vy *= vel_damp; vz *= vel_damp;
            double spd = sqrt(vx*vx + vy*vy + vz*vz);
            if (spd > 0.5) { double sc = 0.5 / spd; vx *= sc; vy *= sc; vz *= sc; }
            v[0] = vx; v[1] = vy; v[2] = vz;
        }
    }
    free(head);
    free(next);
}
