#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cstdint>

extern "C" {

struct SimParamsV3 {
    double dt;              // substep dt (s), e.g. 0.001
    double r_bead;          // collision radius of bead (m), e.g. 0.0027
    double h_bead;          // cylinder height of bead (m), e.g. 0.0045
    double m_bead;          // mass of bead (kg), e.g. 0.0005
    double mu_table;        // Coulomb friction bead-table, e.g. 0.52
    double damp_xy;         // viscous rolling/drag damping (1/s), e.g. 18.0
    double k_bb;            // bead-bead normal stiffness (N/m), e.g. 18.0
    double gamma_bb;        // bead-bead normal damping (N s/m), e.g. 0.17
    double mu_bb;           // bead-bead Coulomb friction, e.g. 0.22
    double gamma_t_bb;      // bead-bead tangential viscous coeff, e.g. 0.05
    double k_tbl;           // table normal stiffness (N/m), e.g. 35.0
    double gamma_tbl;       // table normal damping (N s/m), e.g. 0.24

    // Tapered continuous ribbon elastic bristle parameters
    int n_bristles;         // nodes across brush width, e.g. 25
    double r_root;          // half-thickness at ferrule root (m), e.g. 0.0040
    double r_tip;           // half-thickness at chisel tip (m), e.g. 0.0013
    double m_bristle;       // effective tip mass per node (kg), e.g. 0.0015
    double k_bend;          // cantilever bending stiffness per node (N/m), e.g. 65.0
    double c_bend;          // internal bristle damping per node (N s/m), e.g. 0.65
    double mu_bristle_tbl;  // bristle-table friction, e.g. 0.14
    double splay_alpha;     // lateral bristle splay factor under vertical table compression
    double elastica_blend;  // curved-elastica table heel contact blend factor in [0, 1]
    double k_nb;            // bristle-bead contact stiffness (N/m), e.g. 30.0
    double gamma_nb;        // bristle-bead contact damping (N s/m), e.g. 0.22
    double mu_nb;           // bristle-bead friction, e.g. 0.28
    double seal_h_frac;     // table seal height fraction of h_bead, e.g. 1.05
    double z_table_offset;  // fine table Z height adjustment (m), e.g. 0.0
};

static inline void closest_pt_triangle(
    double px, double py, double pz,
    double ax, double ay, double az,
    double bx, double by, double bz,
    double cx, double cy, double cz,
    double& qx, double& qy, double& qz,
    double& wA, double& wB, double& wC
) {
    double abx = bx - ax, aby = by - ay, abz = bz - az;
    double acx = cx - ax, acy = cy - ay, acz = cz - az;
    double apx = px - ax, apy = py - ay, apz = pz - az;

    double d1 = abx*apx + aby*apy + abz*apz;
    double d2 = acx*apx + acy*apy + acz*apz;
    if (d1 <= 0.0 && d2 <= 0.0) {
        qx = ax; qy = ay; qz = az; wA = 1.0; wB = 0.0; wC = 0.0; return;
    }

    double bpx = px - bx, bpy = py - by, bpz = pz - bz;
    double d3 = abx*bpx + aby*bpy + abz*bpz;
    double d4 = acx*bpx + acy*bpy + acz*bpz;
    if (d3 >= 0.0 && d4 <= d3) {
        qx = bx; qy = by; qz = bz; wA = 0.0; wB = 1.0; wC = 0.0; return;
    }

    double vc = d1*d4 - d3*d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        double v = d1 / (d1 - d3 + 1e-15);
        qx = ax + v*abx; qy = ay + v*aby; qz = az + v*abz;
        wA = 1.0 - v; wB = v; wC = 0.0; return;
    }

    double cpx = px - cx, cpy = py - cy, cpz = pz - cz;
    double d5 = abx*cpx + aby*cpy + abz*cpz;
    double d6 = acx*cpx + acy*cpy + acz*cpz;
    if (d6 >= 0.0 && d5 <= d6) {
        qx = cx; qy = cy; qz = cz; wA = 0.0; wB = 0.0; wC = 1.0; return;
    }

    double vb = d5*d2 - d1*d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        double w = d2 / (d2 - d6 + 1e-15);
        qx = ax + w*acx; qy = ay + w*acy; qz = az + w*acz;
        wA = 1.0 - w; wB = 0.0; wC = w; return;
    }

    double va = d3*d6 - d5*d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        double w = (d4 - d3) / ((d4 - d3) + (d5 - d6) + 1e-15);
        qx = bx + w*(cx - bx); qy = by + w*(cy - by); qz = bz + w*(cz - bz);
        wA = 0.0; wB = 1.0 - w; wC = w; return;
    }

    double denom = 1.0 / (va + vb + vc + 1e-15);
    double v = vb * denom;
    double w = vc * denom;
    wA = 1.0 - v - w; wB = v; wC = w;
    qx = ax + abx*v + acx*w;
    qy = ay + aby*v + acy*w;
    qz = az + abz*v + acz*w;
}

void run_simulation_v3(
    int T,
    const double* t_frames,
    const double* root_L, const double* free_L,
    const double* root_R, const double* free_R,
    int N,
    const double* beads_init,
    const SimParamsV3* P,
    double* beads_out,
    double* tips_L_out,
    double* tips_R_out
) {
    const int M = P->n_bristles;
    const double g = 9.81;
    const double z_tbl = P->z_table_offset;

    std::vector<double> bx(N), by(N), bz(N);
    std::vector<double> vx(N, 0.0), vy(N, 0.0), vz(N, 0.0);
    std::vector<double> fx(N, 0.0), fy(N, 0.0), fz(N, 0.0);

    for (int i = 0; i < N; ++i) {
        bx[i] = beads_init[3*i + 0];
        by[i] = beads_init[3*i + 1];
        bz[i] = beads_init[3*i + 2];
    }

    std::vector<double> qLx(M), qLy(M), qLz(M), wLx(M, 0.0), wLy(M, 0.0), wLz(M, 0.0);
    std::vector<double> qRx(M), qRy(M), qRz(M), wRx(M, 0.0), wRy(M, 0.0), wRz(M, 0.0);

    for (int m = 0; m < M; ++m) {
        qLx[m] = free_L[3*m + 0]; qLy[m] = free_L[3*m + 1]; qLz[m] = std::max(z_tbl, free_L[3*m + 2]);
        qRx[m] = free_R[3*m + 0]; qRy[m] = free_R[3*m + 1]; qRz[m] = std::max(z_tbl, free_R[3*m + 2]);
    }

    auto save_frame = [&](int f_idx) {
        for (int i = 0; i < N; ++i) {
            beads_out[(f_idx * N + i)*3 + 0] = bx[i];
            beads_out[(f_idx * N + i)*3 + 1] = by[i];
            beads_out[(f_idx * N + i)*3 + 2] = bz[i];
        }
        for (int m = 0; m < M; ++m) {
            tips_L_out[(f_idx * M + m)*3 + 0] = qLx[m];
            tips_L_out[(f_idx * M + m)*3 + 1] = qLy[m];
            tips_L_out[(f_idx * M + m)*3 + 2] = qLz[m];
            tips_R_out[(f_idx * M + m)*3 + 0] = qRx[m];
            tips_R_out[(f_idx * M + m)*3 + 1] = qRy[m];
            tips_R_out[(f_idx * M + m)*3 + 2] = qRz[m];
        }
    };

    save_frame(0);

    const double gx_min = -0.35, gy_min = -0.95;
    const double cell_sz = std::max(0.004, 2.2 * P->r_bead);
    const int GX = 240, GY = 240;
    std::vector<int> head(GX * GY, -1);
    std::vector<int> next_idx(N, -1);
    std::vector<int> cell_of(N, -1);

    std::vector<double> bfLx(M), bfLy(M), bfLz(M);
    std::vector<double> bfRx(M), bfRy(M), bfRz(M);

    for (int f_idx = 0; f_idx < T - 1; ++f_idx) {
        double dur = t_frames[f_idx + 1] - t_frames[f_idx];
        if (dur <= 1e-9) { save_frame(f_idx + 1); continue; }
        int n_sub = std::max(1, (int)std::ceil(dur / P->dt));
        double dt = dur / n_sub;
        double inv_dur = 1.0 / dur;

        const double* rL0 = root_L + f_idx * M * 3;
        const double* rL1 = root_L + (f_idx + 1) * M * 3;
        const double* fL0 = free_L + f_idx * M * 3;
        const double* fL1 = free_L + (f_idx + 1) * M * 3;

        const double* rR0 = root_R + f_idx * M * 3;
        const double* rR1 = root_R + (f_idx + 1) * M * 3;
        const double* fR0 = free_R + f_idx * M * 3;
        const double* fR1 = free_R + (f_idx + 1) * M * 3;

        for (int step = 1; step <= n_sub; ++step) {
            double alpha = (double)step / n_sub;

            for (int i = 0; i < N; ++i) {
                fx[i] = 0.0; fy[i] = 0.0; fz[i] = -P->m_bead * g;
                int cx = (int)((bx[i] - gx_min) / cell_sz);
                int cy = (int)((by[i] - gy_min) / cell_sz);
                if (cx >= 0 && cx < GX && cy >= 0 && cy < GY) {
                    int cell = cy * GX + cx;
                    next_idx[i] = head[cell];
                    head[cell] = i;
                    cell_of[i] = cell;
                } else {
                    next_idx[i] = -1;
                    cell_of[i] = -1;
                }
            }

            double cur_rLx[64], cur_rLy[64], cur_rLz[64], cur_fLx[64], cur_fLy[64], cur_fLz[64];
            double vel_fLx[64], vel_fLy[64], vel_fLz[64], vel_rLx[64], vel_rLy[64], vel_rLz[64];
            double cur_rRx[64], cur_rRy[64], cur_rRz[64], cur_fRx[64], cur_fRy[64], cur_fRz[64];
            double vel_fRx[64], vel_fRy[64], vel_fRz[64], vel_rRx[64], vel_rRy[64], vel_rRz[64];

            for (int m = 0; m < M; ++m) {
                cur_rLx[m] = (1.0 - alpha)*rL0[3*m+0] + alpha*rL1[3*m+0];
                cur_rLy[m] = (1.0 - alpha)*rL0[3*m+1] + alpha*rL1[3*m+1];
                cur_rLz[m] = (1.0 - alpha)*rL0[3*m+2] + alpha*rL1[3*m+2];
                cur_fLx[m] = (1.0 - alpha)*fL0[3*m+0] + alpha*fL1[3*m+0];
                cur_fLy[m] = (1.0 - alpha)*fL0[3*m+1] + alpha*fL1[3*m+1];
                cur_fLz[m] = (1.0 - alpha)*fL0[3*m+2] + alpha*fL1[3*m+2];
                vel_rLx[m] = (rL1[3*m+0] - rL0[3*m+0]) * inv_dur;
                vel_rLy[m] = (rL1[3*m+1] - rL0[3*m+1]) * inv_dur;
                vel_rLz[m] = (rL1[3*m+2] - rL0[3*m+2]) * inv_dur;
                vel_fLx[m] = (fL1[3*m+0] - fL0[3*m+0]) * inv_dur;
                vel_fLy[m] = (fL1[3*m+1] - fL0[3*m+1]) * inv_dur;
                vel_fLz[m] = (fL1[3*m+2] - fL0[3*m+2]) * inv_dur;

                cur_rRx[m] = (1.0 - alpha)*rR0[3*m+0] + alpha*rR1[3*m+0];
                cur_rRy[m] = (1.0 - alpha)*rR0[3*m+1] + alpha*rR1[3*m+1];
                cur_rRz[m] = (1.0 - alpha)*rR0[3*m+2] + alpha*rR1[3*m+2];
                cur_fRx[m] = (1.0 - alpha)*fR0[3*m+0] + alpha*fR1[3*m+0];
                cur_fRy[m] = (1.0 - alpha)*fR0[3*m+1] + alpha*fR1[3*m+1];
                cur_fRz[m] = (1.0 - alpha)*fR0[3*m+2] + alpha*fR1[3*m+2];
                vel_rRx[m] = (rR1[3*m+0] - rR0[3*m+0]) * inv_dur;
                vel_rRy[m] = (rR1[3*m+1] - rR0[3*m+1]) * inv_dur;
                vel_rRz[m] = (rR1[3*m+2] - rR0[3*m+2]) * inv_dur;
                vel_fRx[m] = (fR1[3*m+0] - fR0[3*m+0]) * inv_dur;
                vel_fRy[m] = (fR1[3*m+1] - fR0[3*m+1]) * inv_dur;
                vel_fRz[m] = (fR1[3*m+2] - fR0[3*m+2]) * inv_dur;
            }

            // Apply natural lateral bristle splay when compressed against table!
            // Width axis unit vector along ferrule (from m=0 to m=M-1)
            auto apply_splay_and_elastic = [&](
                const double* rx, const double* ry, const double* rz,
                double* fx_f, double* fy_f, double* fz_f,
                const double* vfx, const double* vfy, const double* vfz,
                const std::vector<double>& qx, const std::vector<double>& qy, const std::vector<double>& qz,
                const std::vector<double>& wx, const std::vector<double>& wy, const std::vector<double>& wz,
                std::vector<double>& bfx, std::vector<double>& bfy, std::vector<double>& bfz,
                double& b_xmin, double& b_xmax, double& b_ymin, double& b_ymax, double& b_zmin
            ) {
                double wx_dir = rx[M-1] - rx[0], wy_dir = ry[M-1] - ry[0], wz_dir = rz[M-1] - rz[0];
                double w_len = std::sqrt(wx_dir*wx_dir + wy_dir*wy_dir + wz_dir*wz_dir) + 1e-12;
                wx_dir /= w_len; wy_dir /= w_len; wz_dir /= w_len;

                b_xmin = 1e9; b_xmax = -1e9; b_ymin = 1e9; b_ymax = -1e9; b_zmin = 1e9;
                for (int m = 0; m < M; ++m) {
                    // Lateral coordinate u_norm in [-1, +1]
                    double u_norm = (2.0 * m) / (M - 1) - 1.0;
                    // Vertical compression below table z_tbl
                    double comp = std::max(0.0, z_tbl - fz_f[m]);
                    double splay_shift = P->splay_alpha * comp * u_norm;
                    // Target equilibrium of curved elastica contact heel:
                    // Note: when free tip penetrates below z_tbl along angled bristle, contact heel on Z=z_tbl is where the unbent bristle ray intersects z_tbl (NOT pushed further out!) plus lateral splay!
                    double eq_x = fx_f[m] + splay_shift * wx_dir;
                    double eq_y = fy_f[m] + splay_shift * wy_dir;
                    double eq_z = fz_f[m] + splay_shift * wz_dir;
                    if (fz_f[m] < z_tbl && rz[m] > z_tbl + 1e-4) {
                        double s_hit = (rz[m] - z_tbl) / (rz[m] - fz_f[m] + 1e-12);
                        double s_eff = (1.0 - P->elastica_blend) * 1.0 + P->elastica_blend * s_hit;
                        eq_x = rx[m] + s_eff * (fx_f[m] - rx[m]) + splay_shift * wx_dir;
                        eq_y = ry[m] + s_eff * (fy_f[m] - ry[m]) + splay_shift * wy_dir;
                        eq_z = fz_f[m];
                    }

                    bfx[m] = -P->k_bend * (qx[m] - eq_x) - P->c_bend * (wx[m] - vfx[m]);
                    bfy[m] = -P->k_bend * (qy[m] - eq_y) - P->c_bend * (wy[m] - vfy[m]);
                    bfz[m] = -P->k_bend * (qz[m] - eq_z) - P->c_bend * (wz[m] - vfz[m]);

                    b_xmin = std::min({b_xmin, rx[m], qx[m]});
                    b_xmax = std::max({b_xmax, rx[m], qx[m]});
                    b_ymin = std::min({b_ymin, ry[m], qy[m]});
                    b_ymax = std::max({b_ymax, ry[m], qy[m]});
                    b_zmin = std::min({b_zmin, rz[m], qz[m]});
                }
            };

            double bboxL_xmin, bboxL_xmax, bboxL_ymin, bboxL_ymax, bboxL_zmin;
            double bboxR_xmin, bboxR_xmax, bboxR_ymin, bboxR_ymax, bboxR_zmin;
            apply_splay_and_elastic(cur_rLx, cur_rLy, cur_rLz, cur_fLx, cur_fLy, cur_fLz, vel_fLx, vel_fLy, vel_fLz,
                                    qLx, qLy, qLz, wLx, wLy, wLz, bfLx, bfLy, bfLz,
                                    bboxL_xmin, bboxL_xmax, bboxL_ymin, bboxL_ymax, bboxL_zmin);
            apply_splay_and_elastic(cur_rRx, cur_rRy, cur_rRz, cur_fRx, cur_fRy, cur_fRz, vel_fRx, vel_fRy, vel_fRz,
                                    qRx, qRy, qRz, wRx, wRy, wRz, bfRx, bfRy, bfRz,
                                    bboxR_xmin, bboxR_xmax, bboxR_ymin, bboxR_ymax, bboxR_zmin);

            // Lateral coherence coupling
            const double k_lat = 0.18 * P->k_bend;
            for (int m = 0; m < M - 1; ++m) {
                double rdxL = cur_rLx[m+1] - cur_rLx[m], rdyL = cur_rLy[m+1] - cur_rLy[m];
                double flLx = k_lat * ((qLx[m+1] - qLx[m]) - rdxL);
                double flLy = k_lat * ((qLy[m+1] - qLy[m]) - rdyL);
                bfLx[m] += flLx; bfLy[m] += flLy;
                bfLx[m+1] -= flLx; bfLy[m+1] -= flLy;

                double rdxR = cur_rRx[m+1] - cur_rRx[m], rdyR = cur_rRy[m+1] - cur_rRy[m];
                double flRx = k_lat * ((qRx[m+1] - qRx[m]) - rdxR);
                double flRy = k_lat * ((qRy[m+1] - qRy[m]) - rdyR);
                bfRx[m] += flRx; bfRy[m] += flRy;
                bfRx[m+1] -= flRx; bfRy[m+1] -= flRy;
            }

            // 1. Continuous Tapered Ribbon Brush-to-Bead Contact
            const double max_rad_sum = P->r_bead + std::max(P->r_root, P->r_tip);
            const double pad = max_rad_sum + 0.003;

            auto interact_ribbon = [&](
                double b_xmin, double b_xmax, double b_ymin, double b_ymax, double b_zmin,
                const double* rx, const double* ry, const double* rz,
                const double* vrx, const double* vry, const double* vrz,
                const double* qx, const double* qy, const double* qz,
                const double* wx, const double* wy, const double* wz,
                std::vector<double>& bfx, std::vector<double>& bfy, std::vector<double>& bfz
            ) {
                if (b_zmin > z_tbl + P->h_bead + max_rad_sum + 0.015) return;
                int cxmin = std::max(0, (int)((b_xmin - pad - gx_min) / cell_sz));
                int cxmax = std::min(GX - 1, (int)((b_xmax + pad - gx_min) / cell_sz));
                int cymin = std::max(0, (int)((b_ymin - pad - gy_min) / cell_sz));
                int cymax = std::min(GY - 1, (int)((b_ymax + pad - gy_min) / cell_sz));

                for (int cy_c = cymin; cy_c <= cymax; ++cy_c) {
                    for (int cx_c = cxmin; cx_c <= cxmax; ++cx_c) {
                        int i = head[cy_c * GX + cx_c];
                        while (i != -1) {
                            double xi = bx[i], yi = by[i], zi = bz[i];
                            double best_pen = 0.0;
                            double best_cx = 0, best_cy = 0, best_cz = 0;
                            double best_vbx = 0, best_vby = 0, best_vbz = 0;
                            int best_m = -1;
                            double best_wq0 = 0.0, best_wq1 = 0.0;
                            double best_tip_z = 1.0;

                            for (int m = 0; m < M - 1; ++m) {
                                double q_xmin = std::min({rx[m], rx[m+1], qx[m], qx[m+1]}) - max_rad_sum;
                                if (xi < q_xmin) continue;
                                double q_xmax = std::max({rx[m], rx[m+1], qx[m], qx[m+1]}) + max_rad_sum;
                                if (xi > q_xmax) continue;
                                double q_ymin = std::min({ry[m], ry[m+1], qy[m], qy[m+1]}) - max_rad_sum;
                                if (yi < q_ymin) continue;
                                double q_ymax = std::max({ry[m], ry[m+1], qy[m], qy[m+1]}) + max_rad_sum;
                                if (yi > q_ymax) continue;

                                double cx1, cy1, cz1, wA1, wB1, wC1;
                                closest_pt_triangle(xi, yi, zi,
                                    rx[m], ry[m], rz[m], rx[m+1], ry[m+1], rz[m+1], qx[m], qy[m], qz[m],
                                    cx1, cy1, cz1, wA1, wB1, wC1);
                                double s1 = wC1;
                                double r_th1 = P->r_root * (1.0 - s1) + P->r_tip * s1;
                                double d1 = std::sqrt((xi-cx1)*(xi-cx1) + (yi-cy1)*(yi-cy1) + (zi-cz1)*(zi-cz1));
                                double pen1 = (P->r_bead + r_th1) - d1;
                                if (pen1 > best_pen) {
                                    best_pen = pen1; best_cx = cx1; best_cy = cy1; best_cz = cz1;
                                    best_vbx = wA1*vrx[m] + wB1*vrx[m+1] + wC1*wx[m];
                                    best_vby = wA1*vry[m] + wB1*vry[m+1] + wC1*wy[m];
                                    best_vbz = wA1*vrz[m] + wB1*vrz[m+1] + wC1*wz[m];
                                    best_m = m; best_wq0 = wC1; best_wq1 = 0.0;
                                    best_tip_z = 0.5 * (qz[m] + qz[m+1]);
                                }

                                double cx2, cy2, cz2, wA2, wB2, wC2;
                                closest_pt_triangle(xi, yi, zi,
                                    rx[m+1], ry[m+1], rz[m+1], qx[m+1], qy[m+1], qz[m+1], qx[m], qy[m], qz[m],
                                    cx2, cy2, cz2, wA2, wB2, wC2);
                                double s2 = wB2 + wC2;
                                double r_th2 = P->r_root * (1.0 - s2) + P->r_tip * s2;
                                double d2 = std::sqrt((xi-cx2)*(xi-cx2) + (yi-cy2)*(yi-cy2) + (zi-cz2)*(zi-cz2));
                                double pen2 = (P->r_bead + r_th2) - d2;
                                if (pen2 > best_pen) {
                                    best_pen = pen2; best_cx = cx2; best_cy = cy2; best_cz = cz2;
                                    best_vbx = wA2*vrx[m+1] + wB2*wx[m+1] + wC2*wx[m];
                                    best_vby = wA2*vry[m+1] + wB2*wy[m+1] + wC2*wy[m];
                                    best_vbz = wA2*vrz[m+1] + wB2*wz[m+1] + wC2*wz[m];
                                    best_m = m; best_wq0 = wC2; best_wq1 = wB2;
                                    best_tip_z = 0.5 * (qz[m] + qz[m+1]);
                                }
                            }

                            if (best_m >= 0 && best_pen > 0.0) {
                                double dx = xi - best_cx;
                                double dy = yi - best_cy;
                                double dz = zi - best_cz;
                                if (best_tip_z <= z_tbl + P->seal_h_frac * P->h_bead && dz < 0.0) {
                                    dz = 0.0;
                                }
                                double d = std::sqrt(dx*dx + dy*dy + dz*dz) + 1e-12;
                                double nx = dx / d, ny = dy / d, nz = dz / d;

                                double rvx = vx[i] - best_vbx;
                                double rvy = vy[i] - best_vby;
                                double rvz = vz[i] - best_vbz;
                                double vn = rvx*nx + rvy*ny + rvz*nz;

                                double fn = P->k_nb * best_pen - P->gamma_nb * vn;
                                if (fn > 0.0) {
                                    double vtx = rvx - vn*nx, vty = rvy - vn*ny, vtz = rvz - vn*nz;
                                    double vt_norm = std::sqrt(vtx*vtx + vty*vty + vtz*vtz) + 1e-12;
                                    double ft_mag = std::min(P->gamma_nb * 0.8 * vt_norm, P->mu_nb * fn);
                                    double tot_fx = fn*nx - ft_mag*(vtx/vt_norm);
                                    double tot_fy = fn*ny - ft_mag*(vty/vt_norm);
                                    double tot_fz = fn*nz - ft_mag*(vtz/vt_norm);

                                    fx[i] += tot_fx; fy[i] += tot_fy; fz[i] += tot_fz;
                                    bfx[best_m]   -= best_wq0 * tot_fx;
                                    bfy[best_m]   -= best_wq0 * tot_fy;
                                    bfz[best_m]   -= best_wq0 * tot_fz;
                                    bfx[best_m+1] -= best_wq1 * tot_fx;
                                    bfy[best_m+1] -= best_wq1 * tot_fy;
                                    bfz[best_m+1] -= best_wq1 * tot_fz;
                                }
                            }
                            i = next_idx[i];
                        }
                    }
                }
            };

            interact_ribbon(bboxL_xmin, bboxL_xmax, bboxL_ymin, bboxL_ymax, bboxL_zmin,
                            cur_rLx, cur_rLy, cur_rLz, vel_rLx, vel_rLy, vel_rLz,
                            qLx.data(), qLy.data(), qLz.data(), wLx.data(), wLy.data(), wLz.data(),
                            bfLx, bfLy, bfLz);

            interact_ribbon(bboxR_xmin, bboxR_xmax, bboxR_ymin, bboxR_ymax, bboxR_zmin,
                            cur_rRx, cur_rRy, cur_rRz, vel_rRx, vel_rRy, vel_rRz,
                            qRx.data(), qRy.data(), qRz.data(), wRx.data(), wRy.data(), wRz.data(),
                            bfRx, bfRy, bfRz);

            // 2. Integrate elastic bristles (allowing curved elastica chord shortening under compression, capping max tensile stretch to 1.03 * Lb!)
            auto step_bristles = [&](
                const double* rx, const double* ry, const double* rz,
                const double* fx_free, const double* fy_free, const double* fz_free,
                std::vector<double>& qx, std::vector<double>& qy, std::vector<double>& qz,
                std::vector<double>& wx, std::vector<double>& wy, std::vector<double>& wz,
                const std::vector<double>& bfx, const std::vector<double>& bfy, const std::vector<double>& bfz
            ) {
                const double inv_m = 1.0 / P->m_bristle;
                for (int m = 0; m < M; ++m) {
                    double fn_tbl = 0.0;
                    if (qz[m] <= z_tbl + 1e-4) {
                        double pen_z = std::max(0.0, z_tbl - qz[m]);
                        fn_tbl = std::max(0.0, P->k_tbl * pen_z - P->gamma_tbl * wz[m]);
                        if (bfz[m] < 0.0) fn_tbl = std::max(fn_tbl, -bfz[m]);
                    }
                    double nwx = wx[m] + dt * inv_m * bfx[m];
                    double nwy = wy[m] + dt * inv_m * bfy[m];
                    double nwz = wz[m] + dt * inv_m * (bfz[m] + fn_tbl);

                    if (fn_tbl > 0.0) {
                        double spd = std::hypot(nwx, nwy);
                        double dv_max = (P->mu_bristle_tbl * fn_tbl * inv_m) * dt;
                        if (spd <= dv_max) { nwx = 0.0; nwy = 0.0; }
                        else { double sc = (spd - dv_max) / spd; nwx *= sc; nwy *= sc; }
                    }

                    double nqx = qx[m] + dt * nwx;
                    double nqy = qy[m] + dt * nwy;
                    double nqz = qz[m] + dt * nwz;
                    if (nqz < z_tbl) { nqz = z_tbl; if (nwz < 0.0) nwz = 0.0; }

                    double Lb = std::sqrt((fx_free[m]-rx[m])*(fx_free[m]-rx[m]) +
                                          (fy_free[m]-ry[m])*(fy_free[m]-ry[m]) +
                                          (fz_free[m]-rz[m])*(fz_free[m]-rz[m])) * 1.03 + 1e-12;
                    double dx = nqx - rx[m], dy = nqy - ry[m], dz = nqz - rz[m];
                    double cur_L = std::sqrt(dx*dx + dy*dy + dz*dz) + 1e-12;
                    if (cur_L > Lb) {
                        double sc = Lb / cur_L;
                        nqx = rx[m] + dx * sc;
                        nqy = ry[m] + dy * sc;
                        nqz = rz[m] + dz * sc;
                        if (nqz < z_tbl) nqz = z_tbl;
                        nwx = (nqx - qx[m]) / dt;
                        nwy = (nqy - qy[m]) / dt;
                        nwz = (nqz - qz[m]) / dt;
                    }
                    qx[m] = nqx; qy[m] = nqy; qz[m] = nqz;
                    wx[m] = nwx; wy[m] = nwy; wz[m] = nwz;
                }
            };

            step_bristles(cur_rLx, cur_rLy, cur_rLz, cur_fLx, cur_fLy, cur_fLz, qLx, qLy, qLz, wLx, wLy, wLz, bfLx, bfLy, bfLz);
            step_bristles(cur_rRx, cur_rRy, cur_rRz, cur_fRx, cur_fRy, cur_fRz, qRx, qRy, qRz, wRx, wRy, wRz, bfRx, bfRy, bfRz);

            // 3. Bead-to-bead DEM contacts
            const double d_col = 2.0 * P->r_bead;
            const double d_col2 = d_col * d_col;

            for (int i = 0; i < N; ++i) {
                int cx = (int)((bx[i] - gx_min) / cell_sz);
                int cy = (int)((by[i] - gy_min) / cell_sz);
                if (cx < 1 || cx >= GX - 1 || cy < 1 || cy >= GY - 1) continue;
                for (int dy_c = -1; dy_c <= 1; ++dy_c) {
                    for (int dx_c = -1; dx_c <= 1; ++dx_c) {
                        int j = head[(cy + dy_c) * GX + (cx + dx_c)];
                        while (j != -1) {
                            if (j > i) {
                                double dx = bx[i] - bx[j];
                                double dy = by[i] - by[j];
                                double dz = bz[i] - bz[j];
                                double eff_dz = (std::abs(dz) < 0.80 * P->h_bead) ? (0.10 * dz) : dz;
                                double d2 = dx*dx + dy*dy + eff_dz*eff_dz;
                                if (d2 < d_col2 && d2 > 1e-16) {
                                    double d = std::sqrt(d2);
                                    double pen = d_col - d;
                                    double nx = dx / d, ny = dy / d, nz = eff_dz / d;
                                    double rvx = vx[i] - vx[j], rvy = vy[i] - vy[j], rvz = vz[i] - vz[j];
                                    double vn = rvx*nx + rvy*ny + rvz*nz;
                                    double fn = P->k_bb * pen - P->gamma_bb * vn;
                                    if (fn > 0.0) {
                                        double vtx = rvx - vn*nx, vty = rvy - vn*ny, vtz = rvz - vn*nz;
                                        double vt = std::sqrt(vtx*vtx + vty*vty + vtz*vtz) + 1e-12;
                                        double ft = std::min(P->gamma_t_bb * vt, P->mu_bb * fn);
                                        double cfx = fn*nx - ft*(vtx/vt);
                                        double cfy = fn*ny - ft*(vty/vt);
                                        double cfz = fn*nz - ft*(vtz/vt);
                                        fx[i] += cfx; fy[i] += cfy; fz[i] += cfz;
                                        fx[j] -= cfx; fy[j] -= cfy; fz[j] -= cfz;
                                    }
                                }
                            }
                            j = next_idx[j];
                        }
                    }
                }
            }

            // 4. Integrate beads
            const double z_rest = z_tbl + 0.5 * P->h_bead;
            const double inv_mb = 1.0 / P->m_bead;
            const double drag_fac = std::exp(-P->damp_xy * dt);

            for (int i = 0; i < N; ++i) {
                double fn_tbl = 0.0;
                if (bz[i] <= z_rest + 1e-4) {
                    double pen_z = std::max(0.0, z_rest - bz[i]);
                    fn_tbl = std::max(0.0, P->k_tbl * pen_z - P->gamma_tbl * vz[i]);
                    if (pen_z > 0.0 || fz[i] < 0.0) {
                        fn_tbl = std::max(fn_tbl, -fz[i]);
                    }
                }

                double nvx = vx[i] + dt * inv_mb * fx[i];
                double nvy = vy[i] + dt * inv_mb * fy[i];
                double nvz = vz[i] + dt * inv_mb * (fz[i] + fn_tbl);

                if (fn_tbl > 0.0) {
                    double spd = std::hypot(nvx, nvy);
                    double dv_max = (P->mu_table * fn_tbl * inv_mb) * dt;
                    if (spd <= dv_max) {
                        nvx = 0.0; nvy = 0.0;
                    } else {
                        double sc = ((spd - dv_max) / spd) * drag_fac;
                        nvx *= sc; nvy *= sc;
                    }
                }

                double spd3 = std::sqrt(nvx*nvx + nvy*nvy + nvz*nvz);
                if (spd3 > 1.2) {
                    double sc = 1.2 / spd3;
                    nvx *= sc; nvy *= sc; nvz *= sc;
                }

                bx[i] += dt * nvx;
                by[i] += dt * nvy;
                bz[i] += dt * nvz;
                if (bz[i] < z_rest) {
                    bz[i] = z_rest;
                    if (nvz < 0.0) nvz = 0.0;
                }
                vx[i] = nvx; vy[i] = nvy; vz[i] = nvz;
            }
            for (int i = 0; i < N; ++i) { if (cell_of[i] >= 0) head[cell_of[i]] = -1; }
        }
        save_frame(f_idx + 1);
    }
}

// Fast C++ Triangle Mesh Frustum-Clipped Mask Rasterizer + Optical Sensor PSF Bead Mask Rasterizer!
void rasterize_triangles_batch(
    int T,
    const int* tri_counts,      // (T,) number of triangles in frame t
    const double* all_tris_W,   // concatenated (sum_tris, 3, 3) world vertices
    const double* Rc,
    const double* tc,
    double f, double cx, double cy,
    double z_near,
    uint8_t* out_rob_masks      // (T, 224, 224)
) {
    std::memset(out_rob_masks, 0, (size_t)T * 224 * 224);
    size_t tri_offset = 0;
    for (int t = 0; t < T; ++t) {
        uint8_t* mask = out_rob_masks + (size_t)t * 224 * 224;
        int nF = tri_counts[t];
        for (int k = 0; k < nF; ++k) {
            const double* tv = all_tris_W + (tri_offset + k) * 9;
            double pc[3][3];
            int n_ab = 0;
            for (int v = 0; v < 3; ++v) {
                double xw = tv[3*v+0], yw = tv[3*v+1], zw = tv[3*v+2];
                pc[v][0] = Rc[0]*xw + Rc[1]*yw + Rc[2]*zw + tc[0];
                pc[v][1] = Rc[3]*xw + Rc[4]*yw + Rc[5]*zw + tc[1];
                pc[v][2] = Rc[6]*xw + Rc[7]*yw + Rc[8]*zw + tc[2];
                if (pc[v][2] >= z_near) n_ab++;
            }
            if (n_ab == 0) continue;

            double poly[4][3];
            int n_poly = 0;
            if (n_ab == 3) {
                for (int v = 0; v < 3; ++v) {
                    poly[v][0] = pc[v][0]; poly[v][1] = pc[v][1]; poly[v][2] = pc[v][2];
                }
                n_poly = 3;
            } else {
                for (int i = 0; i < 3; ++i) {
                    int j = (i + 1) % 3;
                    bool inA = pc[i][2] >= z_near, inB = pc[j][2] >= z_near;
                    if (inA && inB) {
                        poly[n_poly][0] = pc[j][0]; poly[n_poly][1] = pc[j][1]; poly[n_poly][2] = pc[j][2]; n_poly++;
                    } else if (inA && !inB) {
                        double s = (z_near - pc[i][2]) / (pc[j][2] - pc[i][2]);
                        poly[n_poly][0] = pc[i][0] + s*(pc[j][0]-pc[i][0]);
                        poly[n_poly][1] = pc[i][1] + s*(pc[j][1]-pc[i][1]);
                        poly[n_poly][2] = z_near; n_poly++;
                    } else if (!inA && inB) {
                        double s = (z_near - pc[i][2]) / (pc[j][2] - pc[i][2]);
                        poly[n_poly][0] = pc[i][0] + s*(pc[j][0]-pc[i][0]);
                        poly[n_poly][1] = pc[i][1] + s*(pc[j][1]-pc[i][1]);
                        poly[n_poly][2] = z_near; n_poly++;
                        poly[n_poly][0] = pc[j][0]; poly[n_poly][1] = pc[j][1]; poly[n_poly][2] = pc[j][2]; n_poly++;
                    }
                }
            }

            double u[4], v[4];
            double umin = 1e9, umax = -1e9, vmin = 1e9, vmax = -1e9;
            for (int i = 0; i < n_poly; ++i) {
                u[i] = f * (poly[i][0] / poly[i][2]) + cx;
                v[i] = f * (poly[i][1] / poly[i][2]) + cy;
                if (u[i] < umin) umin = u[i];
                if (u[i] > umax) umax = u[i];
                if (v[i] < vmin) vmin = v[i];
                if (v[i] > vmax) vmax = v[i];
            }
            if (umax < 0.0 || umin >= 223.5 || vmax < 0.0 || vmin >= 223.5) continue;
            int x0 = std::max(0, (int)std::floor(umin));
            int x1 = std::min(223, (int)std::ceil(umax));
            int y0 = std::max(0, (int)std::floor(vmin));
            int y1 = std::min(223, (int)std::ceil(vmax));

            // Rasterize triangle (0,1,2) and optional (0,2,3) via half-space edge functions
            for (int ti = 1; ti < n_poly - 1; ++ti) {
                double ax = u[0], ay = v[0], bx_p = u[ti], by_p = v[ti], cx_p = u[ti+1], cy_p = v[ti+1];
                double area = (bx_p - ax)*(cy_p - ay) - (by_p - ay)*(cx_p - ax);
                if (std::abs(area) < 1e-6) continue;
                double sgn = (area > 0.0) ? 1.0 : -1.0;
                for (int y = y0; y <= y1; ++y) {
                    double py = (double)y;
                    for (int x = x0; x <= x1; ++x) {
                        double px = (double)x;
                        double e0 = ((bx_p - ax)*(py - ay) - (by_p - ay)*(px - ax)) * sgn;
                        double e1 = ((cx_p - bx_p)*(py - by_p) - (cy_p - by_p)*(px - bx_p)) * sgn;
                        double e2 = ((ax - cx_p)*(py - cy_p) - (ay - cy_p)*(px - cx_p)) * sgn;
                        if (e0 >= -1e-4 && e1 >= -1e-4 && e2 >= -1e-4) {
                            mask[y * 224 + x] = 1;
                        }
                    }
                }
            }
        }
        tri_offset += nF;
    }
}

void render_beads_optical_batch(
    int T, int N,
    const double* beads_W,
    const uint8_t* rob_masks,
    const double* Rc,
    const double* tc,
    double f, double cx, double cy,
    double r_render,
    double blur_weight,   // optical PSF neighbor bleed (0.0 to 1.0)
    double thresh,        // segmentation threshold (0.0 to 1.0)
    uint8_t* out_masks
) {
    std::vector<uint8_t> ss(448 * 448);
    std::vector<float> ds(224 * 224);
    for (int t = 0; t < T; ++t) {
        std::fill(ss.begin(), ss.end(), 0);
        const double* b_t = beads_W + (size_t)t * N * 3;
        for (int i = 0; i < N; ++i) {
            double xw = b_t[3*i+0], yw = b_t[3*i+1], zw = b_t[3*i+2];
            double zc = Rc[6]*xw + Rc[7]*yw + Rc[8]*zw + tc[2];
            if (zc <= 0.08) continue;
            double xc = Rc[0]*xw + Rc[1]*yw + Rc[2]*zw + tc[0];
            double yc = Rc[3]*xw + Rc[4]*yw + Rc[5]*zw + tc[1];
            double inv_z = 1.0 / zc;
            double u2 = 2.0 * (f * xc * inv_z + cx);
            double v2 = 2.0 * (f * yc * inv_z + cy);
            double r2 = 2.0 * (f * r_render * inv_z);
            int rad = std::max(1, (int)std::ceil(r2));
            double r2_sq = r2 * r2;
            int u0 = (int)std::round(u2);
            int v0 = (int)std::round(v2);
            int ymin = std::max(0, v0 - rad), ymax = std::min(447, v0 + rad);
            int xmin = std::max(0, u0 - rad), xmax = std::min(447, u0 + rad);
            for (int y = ymin; y <= ymax; ++y) {
                double dy = y - v2;
                double dy2 = dy * dy;
                uint8_t* row = ss.data() + y * 448;
                for (int x = xmin; x <= xmax; ++x) {
                    double dx = x - u2;
                    if (dx*dx + dy2 <= r2_sq) row[x] = 1;
                }
            }
        }
        // Downsample 2x2 to float [0, 1]
        for (int y = 0; y < 224; ++y) {
            const uint8_t* r0 = ss.data() + (2*y)*448;
            const uint8_t* r1 = ss.data() + (2*y+1)*448;
            for (int x = 0; x < 224; ++x) {
                ds[y*224 + x] = 0.25f * (float)(r0[2*x] + r0[2*x+1] + r1[2*x] + r1[2*x+1]);
            }
        }
        // Optional 3x3 optical camera PSF blur before red-segmentation threshold
        const uint8_t* rm = rob_masks + (size_t)t * 224 * 224;
        uint8_t* om = out_masks + (size_t)t * 224 * 224;
        float bw = (float)blur_weight;
        for (int y = 0; y < 224; ++y) {
            int ym = std::max(0, y - 1), yp = std::min(223, y + 1);
            for (int x = 0; x < 224; ++x) {
                if (rm[y*224 + x]) { om[y*224 + x] = 0; continue; }
                float val = ds[y*224 + x];
                if (bw > 1e-4f) {
                    int xm = std::max(0, x - 1), xp = std::min(223, x + 1);
                    float avg9 = (
                        ds[ym*224+xm] + 2.f*ds[ym*224+x] + ds[ym*224+xp] +
                        2.f*ds[y*224+xm] + 4.f*ds[y*224+x] + 2.f*ds[y*224+xp] +
                        ds[yp*224+xm] + 2.f*ds[yp*224+x] + ds[yp*224+xp]
                    ) * (1.0f / 16.0f);
                    val = (1.0f - bw) * val + bw * avg9;
                }
                om[y*224 + x] = (val >= (float)thresh) ? 1 : 0;
            }
        }
    }
}

} // extern "C"
