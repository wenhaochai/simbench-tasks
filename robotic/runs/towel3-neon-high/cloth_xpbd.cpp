#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cstdint>

struct Vec3 {
    double x, y, z;
};

static inline Vec3 operator+(const Vec3& a, const Vec3& b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
static inline Vec3 operator-(const Vec3& a, const Vec3& b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
static inline Vec3 operator*(double s, const Vec3& a) { return {s*a.x, s*a.y, s*a.z}; }
static inline Vec3 operator*(const Vec3& a, double s) { return {s*a.x, s*a.y, s*a.z}; }
static inline double dot(const Vec3& a, const Vec3& b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
static inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
}
static inline double norm2(const Vec3& a) { return dot(a, a); }
static inline double norm(const Vec3& a) { return std::sqrt(norm2(a)); }

struct OBB {
    double c[3];
    double c_prev[3];
    double R[9];      // row-major: world = c + R * local
    double R_prev[9];
    double half[3];   // half extents
    double inflate;   // contact padding (cloth half-thickness)
    double mu_s;
    double mu_k;
    double mu_outer;
    int inner_y_sign;
};

struct SimParams {
    int nx, ny;
    int substeps;
    int iters;
    double mass;
    double thickness;
    double comp_stretch;
    double comp_shear;
    double comp_bend;
    double drag;
    double mu_table_s;
    double mu_table_k;
    double mu_cloth;
    double self_dist;
    double gravity;
    double z_table;
    double bend_2hop_comp;
    double k_pad;     // physical pad+cloth compression stiffness [N/m]
    double f_clamp_max; // max physical clamping force per contact [N]
};

struct DistConstraint {
    int i, j;
    double rest;
    double comp;
};

struct BendConstraint {
    int p1, p2, p3, p4;
};

struct ContactInfo {
    Vec3 n;
    double dn;
    Vec3 dp_surf;
    double mu_s, mu_k;
    int is_table;
};

struct ClothSim {
    SimParams P;
    int N;
    double m_v;
    double w_inv;
    std::vector<Vec3> x, x_prev, v;
    std::vector<double> w_eff;
    std::vector<DistConstraint> dcons;
    std::vector<BendConstraint> bcons;
    std::vector<double> lam_d, lam_b;

    static constexpr int HASH_SIZE = 16384;
    std::vector<int> cell_head;
    std::vector<int> next_v;
    std::vector<std::pair<int,int>> self_pairs;

    void init(const SimParams& params, const double* init_pos) {
        P = params;
        N = P.nx * P.ny;
        m_v = P.mass / (double)N;
        w_inv = 1.0 / m_v;
        x.resize(N);
        x_prev.resize(N);
        v.assign(N, {0.0, 0.0, 0.0});
        w_eff.assign(N, w_inv);
        for (int i = 0; i < N; ++i) {
            x[i] = {init_pos[3*i], init_pos[3*i+1], init_pos[3*i+2]};
            x_prev[i] = x[i];
        }
        dcons.clear();
        bcons.clear();

        auto idx = [&](int iy, int ix) { return iy * P.nx + ix; };
        auto add_dist = [&](int i, int j, double comp) {
            double L0 = norm(x[i] - x[j]);
            dcons.push_back({i, j, L0, comp});
        };

        for (int iy = 0; iy < P.ny; ++iy) {
            for (int ix = 0; ix < P.nx; ++ix) {
                if (ix + 1 < P.nx) add_dist(idx(iy, ix), idx(iy, ix+1), P.comp_stretch);
                if (iy + 1 < P.ny) add_dist(idx(iy, ix), idx(iy+1, ix), P.comp_stretch);
                if (ix + 1 < P.nx && iy + 1 < P.ny) {
                    add_dist(idx(iy, ix), idx(iy+1, ix+1), P.comp_shear);
                    add_dist(idx(iy, ix+1), idx(iy+1, ix), P.comp_shear);
                }
                if (P.bend_2hop_comp > 0.0) {
                    if (ix + 2 < P.nx) add_dist(idx(iy, ix), idx(iy, ix+2), P.bend_2hop_comp);
                    if (iy + 2 < P.ny) add_dist(idx(iy, ix), idx(iy+2, ix), P.bend_2hop_comp);
                }
            }
        }

        if (P.comp_bend > 0.0) {
            for (int iy = 0; iy < P.ny - 1; ++iy) {
                for (int ix = 0; ix < P.nx - 1; ++ix) {
                    int v00 = idx(iy, ix);
                    int v01 = idx(iy, ix+1);
                    int v10 = idx(iy+1, ix);
                    int v11 = idx(iy+1, ix+1);
                    bcons.push_back({v01, v10, v00, v11});
                    if (iy + 2 < P.ny) bcons.push_back({v10, v11, v01, idx(iy+2, ix)});
                    if (ix + 2 < P.nx) bcons.push_back({v01, v11, v10, idx(iy, ix+2)});
                }
            }
        }

        lam_d.resize(dcons.size());
        lam_b.resize(bcons.size());
        cell_head.resize(HASH_SIZE);
        next_v.resize(N);
        self_pairs.reserve(N * 8);
    }

    static inline int hash_cell(int cx, int cy, int cz) {
        uint32_t h = (uint32_t)(cx * 73856093) ^ (uint32_t)(cy * 19349663) ^ (uint32_t)(cz * 83492791);
        return (int)(h & (HASH_SIZE - 1));
    }

    void build_self_pairs() {
        self_pairs.clear();
        if (P.self_dist <= 0.0) return;
        double cell = P.self_dist * 1.35;
        double inv_cell = 1.0 / cell;
        double r2_max = (P.self_dist * 1.35) * (P.self_dist * 1.35);
        std::fill(cell_head.begin(), cell_head.end(), -1);
        for (int i = 0; i < N; ++i) {
            int cx = (int)std::floor(x[i].x * inv_cell);
            int cy = (int)std::floor(x[i].y * inv_cell);
            int cz = (int)std::floor(x[i].z * inv_cell);
            int h = hash_cell(cx, cy, cz);
            next_v[i] = cell_head[h];
            cell_head[h] = i;
        }
        for (int i = 0; i < N; ++i) {
            int ix_i = i % P.nx, iy_i = i / P.nx;
            int cx0 = (int)std::floor(x[i].x * inv_cell);
            int cy0 = (int)std::floor(x[i].y * inv_cell);
            int cz0 = (int)std::floor(x[i].z * inv_cell);
            for (int dz = -1; dz <= 1; ++dz) {
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        int h = hash_cell(cx0+dx, cy0+dy, cz0+dz);
                        for (int j = cell_head[h]; j != -1; j = next_v[j]) {
                            if (j <= i) continue;
                            int ix_j = j % P.nx, iy_j = j / P.nx;
                            if (std::abs(ix_i - ix_j) <= 1 && std::abs(iy_i - iy_j) <= 1) continue;
                            if (norm2(x[i] - x[j]) < r2_max) {
                                self_pairs.push_back({i, j});
                            }
                        }
                    }
                }
            }
        }
    }

    static inline Vec3 matT_vec(const double* R, const Vec3& a) {
        return {
            R[0]*a.x + R[3]*a.y + R[6]*a.z,
            R[1]*a.x + R[4]*a.y + R[7]*a.z,
            R[2]*a.x + R[5]*a.y + R[8]*a.z
        };
    }
    static inline Vec3 mat_vec(const double* R, const Vec3& a) {
        return {
            R[0]*a.x + R[1]*a.y + R[2]*a.z,
            R[3]*a.x + R[4]*a.y + R[5]*a.z,
            R[6]*a.x + R[7]*a.y + R[8]*a.z
        };
    }

    void step_substep(double dt, const OBB* obbs, int n_obbs) {
        double damp = std::exp(-P.drag * dt);
        for (int i = 0; i < N; ++i) {
            v[i].z -= P.gravity * dt;
            v[i].x *= damp;
            v[i].y *= damp;
            v[i].z *= damp;
            x_prev[i] = x[i];
            x[i].x += v[i].x * dt;
            x[i].y += v[i].y * dt;
            x[i].z += v[i].z * dt;
        }

        struct AABB { double minx, maxx, miny, maxy, minz, maxz; };
        std::vector<AABB> aabbs(n_obbs);
        for (int b = 0; b < n_obbs; ++b) {
            const OBB& o = obbs[b];
            double ex = o.half[0] + o.inflate, ey = o.half[1] + o.inflate, ez = o.half[2] + o.inflate;
            double rx = std::abs(o.R[0])*ex + std::abs(o.R[1])*ey + std::abs(o.R[2])*ez;
            double ry = std::abs(o.R[3])*ex + std::abs(o.R[4])*ey + std::abs(o.R[5])*ez;
            double rz = std::abs(o.R[6])*ex + std::abs(o.R[7])*ey + std::abs(o.R[8])*ez;
            aabbs[b] = {o.c[0]-rx, o.c[0]+rx, o.c[1]-ry, o.c[1]+ry, o.c[2]-rz, o.c[2]+rz};
        }

        std::fill(lam_d.begin(), lam_d.end(), 0.0);
        std::fill(lam_b.begin(), lam_b.end(), 0.0);
        double dt2 = dt * dt;
        double inv_dt2 = 1.0 / dt2;
        double z_min = P.z_table + 0.5 * P.thickness;

        double z_hi = z_min;
        for (int i = 0; i < N; ++i) if (x[i].z > z_hi) z_hi = x[i].z;
        if (z_hi > z_min + 0.006) build_self_pairs();
        else self_pairs.clear();

        ContactInfo contacts[8];

        for (int it = 0; it < P.iters; ++it) {
            // 1. Stretch, shear, 2-hop constraints
            int nd = (int)dcons.size();
            for (int k = 0; k < nd; ++k) {
                const auto& c = dcons[k];
                Vec3 d = x[c.i] - x[c.j];
                double L = norm(d);
                if (L < 1e-12) continue;
                double C = L - c.rest;
                double a_t = c.comp * inv_dt2;
                double wi = w_eff[c.i], wj = w_eff[c.j];
                double wsum = wi + wj;
                if (wsum < 1e-18) continue;
                double dl = (-C - a_t * lam_d[k]) / (wsum + a_t);
                lam_d[k] += dl;
                double sci = wi * dl / L, scj = wj * dl / L;
                x[c.i].x += sci * d.x; x[c.i].y += sci * d.y; x[c.i].z += sci * d.z;
                x[c.j].x -= scj * d.x; x[c.j].y -= scj * d.y; x[c.j].z -= scj * d.z;
            }

            // 2. Dihedral angle bending constraints (exact non-singular Bridson gradient)
            int nb = (int)bcons.size();
            double ab_t = P.comp_bend * inv_dt2;
            for (int k = 0; k < nb; ++k) {
                const auto& b = bcons[k];
                Vec3 p1 = x[b.p1], p2 = x[b.p2], p3 = x[b.p3], p4 = x[b.p4];
                Vec3 e = p2 - p1;
                double L = norm(e);
                if (L < 1e-9) continue;
                Vec3 eh = (1.0 / L) * e;
                Vec3 d3 = p3 - p1;
                Vec3 d4 = p4 - p1;
                Vec3 c1 = cross(e, d3);
                Vec3 c2 = cross(d4, e);
                double a1 = norm(c1);
                double a2 = norm(c2);
                if (a1 < 5e-6 || a2 < 5e-6) continue;
                Vec3 n1 = (1.0 / a1) * c1;
                Vec3 n2 = (1.0 / a2) * c2;
                double cos_t = std::max(-1.0, std::min(1.0, dot(n1, n2)));
                double sin_t = dot(cross(n2, n1), eh);
                double theta = std::atan2(sin_t, cos_t);
                if (std::abs(theta) < 1e-9) continue;

                Vec3 q3 = (L / a1) * n1;
                Vec3 q4 = (L / a2) * n2;
                double u1 = dot(d3, e) / (L * L);
                double u2 = dot(d4, e) / (L * L);
                Vec3 q2 = (-u1) * q3 + (-u2) * q4;
                Vec3 q1 = (-(1.0 - u1)) * q3 + (-(1.0 - u2)) * q4;

                double w1 = w_eff[b.p1], w2 = w_eff[b.p2], w3 = w_eff[b.p3], w4 = w_eff[b.p4];
                double denom = w1*norm2(q1) + w2*norm2(q2) + w3*norm2(q3) + w4*norm2(q4) + ab_t;
                if (denom < 1e-14) continue;
                double dl = (-theta - ab_t * lam_b[k]) / denom;
                lam_b[k] += dl;
                double max_dp = std::max({std::abs(w1*dl)*norm(q1), std::abs(w2*dl)*norm(q2), std::abs(w3*dl)*norm(q3), std::abs(w4*dl)*norm(q4)});
                double clamp_s = (max_dp > 0.002) ? (0.002 / max_dp) : 1.0;
                x[b.p1] = x[b.p1] + (clamp_s * w1 * dl) * q1;
                x[b.p2] = x[b.p2] + (clamp_s * w2 * dl) * q2;
                x[b.p3] = x[b.p3] + (clamp_s * w3 * dl) * q3;
                x[b.p4] = x[b.p4] + (clamp_s * w4 * dl) * q4;
            }

            // 3. Cloth-cloth self-collision & friction
            if (P.self_dist > 0.0) {
                double sd = P.self_dist;
                double sd2 = sd * sd;
                for (const auto& pr : self_pairs) {
                    int i = pr.first, j = pr.second;
                    Vec3 d = x[i] - x[j];
                    double d2 = norm2(d);
                    if (d2 >= sd2 || d2 < 1e-14) continue;
                    double dist = std::sqrt(d2);
                    Vec3 n = (1.0 / dist) * d;
                    double corr = 0.5 * (sd - dist);
                    x[i] = x[i] + corr * n;
                    x[j] = x[j] - corr * n;
                    if (P.mu_cloth > 0.0) {
                        Vec3 dp_rel = (x[i] - x_prev[i]) - (x[j] - x_prev[j]);
                        Vec3 dp_t = dp_rel - dot(dp_rel, n) * n;
                        double tlen = norm(dp_t);
                        if (tlen > 1e-12) {
                            double fc = std::min(0.5 * tlen, P.mu_cloth * corr);
                            Vec3 fvec = (fc / tlen) * dp_t;
                            x[i] = x[i] - fvec;
                            x[j] = x[j] + fvec;
                        }
                    }
                }
            }

            // 4. Simultaneous Rigid Body (OBBs + Table) Contact & Hookean-Clamping Coulomb Friction
            for (int i = 0; i < N; ++i) {
                Vec3 xi = x[i];
                int nc = 0;

                // Gather all active OBB contacts for vertex i
                for (int b = 0; b < n_obbs && nc < 7; ++b) {
                    const AABB& ab = aabbs[b];
                    if (xi.x < ab.minx || xi.x > ab.maxx ||
                        xi.y < ab.miny || xi.y > ab.maxy ||
                        xi.z < ab.minz || xi.z > ab.maxz) continue;
                    const OBB& o = obbs[b];
                    Vec3 c_curr = {o.c[0], o.c[1], o.c[2]};
                    Vec3 pl = matT_vec(o.R, xi - c_curr);
                    double ex = o.half[0] + o.inflate;
                    double ey = o.half[1] + o.inflate;
                    double ez = o.half[2] + o.inflate;
                    double dx = ex - std::abs(pl.x);
                    if (dx <= 0.0) continue;
                    double dy = ey - std::abs(pl.y);
                    if (dy <= 0.0) continue;
                    double dz = ez - std::abs(pl.z);
                    if (dz <= 0.0) continue;

                    // Minimum penetration axis (rounded-box bevel: if close to +X tip AND close to Y side, bias toward Y so closing fingers scoop cloth inward!)
                    Vec3 n_loc = {0, 0, 0};
                    double dn = 0.0;
                    Vec3 pl_surf = pl;
                    if (dy <= dx && dy <= dz) {
                        dn = dy;
                        double sgn = (pl.y >= 0.0) ? 1.0 : -1.0;
                        n_loc.y = sgn;
                        pl_surf.y = sgn * ey;
                    } else if (dz <= dx && dz <= dy) {
                        dn = dz;
                        double sgn = (pl.z >= 0.0) ? 1.0 : -1.0;
                        n_loc.z = sgn;
                        pl_surf.z = sgn * ez;
                    } else {
                        dn = dx;
                        double sgn = (pl.x >= 0.0) ? 1.0 : -1.0;
                        n_loc.x = sgn;
                        pl_surf.x = sgn * ex;
                    }
                    Vec3 n_w = mat_vec(o.R, n_loc);
                    Vec3 c_prev = {o.c_prev[0], o.c_prev[1], o.c_prev[2]};
                    Vec3 x_surf_curr = c_curr + mat_vec(o.R, pl_surf);
                    Vec3 x_surf_prev = c_prev + mat_vec(o.R_prev, pl_surf);
                    bool is_pad = (o.inner_y_sign != 0) && (n_loc.y * o.inner_y_sign < -0.5);
                    double ms = is_pad ? o.mu_s : o.mu_outer;
                    double mk = is_pad ? o.mu_k : o.mu_outer;
                    contacts[nc++] = {n_w, dn, x_surf_curr - x_surf_prev, ms, mk, 0};
                }

                // Check table contact (including if OBB pushes vertex toward table!)
                double z_proj = xi.z;
                for (int k = 0; k < nc; ++k) z_proj += contacts[k].dn * contacts[k].n.z;
                if (xi.z < z_min || z_proj < z_min) {
                    double dn_tab = std::max(z_min - xi.z, z_min - z_proj);
                    if (dn_tab > 0.0) {
                        contacts[nc++] = {{0.0, 0.0, 1.0}, dn_tab, {0.0, 0.0, 0.0}, P.mu_table_s, P.mu_table_k, 1};
                    }
                }

                w_eff[i] = w_inv;
                if (nc == 0) continue;

                // If only 1 contact was found, check if projecting out lands inside an opposing contact (prevents ping-ponging between tightly closed jaws!)
                if (nc == 1) {
                    Vec3 x_mid = xi + 0.5 * contacts[0].dn * contacts[0].n;
                    for (int b = 0; b < n_obbs && nc < 7; ++b) {
                        const AABB& ab = aabbs[b];
                        if (x_mid.x < ab.minx || x_mid.x > ab.maxx ||
                            x_mid.y < ab.miny || x_mid.y > ab.maxy ||
                            x_mid.z < ab.minz || x_mid.z > ab.maxz) continue;
                        const OBB& o = obbs[b];
                        Vec3 c_curr = {o.c[0], o.c[1], o.c[2]};
                        Vec3 pl = matT_vec(o.R, x_mid - c_curr);
                        double ex = o.half[0] + o.inflate, ey = o.half[1] + o.inflate, ez = o.half[2] + o.inflate;
                        double dx = ex - std::abs(pl.x), dy = ey - std::abs(pl.y), dz = ez - std::abs(pl.z);
                        if (dx <= 0.0 || dy <= 0.0 || dz <= 0.0) continue;
                        Vec3 n_loc = {0,0,0}; double dn = 0.0; Vec3 pl_surf = pl;
                        if (dy <= dx && dy <= dz) { dn = dy; double sgn = (pl.y>=0)?1.0:-1.0; n_loc.y = sgn; pl_surf.y = sgn*ey; }
                        else if (dz <= dx && dz <= dy) { dn = dz; double sgn = (pl.z>=0)?1.0:-1.0; n_loc.z = sgn; pl_surf.z = sgn*ez; }
                        else { dn = dx; double sgn = (pl.x>=0)?1.0:-1.0; n_loc.x = sgn; pl_surf.x = sgn*ex; }
                        Vec3 n_w = mat_vec(o.R, n_loc);
                        if (dot(n_w, contacts[0].n) < -0.3) {
                            Vec3 c_prev = {o.c_prev[0], o.c_prev[1], o.c_prev[2]};
                            Vec3 x_sc = c_curr + mat_vec(o.R, pl_surf);
                            Vec3 x_sp = c_prev + mat_vec(o.R_prev, pl_surf);
                            bool is_pad = (o.inner_y_sign != 0) && (n_loc.y * o.inner_y_sign < -0.5);
                            contacts[nc++] = {n_w, dn, x_sc - x_sp, is_pad ? o.mu_s : o.mu_outer, is_pad ? o.mu_k : o.mu_outer, 0};
                            // Also re-evaluate contact 0 at x_mid so both are balanced
                            xi = x_mid;
                            contacts[0].dn *= 0.5;
                            break;
                        }
                    }
                }

                // Compute per-contact pairwise opposing compression delta_opp[k]
                // Only genuinely opposing contacts (n_k . n_j < -0.3) generate clamping normal force!
                double d_opp[8] = {0};
                Vec3 sum_vec = {0.0, 0.0, 0.0};
                for (int k = 0; k < nc; ++k) {
                    sum_vec = sum_vec + contacts[k].dn * contacts[k].n;
                    for (int j = 0; j < nc; ++j) {
                        if (j == k) continue;
                        double opp = -dot(contacts[k].n, contacts[j].n);
                        if (opp > 0.3) {
                            // Unilateral Signorini condition: two surfaces moving apart cannot exert clamping compression!
                            double sep_vel = dot(contacts[k].dp_surf - contacts[j].dp_surf, contacts[k].n);
                            if (sep_vel >= -2e-5) {
                                double dc = opp * std::min(contacts[k].dn, contacts[j].dn);
                                if (dc > d_opp[k]) d_opp[k] = dc;
                            }
                        }
                    }
                }

                // Coupled implicit contact Hessian effective inverse mass:
                // When compressed between opposing rigid surfaces (max_opp > 0), vertex resists stretch yank with contact stiffness!
                double max_opp = 0.0;
                for (int k = 0; k < nc; ++k) if (d_opp[k] > max_opp) max_opp = d_opp[k];
                if (max_opp > 1e-6) {
                    double k_eff = std::min(P.f_clamp_max / 1e-4, P.k_pad * (max_opp / 1e-4));
                    w_eff[i] = 1.0 / (m_v + k_eff * dt2);
                }

                // Equilibrium normal position update
                if (nc == 1) {
                    xi = xi + sum_vec;
                } else {
                    xi = xi + 0.5 * sum_vec;
                    if (xi.z < z_min) xi.z = z_min;
                }

                // Pairwise Hookean clamping normal force & Coulomb friction
                if (nc == 1) {
                    const auto& c = contacts[0];
                    Vec3 dp_rel = (xi - x_prev[i]) - c.dp_surf;
                    Vec3 dp_t = dp_rel - dot(dp_rel, c.n) * c.n;
                    double tlen = norm(dp_t);
                    if (tlen > 1e-12) {
                        if (tlen <= c.mu_s * c.dn) {
                            xi = xi - dp_t;
                        } else {
                            double corr = std::min(tlen, c.mu_k * c.dn);
                            xi = xi - (corr / tlen) * dp_t;
                        }
                    }
                } else {
                    Vec3 dp_surf_avg = {0.0, 0.0, 0.0};
                    double w_sum = 0.0;
                    double cap_s = 0.0, cap_k = 0.0;
                    int dom = 0;
                    double dom_w = -1.0;
                    for (int k = 0; k < nc; ++k) {
                        const auto& c = contacts[k];
                        double f_clamp = std::min(P.f_clamp_max, P.k_pad * d_opp[k]);
                        double dn_eff = c.dn + (f_clamp * dt2) * w_inv;
                        double wk = c.mu_s * dn_eff;
                        dp_surf_avg = dp_surf_avg + wk * c.dp_surf;
                        w_sum += wk;
                        cap_s += c.mu_s * dn_eff;
                        cap_k += c.mu_k * dn_eff;
                        if (wk > dom_w) { dom_w = wk; dom = k; }
                    }
                    if (w_sum > 1e-12) {
                        dp_surf_avg = (1.0 / w_sum) * dp_surf_avg;
                        Vec3 dp_rel = (xi - x_prev[i]) - dp_surf_avg;
                        Vec3 dp_t = dp_rel - dot(dp_rel, contacts[dom].n) * contacts[dom].n;
                        double tlen = norm(dp_t);
                        if (tlen > 1e-12) {
                            if (tlen <= cap_s) {
                                xi = xi - dp_t;
                            } else {
                                double corr = std::min(tlen, cap_k);
                                xi = xi - (corr / tlen) * dp_t;
                            }
                        }
                    }
                }
                if (xi.z < z_min) xi.z = z_min;
                x[i] = xi;
            }
        }

        double inv_dt = 1.0 / dt;
        for (int i = 0; i < N; ++i) {
            Vec3 vi = (x[i] - x_prev[i]) * inv_dt;
            double sp = norm(vi);
            if (sp > 5.0) vi = (5.0 / sp) * vi;
            v[i] = vi;
        }
    }
};

extern "C" {
    ClothSim* sim_create(const SimParams* params, const double* init_pos) {
        ClothSim* s = new ClothSim();
        s->init(*params, init_pos);
        return s;
    }
    void sim_destroy(ClothSim* s) {
        delete s;
    }
    void sim_step_substep(ClothSim* s, double dt, const OBB* obbs, int n_obbs) {
        s->step_substep(dt, obbs, n_obbs);
    }
    void sim_get_pos(ClothSim* s, double* out_pos) {
        for (int i = 0; i < s->N; ++i) {
            out_pos[3*i]   = s->x[i].x;
            out_pos[3*i+1] = s->x[i].y;
            out_pos[3*i+2] = s->x[i].z;
        }
    }
}

// Fast exact software Z-buffer rasterizer for visible towel mask
static inline void proj_pt(const Vec3& pw, const double* R_cw, const double* t_cw,
                           double f, double cx, double cy, double k1,
                           double& u, double& v, double& zc) {
    double px = R_cw[0]*pw.x + R_cw[1]*pw.y + R_cw[2]*pw.z + t_cw[0];
    double py = R_cw[3]*pw.x + R_cw[4]*pw.y + R_cw[5]*pw.z + t_cw[1];
    double pz = R_cw[6]*pw.x + R_cw[7]*pw.y + R_cw[8]*pw.z + t_cw[2];
    zc = pz;
    if (pz < 0.02) pz = 0.02;
    double x = px / pz, y = py / pz;
    double sc = 1.0 + k1 * (x*x + y*y);
    u = f * x * sc + cx;
    v = f * y * sc + cy;
}

static inline void raster_tri(double u0, double v0, double z0,
                              double u1, double v1, double z1,
                              double u2, double v2, double z2,
                              uint8_t label, int W, int H,
                              float* zbuf, uint8_t* lbuf) {
    if (z0 < 0.03 || z1 < 0.03 || z2 < 0.03) return;
    int minx = std::max(0, (int)std::floor(std::min({u0, u1, u2})));
    int maxx = std::min(W - 1, (int)std::ceil(std::max({u0, u1, u2})));
    int miny = std::max(0, (int)std::floor(std::min({v0, v1, v2})));
    int maxy = std::min(H - 1, (int)std::ceil(std::max({v0, v1, v2})));
    if (minx > maxx || miny > maxy) return;

    double area = (u1 - u0)*(v2 - v0) - (u2 - u0)*(v1 - v0);
    if (std::abs(area) < 1e-6) return;
    double inv_area = 1.0 / area;
    double iz0 = 1.0 / z0, iz1 = 1.0 / z1, iz2 = 1.0 / z2;

    for (int y = miny; y <= maxy; ++y) {
        double py = y + 0.5;
        for (int x = minx; x <= maxx; ++x) {
            double px = x + 0.5;
            double w0 = ((u1 - px)*(v2 - py) - (u2 - px)*(v1 - py)) * inv_area;
            double w1 = ((u2 - px)*(v0 - py) - (u0 - px)*(v2 - py)) * inv_area;
            double w2 = 1.0 - w0 - w1;
            if (w0 >= -1e-5 && w1 >= -1e-5 && w2 >= -1e-5) {
                float z = (float)(1.0 / (w0*iz0 + w1*iz1 + w2*iz2));
                int idx = y * W + x;
                if (z < zbuf[idx]) {
                    zbuf[idx] = z;
                    lbuf[idx] = label;
                }
            }
        }
    }
}

static const int BOX_TRIS[12][3] = {
    {0,1,3},{0,3,2}, {4,6,7},{4,7,5},
    {0,4,5},{0,5,1}, {2,3,7},{2,7,6},
    {0,2,6},{0,6,4}, {1,5,7},{1,7,3}
};

extern "C" void rasterize_visible_towel(
    const double* pos, int nx, int ny,
    const OBB* obbs, int n_obbs,
    const double* R_cw, const double* t_cw,
    double f, double cx, double cy, double k1,
    int W, int H, uint8_t* out_mask)
{
    std::vector<float> zbuf(W * H, 1e9f);
    std::vector<uint8_t> lbuf(W * H, 0);

    int N = nx * ny;
    std::vector<double> pu(N), pv(N), pz(N);
    for (int i = 0; i < N; ++i) {
        proj_pt({pos[3*i], pos[3*i+1], pos[3*i+2]}, R_cw, t_cw, f, cx, cy, k1, pu[i], pv[i], pz[i]);
    }
    for (int iy = 0; iy < ny - 1; ++iy) {
        for (int ix = 0; ix < nx - 1; ++ix) {
            int i00 = iy*nx + ix;
            int i01 = i00 + 1;
            int i10 = i00 + nx;
            int i11 = i10 + 1;
            raster_tri(pu[i00], pv[i00], pz[i00], pu[i01], pv[i01], pz[i01], pu[i10], pv[i10], pz[i10], 1, W, H, zbuf.data(), lbuf.data());
            raster_tri(pu[i01], pv[i01], pz[i01], pu[i11], pv[i11], pz[i11], pu[i10], pv[i10], pz[i10], 1, W, H, zbuf.data(), lbuf.data());
        }
    }

    for (int b = 0; b < n_obbs; ++b) {
        const OBB& o = obbs[b];
        double cu[8], cv[8], cz[8];
        int k = 0;
        for (int sx = -1; sx <= 1; sx += 2) {
            for (int sy = -1; sy <= 1; sy += 2) {
                for (int sz = -1; sz <= 1; sz += 2) {
                    Vec3 loc = {sx*o.half[0], sy*o.half[1], sz*o.half[2]};
                    Vec3 pw = {
                        o.c[0] + o.R[0]*loc.x + o.R[1]*loc.y + o.R[2]*loc.z,
                        o.c[1] + o.R[3]*loc.x + o.R[4]*loc.y + o.R[5]*loc.z,
                        o.c[2] + o.R[6]*loc.x + o.R[7]*loc.y + o.R[8]*loc.z
                    };
                    proj_pt(pw, R_cw, t_cw, f, cx, cy, k1, cu[k], cv[k], cz[k]);
                    k++;
                }
            }
        }
        for (int t = 0; t < 12; ++t) {
            int a = BOX_TRIS[t][0], c = BOX_TRIS[t][1], d = BOX_TRIS[t][2];
            raster_tri(cu[a], cv[a], cz[a], cu[c], cv[c], cz[c], cu[d], cv[d], cz[d], 2, W, H, zbuf.data(), lbuf.data());
        }
    }

    for (int i = 0; i < W * H; ++i) {
        out_mask[i] = (lbuf[i] == 1) ? 1 : 0;
    }
}
