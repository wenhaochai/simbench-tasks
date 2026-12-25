#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>

struct Vec3 {
    double x, y, z;
    Vec3() : x(0), y(0), z(0) {}
    Vec3(double x_, double y_, double z_) : x(x_), y(y_), z(z_) {}
    Vec3 operator+(const Vec3& b) const { return Vec3(x + b.x, y + b.y, z + b.z); }
    Vec3 operator-(const Vec3& b) const { return Vec3(x - b.x, y - b.y, z - b.z); }
    Vec3 operator*(double s) const { return Vec3(x * s, y * s, z * s); }
    Vec3& operator+=(const Vec3& b) { x += b.x; y += b.y; z += b.z; return *this; }
    Vec3& operator-=(const Vec3& b) { x -= b.x; y -= b.y; z -= b.z; return *this; }
};

inline double dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return Vec3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
inline double norm(const Vec3& a) { return std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z); }

struct Mat3 {
    double m[9]; // row-major
    Vec3 mul(const Vec3& v) const {
        return Vec3(m[0] * v.x + m[1] * v.y + m[2] * v.z,
                    m[3] * v.x + m[4] * v.y + m[5] * v.z,
                    m[6] * v.x + m[7] * v.y + m[8] * v.z);
    }
    Vec3 mulT(const Vec3& v) const {
        return Vec3(m[0] * v.x + m[3] * v.y + m[6] * v.z,
                    m[1] * v.x + m[4] * v.y + m[7] * v.z,
                    m[2] * v.x + m[5] * v.y + m[8] * v.z);
    }
    Mat3 operator*(const Mat3& B) const {
        Mat3 C;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                C.m[3 * r + c] = m[3 * r + 0] * B.m[0 + c] +
                                 m[3 * r + 1] * B.m[3 + c] +
                                 m[3 * r + 2] * B.m[6 + c];
        return C;
    }
};

inline Mat3 rot_x(double a) {
    double c = std::cos(a), s = std::sin(a);
    Mat3 R = {{1, 0, 0, 0, c, -s, 0, s, c}};
    return R;
}
inline Mat3 rot_y(double a) {
    double c = std::cos(a), s = std::sin(a);
    Mat3 R = {{c, 0, s, 0, 1, 0, -s, 0, c}};
    return R;
}
inline Mat3 rot_z(double a) {
    double c = std::cos(a), s = std::sin(a);
    Mat3 R = {{c, -s, 0, s, c, 0, 0, 0, 1}};
    return R;
}

struct OBB {
    Vec3 pos;
    Mat3 R;
    Vec3 half;
    Vec3 vel;
    Vec3 omega;
    double mu;
    bool is_mov_jaw;
};

struct Cylinder {
    Vec3 a, b;       // axis endpoints
    Vec3 axis;       // unit (b - a)
    double len;
    double radius;   // radius at endpoint a
    double radius_b; // radius at endpoint b (conical frustum draft on stems)
    double mu;
    bool has_back_lip; // T-cap retaining back flange at a = wn
    bool round_end_b;  // front face at b = wt
};

struct SimParams {
    double z_table;
    Vec3 wall_pt;
    Vec3 wall_normal; // points into workspace (-X_mat)
    double mu_table;
    double mu_wall;
    double mu_stem;
    double mu_cap;
    double mu_jaw;
    double mu_body;

    double mass_total;
    double r_thick;    // half-thickness of ribbon contact shell (m)
    double k_stretch;  // longitudinal edge spring stiffness (N/m)
    double c_stretch;
    double k_width;    // transverse width spring (N/m)
    double c_width;
    double k_shear;    // in-plane shear diagonal spring (N/m)
    double c_shear;
    double k_bend;     // 2-step longitudinal bending spring (N/m)
    double c_bend;
    double rest_strain_scale;
    double air_drag;

    double k_contact;
    double c_contact;
    double k_tan;      // Cundall-Strack tangential static friction spring stiffness

    double kp_grip;
    double kv_grip;
    double tau_max;
    double grip_offset_deg;
    double grip_scale;
    double hz_slope;
    int use_jaw_rungs;
    double stem_draft;
    double z_piv;
};

// Exact SO-101 5-DOF forward kinematics for robot collision bodies
static void compute_robot_frames(const double q[5], Vec3& p_forearm, Mat3& R_forearm,
                                 Vec3& p_wrist, Mat3& R_wrist, Vec3& p_grip, Mat3& R_grip) {
    Mat3 R0 = rot_z(-q[0]);
    Mat3 R1 = rot_y(q[1]);
    Mat3 R2 = rot_y(q[2]);
    Mat3 R3 = rot_y(q[3]);
    Mat3 R4 = rot_x(-q[4]);

    Mat3 R01 = R0 * R1;
    Mat3 R012 = R01 * R2;
    Mat3 R0123 = R012 * R3;
    Mat3 R01234 = R0123 * R4;

    Vec3 p_pan(0.03883530, 0.0, 0.0);
    Vec3 p_lift = p_pan + R0.mul(Vec3(0.03039920, 0.0, 0.11660000));
    Vec3 p_elbow = p_lift + R01.mul(Vec3(0.02800000, 0.0, 0.11257000));
    p_forearm = p_elbow;
    R_forearm = R012;

    p_wrist = p_elbow + R012.mul(Vec3(0.13490000, 0.0, 0.00520000));
    R_wrist = R0123;

    p_grip = p_wrist + R0123.mul(Vec3(0.06000000, -0.00017780, 0.0));
    R_grip = R01234;
}

// Signed distance field of C^1-smooth 1-piece stadium-thumb conical-beak SO-101 caliper jaw
inline bool sdf_caliper_jaw(const Vec3& p, const Vec3& origin, const Mat3& R_jaw, bool is_mov, double rad,
                            double sp_hz_slope, double z_piv, double& pen, Vec3& normal_w, bool& is_inner_pad) {
    Vec3 pl = R_jaw.mulT(p - origin);
    const double x0 = is_mov ? 0.0180 : 0.0340;
    const double x_round = is_mov ? 0.0826 : 0.0986;
    const double R_xy = 0.0075;
    const double x1 = x_round + R_xy;
    const double Lx = x1 - x0;
    const double y_c = is_mov ? 0.0010 : 0.0002;

    if (pl.x < x0 - rad || pl.x > x1 + rad) return false;
    if (std::abs(pl.y - y_c) > R_xy + rad) return false;

    double xs = std::clamp(pl.x, x0, x_round);
    double rx = pl.x - xs;
    double ry = pl.y - y_c;
    double r_xy = std::sqrt(rx * rx + ry * ry);
    double d_xy = r_xy - R_xy;
    if (d_xy > rad) return false;
    double ux = (r_xy > 1e-12) ? (rx / r_xy) : 0.0;
    double uy = (r_xy > 1e-12) ? (ry / r_xy) : ((ry >= 0.0) ? 1.0 : -1.0);

    double t = std::clamp((pl.x - x0) / Lx, 0.0, 1.0);
    double hz = 0.0056 - sp_hz_slope * t;
    double dhz_dx = -sp_hz_slope / Lx;

    // Smooth proximal caliper throat arch for t < 0.68
    double arch = 0.0, darch_dx = 0.0;
    if (t < 0.68) {
        double u = (0.68 - t) / 0.68;
        arch = 0.0065 * u * u;
        darch_dx = -0.0065 * 2.0 * u / (0.68 * Lx);
    }

    double zc, dzc_dx;
    if (!is_mov) {
        zc = 0.0105 + arch + hz;
        dzc_dx = darch_dx + dhz_dx;
    } else {
        zc = (0.0118 - z_piv) - arch - hz;
        dzc_dx = -darch_dx - dhz_dx;
    }

    double sz = (pl.z >= zc) ? 1.0 : -1.0;
    double dz = std::abs(pl.z - zc) - hz;
    if (dz > rad) return false;

    is_inner_pad = (t >= 0.64) && (d_xy < -0.0006) && ((!is_mov && sz < 0.0) || (is_mov && sz > 0.0));
    double nx_from_z = -sz * dzc_dx - dhz_dx;

    if (d_xy <= 0.0 && dz <= 0.0) {
        Vec3 nl;
        if (dz >= d_xy) {
            pen = rad - dz;
            nl = Vec3(nx_from_z, 0.0, sz);
        } else {
            pen = rad - d_xy;
            nl = Vec3(ux, uy, 0.0);
        }
        double ln = norm(nl);
        normal_w = R_jaw.mul(nl * (1.0 / ln));
        return true;
    } else {
        double c_xy = std::max(d_xy, 0.0);
        double c_z  = std::max(dz, 0.0);
        double dist = std::sqrt(c_xy * c_xy + c_z * c_z);
        if (dist >= rad || dist < 1e-12) return false;
        pen = rad - dist;
        Vec3 nl(c_xy * ux + c_z * nx_from_z, c_xy * uy, c_z * sz);
        double ln = norm(nl);
        if (ln < 1e-12) return false;
        normal_w = R_jaw.mul(nl * (1.0 / ln));
        return true;
    }
}

// Signed distance field of oriented bounding box expanded by rad
inline bool sdf_obb(const Vec3& p, const OBB& box, double rad, double& pen, Vec3& normal_w) {
    Vec3 pl = box.R.mulT(p - box.pos);
    double dx = std::abs(pl.x) - box.half.x;
    double dy = std::abs(pl.y) - box.half.y;
    double dz = std::abs(pl.z) - box.half.z;
    if (dx > rad || dy > rad || dz > rad) return false;

    if (dx <= 0.0 && dy <= 0.0 && dz <= 0.0) {
        Vec3 nl(0, 0, 0);
        if (dx >= dy && dx >= dz) {
            pen = rad - dx;
            nl.x = (pl.x >= 0.0) ? 1.0 : -1.0;
        } else if (dy >= dx && dy >= dz) {
            pen = rad - dy;
            nl.y = (pl.y >= 0.0) ? 1.0 : -1.0;
        } else {
            pen = rad - dz;
            nl.z = (pl.z >= 0.0) ? 1.0 : -1.0;
        }
        normal_w = box.R.mul(nl);
        return true;
    } else {
        double cx = std::max(dx, 0.0);
        double cy = std::max(dy, 0.0);
        double cz = std::max(dz, 0.0);
        double dist = std::sqrt(cx * cx + cy * cy + cz * cz);
        if (dist >= rad || dist < 1e-12) return false;
        pen = rad - dist;
        Vec3 nl((pl.x >= 0 ? cx : -cx) / dist,
                (pl.y >= 0 ? cy : -cy) / dist,
                (pl.z >= 0 ? cz : -cz) / dist);
        normal_w = box.R.mul(nl);
        return true;
    }
}

// Signed distance field of finite cylinder / conical frustum [a, b] expanded by rad
inline bool sdf_cylinder(const Vec3& p, const Cylinder& cyl, double rad, double& pen, Vec3& normal_w) {
    Vec3 ap = p - cyl.a;
    double t = dot(ap, cyl.axis);
    if (t < -rad || t > cyl.len + rad) return false;
    Vec3 radial_vec = ap - cyl.axis * t;
    double r = norm(radial_vec);
    double tc = std::clamp(t, 0.0, cyl.len);
    double m = (cyl.radius_b - cyl.radius) / cyl.len;
    double r_loc = cyl.radius + m * tc;
    double inv_s = 1.0 / std::sqrt(1.0 + m * m);
    double dr = (r - r_loc) * inv_s;
    if (dr > rad) return false;

    Vec3 r_hat = (r > 1e-10) ? (radial_vec * (1.0 / r)) : Vec3(0, 0, 1);
    Vec3 n_lat = (r_hat - cyl.axis * m) * inv_s;
    double dt_a = -t;
    double dt_b = t - cyl.len;

    if (dr <= 0.0 && dt_a <= 0.0 && dt_b <= 0.0) {
        if (cyl.has_back_lip && dr < -0.0018 && t < 0.85 * cyl.len) {
            pen = rad + t;
            normal_w = cyl.axis * -1.0;
            return true;
        }
        double esc_r = -dr;
        double esc_a = cyl.has_back_lip ? t : 1e9;
        double esc_b = cyl.round_end_b ? (cyl.len - t) : 1e9;
        if (esc_a <= esc_r && esc_a <= esc_b) {
            pen = rad + esc_a;
            normal_w = cyl.axis * -1.0;
        } else if (esc_b < esc_r) {
            pen = rad + esc_b;
            normal_w = cyl.axis;
        } else {
            pen = rad + esc_r;
            normal_w = n_lat;
        }
        return true;
    } else {
        double cr = std::max(dr, 0.0);
        double ca = std::max(dt_a, 0.0);
        double cb = std::max(dt_b, 0.0);
        double cz = std::max(ca, cb);
        double dist = std::sqrt(cr * cr + cz * cz);
        if (dist >= rad || dist < 1e-12) return false;
        pen = rad - dist;
        Vec3 n_ax = (dt_b > 0.0) ? cyl.axis : (cyl.axis * -1.0);
        Vec3 n_comb = n_lat * cr + n_ax * cz;
        double ln = norm(n_comb);
        if (ln < 1e-12) return false;
        normal_w = n_comb * (1.0 / ln);
        return true;
    }
}

// Regularized Cundall-Strack elastic-plastic tangential static + Coulomb sliding contact
inline void apply_cundall_contact(
    const Vec3& p, const Vec3& v, const Vec3& v_surf,
    double pen, const Vec3& n, double mu,
    const SimParams& sp, double dt,
    Vec3& xi, bool& was_active, Vec3& F_out,
    double k_scale = 1.0
) {
    (void)p;
    Vec3 v_rel = v - v_surf;
    double vn = dot(v_rel, n);
    double kc = sp.k_contact * k_scale;
    double cc = sp.c_contact * k_scale;
    double kt = sp.k_tan * k_scale;
    double fn = kc * pen - cc * vn;
    if (fn < 0.0) fn = 0.0;
    Vec3 vt = v_rel - n * vn;
    if (!was_active) {
        xi = vt * dt;
        was_active = true;
    } else {
        xi = xi - n * dot(xi, n) + vt * dt;
    }
    if (fn <= 0.0) {
        F_out = Vec3(0, 0, 0);
        return;
    }
    Vec3 ft_trial = (xi * (-kt)) - (vt * (0.20 * cc));
    double ft_mag = norm(ft_trial);
    double ft_max = mu * fn;
    Vec3 ft = ft_trial;
    if (ft_mag > ft_max && ft_mag > 1e-12) {
        ft = ft_trial * (ft_max / ft_mag);
        if (kt > 1e-9) {
            xi = ft * (-1.0 / kt);
        }
    }
    F_out = n * fn + ft;
}

extern "C" {

void simulate_band(
    int N,                      // nodes per edge (total vertices = 2*N: 0..N-1 bottom, N..2N-1 top)
    const double* init_verts,   // (2*N, 3) initial 3D vertex positions at frame 0
    int n_frames,
    const double* t_frames,     // (n_frames,)
    const double* joints_rad,   // (n_frames, 5)
    const double* gripper_raw,  // (n_frames,)
    const double* pillars_pts,  // (3, 3, 3): 3 pillars x (base, neck, tip) x 3
    double R_stem,
    double R_cap,
    const SimParams* sp_ptr,
    int substeps_per_frame,
    double* out_verts,          // (n_frames, 2*N, 3)
    double* out_qgrip           // (n_frames,) simulated moving jaw angle (rad)
) {
    const SimParams sp = *sp_ptr;
    const int NV = 2 * N;
    const double m_v = sp.mass_total / NV;
    const double inv_m = 1.0 / m_v;

    std::vector<Vec3> pos(NV), vel(NV, Vec3(0, 0, 0)), force(NV);
    for (int i = 0; i < NV; ++i) {
        pos[i] = Vec3(init_verts[3 * i + 0], init_verts[3 * i + 1], init_verts[3 * i + 2]);
        out_verts[3 * i + 0] = pos[i].x;
        out_verts[3 * i + 1] = pos[i].y;
        out_verts[3 * i + 2] = pos[i].z;
    }

    // Precompute initial spring rest lengths from frame-0 configuration
    std::vector<double> L0_bot(N), L0_top(N), L0_wid(N), L0_d1(N), L0_d2(N), L0_b_bot(N), L0_b_top(N);
    for (int i = 0; i < N; ++i) {
        int j = (i + 1) % N;
        int k2 = (i + 2) % N;
        L0_bot[i]   = norm(pos[j] - pos[i]) * sp.rest_strain_scale;
        L0_top[i]   = norm(pos[N + j] - pos[N + i]) * sp.rest_strain_scale;
        L0_wid[i]   = norm(pos[N + i] - pos[i]);
        L0_d1[i]    = norm(pos[N + j] - pos[i]) * sp.rest_strain_scale;
        L0_d2[i]    = norm(pos[j] - pos[N + i]) * sp.rest_strain_scale;
        L0_b_bot[i] = norm(pos[k2] - pos[i]) * sp.rest_strain_scale;
        L0_b_top[i] = norm(pos[N + k2] - pos[N + i]) * sp.rest_strain_scale;
    }

    // Build 6 pillar colliders (3 tapered stems + 3 T-caps)
    Cylinder cyls[6];
    for (int i = 0; i < 3; ++i) {
        Vec3 wb(pillars_pts[i * 9 + 0], pillars_pts[i * 9 + 1], pillars_pts[i * 9 + 2]);
        Vec3 wn(pillars_pts[i * 9 + 3], pillars_pts[i * 9 + 4], pillars_pts[i * 9 + 5]);
        Vec3 wt(pillars_pts[i * 9 + 6], pillars_pts[i * 9 + 7], pillars_pts[i * 9 + 8]);
        Vec3 u = wb - wn;
        double lu = norm(u);
        u = u * (1.0 / lu);
        Vec3 wb_ext = wb + u * 0.030;
        Vec3 wn_in  = wn - u * 0.004;

        cyls[2 * i].a = wb_ext;
        cyls[2 * i].b = wn_in;
        Vec3 d_s = wn_in - wb_ext;
        cyls[2 * i].len = norm(d_s);
        cyls[2 * i].axis = d_s * (1.0 / cyls[2 * i].len);
        cyls[2 * i].radius = R_stem + sp.stem_draft;
        cyls[2 * i].radius_b = std::max(0.005, R_stem - 0.15 * sp.stem_draft);
        cyls[2 * i].mu = sp.mu_stem;
        cyls[2 * i].has_back_lip = false;
        cyls[2 * i].round_end_b = false;

        cyls[2 * i + 1].a = wn;
        cyls[2 * i + 1].b = wt;
        Vec3 d_c = wt - wn;
        cyls[2 * i + 1].len = norm(d_c);
        cyls[2 * i + 1].axis = d_c * (1.0 / cyls[2 * i + 1].len);
        cyls[2 * i + 1].radius = R_cap;
        cyls[2 * i + 1].radius_b = R_cap;
        cyls[2 * i + 1].mu = sp.mu_cap;
        cyls[2 * i + 1].has_back_lip = true;
        cyls[2 * i + 1].round_end_b = true;
    }

    const int NS = sp.use_jaw_rungs ? (7 * N) : (5 * N);
    const int NC = 13;
    std::vector<Vec3> xi(NS * NC, Vec3(0, 0, 0));
    std::vector<bool> active(NS * NC, false);

    auto grip_to_target = [&](double g_raw) {
        return (g_raw - sp.grip_offset_deg) * sp.grip_scale * (M_PI / 180.0);
    };
    double q_grip = std::clamp(grip_to_target(gripper_raw[0]), -0.015, 0.58);
    double dq_grip = 0.0;
    const double I_jaw = 1.2e-4;
    out_qgrip[0] = std::max(0.0, q_grip);

    auto add_spring = [&](int a, int b, double L0, double k, double c) {
        Vec3 d = pos[b] - pos[a];
        double L = norm(d);
        if (L < 1e-12) return;
        Vec3 dir = d * (1.0 / L);
        double vr = dot(vel[b] - vel[a], dir);
        Vec3 f = dir * (k * (L - L0) + c * vr);
        force[a] += f;
        force[b] -= f;
    };

    Vec3 prev_p_fore, prev_p_wrist, prev_p_grip;
    Mat3 prev_R_fore, prev_R_wrist, prev_R_grip;
    compute_robot_frames(&joints_rad[0], prev_p_fore, prev_R_fore, prev_p_wrist, prev_R_wrist, prev_p_grip, prev_R_grip);

    for (int f_idx = 1; f_idx < n_frames; ++f_idx) {
        double dt_frame = t_frames[f_idx] - t_frames[f_idx - 1];
        if (dt_frame <= 0.0) dt_frame = 0.1;
        int n_sub = std::max(1, substeps_per_frame);
        double dt = dt_frame / n_sub;

        const double* q_prev = &joints_rad[(f_idx - 1) * 5];
        const double* q_curr = &joints_rad[f_idx * 5];
        double g_prev = gripper_raw[f_idx - 1];
        double g_curr = gripper_raw[f_idx];

        for (int s = 1; s <= n_sub; ++s) {
            double alpha = double(s) / double(n_sub);
            double q_now[5];
            for (int k = 0; k < 5; ++k) q_now[k] = (1.0 - alpha) * q_prev[k] + alpha * q_curr[k];
            double g_now = (1.0 - alpha) * g_prev + alpha * g_curr;
            double q_grip_tgt = grip_to_target(g_now);

            Vec3 p_fore, p_wrist, p_grip;
            Mat3 R_fore, R_wrist, R_grip;
            compute_robot_frames(q_now, p_fore, R_fore, p_wrist, R_wrist, p_grip, R_grip);

            auto body_omega = [&](const Mat3& R_old, const Mat3& R_new) {
                Mat3 dR = R_new * Mat3{{R_old.m[0], R_old.m[3], R_old.m[6],
                                        R_old.m[1], R_old.m[4], R_old.m[7],
                                        R_old.m[2], R_old.m[5], R_old.m[8]}};
                return Vec3(0.5 * (dR.m[7] - dR.m[5]) / dt,
                            0.5 * (dR.m[2] - dR.m[6]) / dt,
                            0.5 * (dR.m[3] - dR.m[1]) / dt);
            };
            Vec3 v_grip = (p_grip - prev_p_grip) * (1.0 / dt);
            Vec3 w_grip = body_omega(prev_R_grip, R_grip);
            Vec3 v_fore = (p_fore - prev_p_fore) * (1.0 / dt);
            Vec3 w_fore = body_omega(prev_R_fore, R_fore);

            Vec3 p_piv = p_grip + R_grip.mul(Vec3(0.016, -0.0008, sp.z_piv));
            Vec3 axis_mj_w = R_grip.mul(Vec3(0.0, 1.0, 0.0));
            Mat3 R_mj = R_grip * rot_y(q_grip);

            OBB obbs[5];
            Vec3 w_mj = w_grip + axis_mj_w * dq_grip;
            Vec3 v_piv = v_grip + cross(w_grip, p_piv - p_grip);

            // Housing, wrist camera mount, and forearm OBBs
            obbs[2].pos = p_grip + R_grip.mul(Vec3(0.018, 0.0, 0.002));
            obbs[2].R = R_grip;
            obbs[2].half = Vec3(0.019, 0.020, 0.022);
            obbs[2].vel = v_grip + cross(w_grip, obbs[2].pos - p_grip);
            obbs[2].omega = w_grip;
            obbs[2].mu = sp.mu_body;
            obbs[2].is_mov_jaw = false;

            obbs[3].pos = p_grip + R_grip.mul(Vec3(0.029, 0.0, 0.053));
            obbs[3].R = R_grip * rot_y(0.55);
            obbs[3].half = Vec3(0.021, 0.022, 0.009);
            obbs[3].vel = v_grip + cross(w_grip, obbs[3].pos - p_grip);
            obbs[3].omega = w_grip;
            obbs[3].mu = sp.mu_body;
            obbs[3].is_mov_jaw = false;

            obbs[4].pos = p_fore + R_fore.mul(Vec3(0.085, 0.0, 0.003));
            obbs[4].R = R_fore;
            obbs[4].half = Vec3(0.075, 0.022, 0.019);
            obbs[4].vel = v_fore + cross(w_fore, obbs[4].pos - p_fore);
            obbs[4].omega = w_fore;
            obbs[4].mu = sp.mu_body;
            obbs[4].is_mov_jaw = false;

            // 1. Gravity + aerodynamic damping
            for (int i = 0; i < NV; ++i) {
                force[i] = Vec3(0.0, 0.0, -9.81 * m_v) - vel[i] * sp.air_drag;
            }

            // 2. Internal elastic material forces
            for (int i = 0; i < N; ++i) {
                int j = (i + 1) % N;
                int k2 = (i + 2) % N;
                add_spring(i, j, L0_bot[i], sp.k_stretch, sp.c_stretch);
                add_spring(N + i, N + j, L0_top[i], sp.k_stretch, sp.c_stretch);
                add_spring(i, N + i, L0_wid[i], sp.k_width, sp.c_width);
                add_spring(i, N + j, L0_d1[i], sp.k_shear, sp.c_shear);
                add_spring(N + i, j, L0_d2[i], sp.k_shear, sp.c_shear);
                add_spring(i, k2, L0_b_bot[i], sp.k_bend, sp.c_bend);
                add_spring(N + i, N + k2, L0_b_top[i], sp.k_bend, sp.c_bend);
            }

            // 3. Contact & Coulomb friction forces across surface quadrature points
            double tau_contact_jaw = 0.0;
            for (int idx = 0; idx < NS; ++idx) {
                Vec3 p_s, v_s;
                int i0 = -1, i1 = -1, i2 = -1, i3 = -1;
                double w0 = 1.0, w1 = 0.0, w2 = 0.0, w3 = 0.0;
                if (idx < NV) {
                    p_s = pos[idx];
                    v_s = vel[idx];
                    i0 = idx;
                } else if (idx < 3 * N) {
                    int e = idx - NV;
                    i0 = e; i1 = (e + 1) % N;
                    w0 = 0.5; w1 = 0.5;
                    p_s = (pos[i0] + pos[i1]) * 0.5;
                    v_s = (vel[i0] + vel[i1]) * 0.5;
                } else if (idx < 4 * N) {
                    int e = idx - 3 * N;
                    i0 = N + e; i1 = N + ((e + 1) % N);
                    w0 = 0.5; w1 = 0.5;
                    p_s = (pos[i0] + pos[i1]) * 0.5;
                    v_s = (vel[i0] + vel[i1]) * 0.5;
                } else if (idx < 5 * N) {
                    int e = idx - 4 * N;
                    int ej = (e + 1) % N;
                    i0 = e; i1 = ej; i2 = N + e; i3 = N + ej;
                    w0 = 0.25; w1 = 0.25; w2 = 0.25; w3 = 0.25;
                    p_s = (pos[i0] + pos[i1] + pos[i2] + pos[i3]) * 0.25;
                    v_s = (vel[i0] + vel[i1] + vel[i2] + vel[i3]) * 0.25;
                } else if (idx < 6 * N) {
                    int e = idx - 5 * N;
                    i0 = e; i1 = N + e;
                    w0 = 0.67; w1 = 0.33;
                    p_s = pos[i0] * w0 + pos[i1] * w1;
                    v_s = vel[i0] * w0 + vel[i1] * w1;
                } else {
                    int e = idx - 6 * N;
                    i0 = e; i1 = N + e;
                    w0 = 0.33; w1 = 0.67;
                    p_s = pos[i0] * w0 + pos[i1] * w1;
                    v_s = vel[i0] * w0 + vel[i1] * w1;
                }

                Vec3 F_tot(0, 0, 0);
                int base_c = idx * NC;

                if (idx < 5 * N) {
                    // Collider 0: Horizontal table plane
                    {
                        double pen = (sp.z_table + sp.r_thick) - p_s.z;
                        if (pen > 0.0) {
                            Vec3 Fc;
                            bool act = active[base_c + 0];
                            apply_cundall_contact(p_s, v_s, Vec3(0, 0, 0), pen, Vec3(0, 0, 1), sp.mu_table, sp, dt, xi[base_c + 0], act, Fc);
                            active[base_c + 0] = act;
                            F_tot += Fc;
                        } else {
                            active[base_c + 0] = false;
                            xi[base_c + 0] = Vec3(0, 0, 0);
                        }
                    }

                    // Collider 1: Front pegboard wall half-space
                    {
                        double dist_w = dot(p_s - sp.wall_pt, sp.wall_normal);
                        double pen = sp.r_thick - dist_w;
                        if (pen > 0.0) {
                            Vec3 Fc;
                            bool act = active[base_c + 1];
                            apply_cundall_contact(p_s, v_s, Vec3(0, 0, 0), pen, sp.wall_normal, sp.mu_wall, sp, dt, xi[base_c + 1], act, Fc);
                            active[base_c + 1] = act;
                            F_tot += Fc;
                        } else {
                            active[base_c + 1] = false;
                            xi[base_c + 1] = Vec3(0, 0, 0);
                        }
                    }

                    // Colliders 2..7: 3 Pillar stems + 3 Pillar caps
                    for (int ic = 0; ic < 6; ++ic) {
                        double pen; Vec3 n_w;
                        int cid = base_c + 2 + ic;
                        if (sdf_cylinder(p_s, cyls[ic], sp.r_thick, pen, n_w)) {
                            Vec3 Fc;
                            bool act = active[cid];
                            apply_cundall_contact(p_s, v_s, Vec3(0, 0, 0), pen, n_w, cyls[ic].mu, sp, dt, xi[cid], act, Fc);
                            active[cid] = act;
                            F_tot += Fc;
                        } else {
                            active[cid] = false;
                            xi[cid] = Vec3(0, 0, 0);
                        }
                    }
                }

                // Colliders 8..9: Fixed & moving caliper jaws
                for (int ij = 0; ij < 2; ++ij) {
                    double pen; Vec3 n_w; bool inner_pad = false;
                    int cid = base_c + 8 + ij;
                    bool hit = (ij == 0)
                        ? sdf_caliper_jaw(p_s, p_grip, R_grip, false, sp.r_thick, sp.hz_slope, sp.z_piv, pen, n_w, inner_pad)
                        : sdf_caliper_jaw(p_s, p_piv,  R_mj,   true,  sp.r_thick, sp.hz_slope, sp.z_piv, pen, n_w, inner_pad);
                    if (hit) {
                        Vec3 v_surf = (ij == 0)
                            ? (v_grip + cross(w_grip, p_s - p_grip))
                            : (v_piv  + cross(w_mj,   p_s - p_piv));
                        double k_sc = (idx >= 5 * N) ? 0.35 : 1.0;
                        double mu_eff = (inner_pad && idx < 5 * N) ? sp.mu_jaw : sp.mu_body;
                        Vec3 Fc;
                        bool act = active[cid];
                        apply_cundall_contact(p_s, v_s, v_surf, pen, n_w, mu_eff, sp, dt, xi[cid], act, Fc, k_sc);
                        active[cid] = act;
                        F_tot += Fc;
                        if (ij == 1) {
                            Vec3 tau_vec = cross(p_s - p_piv, Fc * -1.0);
                            tau_contact_jaw += dot(tau_vec, axis_mj_w);
                        }
                    } else {
                        active[cid] = false;
                        xi[cid] = Vec3(0, 0, 0);
                    }
                }

                // Colliders 10..12: Gripper housing, camera mount box, forearm OBBs
                for (int ib = 2; ib < 5; ++ib) {
                    double pen; Vec3 n_w;
                    int cid = base_c + 8 + ib;
                    if (sdf_obb(p_s, obbs[ib], sp.r_thick, pen, n_w)) {
                        Vec3 v_surf = obbs[ib].vel + cross(obbs[ib].omega, p_s - obbs[ib].pos);
                        Vec3 Fc;
                        bool act = active[cid];
                        apply_cundall_contact(p_s, v_s, v_surf, pen, n_w, obbs[ib].mu, sp, dt, xi[cid], act, Fc);
                        active[cid] = act;
                        F_tot += Fc;
                    } else {
                        active[cid] = false;
                        xi[cid] = Vec3(0, 0, 0);
                    }
                }

                force[i0] += F_tot * w0;
                if (i1 >= 0) force[i1] += F_tot * w1;
                if (i2 >= 0) {
                    force[i2] += F_tot * w2;
                    force[i3] += F_tot * w3;
                }
            }

            // 4. Symplectic Euler integration for ribbon vertices
            for (int i = 0; i < NV; ++i) {
                vel[i] += force[i] * (inv_m * dt);
                double vm = norm(vel[i]);
                if (vm > 15.0) vel[i] = vel[i] * (15.0 / vm);
                pos[i] += vel[i] * dt;
            }

            // 5. Dynamic 1-DOF torque-limited servo step for moving jaw angle q_grip
            double tau_servo = std::clamp(sp.kp_grip * (q_grip_tgt - q_grip) - sp.kv_grip * dq_grip, -sp.tau_max, sp.tau_max);
            double ddq = (tau_servo + tau_contact_jaw) / I_jaw;
            dq_grip += ddq * dt;
            q_grip += dq_grip * dt;
            if (q_grip < -0.025) { q_grip = -0.025; if (dq_grip < 0.0) dq_grip = 0.0; }
            if (q_grip > 0.58)   { q_grip = 0.58;   if (dq_grip > 0.0) dq_grip = 0.0; }

            prev_p_fore = p_fore; prev_R_fore = R_fore;
            prev_p_wrist = p_wrist; prev_R_wrist = R_wrist;
            prev_p_grip = p_grip; prev_R_grip = R_grip;
        }

        double* dst = &out_verts[f_idx * NV * 3];
        for (int i = 0; i < NV; ++i) {
            dst[3 * i + 0] = pos[i].x;
            dst[3 * i + 1] = pos[i].y;
            dst[3 * i + 2] = pos[i].z;
        }
        out_qgrip[f_idx] = std::max(0.0, q_grip);
    }
}

} // extern "C"
