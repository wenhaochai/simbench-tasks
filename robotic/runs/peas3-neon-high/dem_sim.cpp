// Ultra-fast 3D Discrete Element Method (DEM) granular physics simulator + exact Z-buffer mask renderer
// Pure first-principles physics: gravity, spring-dashpot normal contact,
// semi-implicit Coulomb stick-slip tangential friction, and rolling resistance.

#include <cmath>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <algorithm>

struct Vec3 {
    float x, y, z;
    inline Vec3() : x(0), y(0), z(0) {}
    inline Vec3(float a, float b, float c) : x(a), y(b), z(c) {}
    inline Vec3 operator+(const Vec3& o) const { return Vec3(x+o.x, y+o.y, z+o.z); }
    inline Vec3 operator-(const Vec3& o) const { return Vec3(x-o.x, y-o.y, z-o.z); }
    inline Vec3 operator*(float s) const { return Vec3(x*s, y*s, z*s); }
    inline Vec3& operator+=(const Vec3& o) { x+=o.x; y+=o.y; z+=o.z; return *this; }
    inline Vec3& operator-=(const Vec3& o) { x-=o.x; y-=o.y; z-=o.z; return *this; }
};

inline float dot(const Vec3& a, const Vec3& b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return Vec3(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x);
}
inline float norm2(const Vec3& a) { return a.x*a.x + a.y*a.y + a.z*a.z; }

inline Vec3 closest_point_triangle(const Vec3& p, const Vec3& a, const Vec3& b, const Vec3& c) {
    Vec3 ab = b - a, ac = c - a, ap = p - a;
    float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return a;

    Vec3 bp = p - b;
    float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return b;

    float vc = d1*d4 - d3*d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) return a + ab * (d1 / (d1 - d3));

    Vec3 cp = p - c;
    float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return c;

    float vb = d5*d2 - d1*d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) return a + ac * (d2 / (d2 - d6));

    float va = d3*d6 - d5*d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f)
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));

    float denom = 1.0f / (va + vb + vc);
    return a + ab * (vb * denom) + ac * (vc * denom);
}

struct SimParams {
    double radius;
    double mass;
    double kn;
    double cn;
    double cn_tray;         // separate damping for bouncy plastic tray!
    double mu_pp;
    double mu_roll_pp;
    double mu_scoop;
    double mu_roll_scoop;
    double mu_tray;
    double mu_roll_tray;
    double mu_box;
    double scoop_thick;
    double air_drag;
    double ang_drag;
    double gravity;
    double dt;
    int substeps_per_frame;
    int use_sleep;
    double sleep_disp;
    double wake_v;
    double box[9];          // [xb, xf, yl, yr, zt, zb, tap_x, tap_y, yaw]
    double tray[11];        // [xc, yc, yaw, z_floor, z_rim, lx_b, ly_b, tap_x, tap_y, rc, wall_thick]
    double z_table;
    double scoop_V[15];
};

inline void apply_wall_contact(
    Vec3& v, Vec3& w, const Vec3& n, float pen,
    const Vec3& v_surf, const Vec3& w_surf,
    float radius, float inv_m, float inv_I, float kn, float cn,
    float mu, float mu_r, float dt, float max_damp_coeff
) {
    Vec3 r_vec = n * (-radius);
    Vec3 v_rel = (v + cross(w, r_vec)) - v_surf;
    float vn = dot(v_rel, n);
    float f_damp = -cn * vn;
    float md = max_damp_coeff * std::fabs(vn);
    if (f_damp > md) f_damp = md;
    else if (f_damp < -md) f_damp = -md;
    float fn = kn * pen + f_damp;
    if (fn <= 0.0f) return;

    float jn = fn * dt;
    v += n * (jn * inv_m);

    Vec3 vt = v_rel - n * vn;
    float vt2 = norm2(vt);
    if (vt2 > 1e-14f && mu > 0.0f) {
        float vt_mag = std::sqrt(vt2);
        float m_eff = 1.0f / (inv_m + radius * radius * inv_I);
        float jt = std::min(m_eff * vt_mag, mu * jn);
        Vec3 Jt = vt * (-jt / vt_mag);
        v += Jt * inv_m;
        w += cross(r_vec, Jt) * inv_I;
    }

    if (mu_r > 0.0f) {
        Vec3 w_rel = w - w_surf;
        float w2 = norm2(w_rel);
        if (w2 > 1e-14f) {
            float w_mag = std::sqrt(w2);
            float L = std::min(w_mag / inv_I, mu_r * radius * jn);
            w -= w_rel * (L * inv_I / w_mag);
        }
    }
}

struct BoxGeom {
    float xc, yc, c, s, lx_t, ly_t, zt, zb, H, tx, ty, hx_b, hy_b, wt;
    float nx_slope, ny_slope, ilen_x, ilen_y;
};

struct TrayGeom {
    float xc, yc, c, s, zf, zr, H, lx_b, ly_b, tap_x, tap_y, rc_top, wt;
};

inline void collide_box(
    const Vec3& pos, Vec3& v, Vec3& w, const BoxGeom& B,
    float r, float inv_m, float inv_I, float kn, float cn,
    float mu_box, float mu_roll, float dt, float max_damp_coeff
) {
    if (pos.z > B.zt + r + B.wt) return;
    float dx = pos.x - B.xc, dy = pos.y - B.yc;
    float lx =  B.c*dx + B.s*dy;
    float ly = -B.s*dx + B.c*dy;
    if (std::fabs(lx) > B.lx_t*0.5f + r + B.wt + 0.015f || std::fabs(ly) > B.ly_t*0.5f + r + B.wt + 0.015f)
        return;

    Vec3 z0(0,0,0);
    if (std::fabs(lx) <= B.hx_b + B.wt + r && std::fabs(ly) <= B.hy_b + B.wt + r) {
        float pen = (B.zb + r) - pos.z;
        if (pen > 0.0f && pos.z > B.zb - 0.03f) {
            apply_wall_contact(v, w, Vec3(0,0,1), pen, z0, z0, r, inv_m, inv_I, kn, cn, mu_box, mu_roll, dt, max_damp_coeff);
        }
    }

    if (pos.z >= B.zb - r && pos.z <= B.zt + r) {
        float alpha = std::clamp((pos.z - B.zb) / B.H, 0.0f, 1.0f);
        float hx = B.hx_b + alpha * B.tx;
        float hy = B.hy_b + alpha * B.ty;
        bool inside_x = std::fabs(lx) < hx + B.wt;
        bool inside_y = std::fabs(ly) < hy + B.wt;

        if (inside_y) {
            if (lx > hx - r && lx < hx + B.wt + r) {
                if (pos.z <= B.zt) {
                    if (lx < hx + 0.5f*B.wt) {
                        float pen = lx - (hx - r);
                        if (pen > 0.0f) {
                            float nlx = -B.ilen_x, nlz = B.nx_slope * B.ilen_x;
                            apply_wall_contact(v, w, Vec3(B.c*nlx, B.s*nlx, nlz), pen*B.ilen_x, z0, z0, r, inv_m, inv_I, kn, cn, mu_box, mu_roll, dt, max_damp_coeff);
                        }
                    } else {
                        float pen = (hx + B.wt + r) - lx;
                        if (pen > 0.0f)
                            apply_wall_contact(v, w, Vec3(B.c, B.s, 0.0f), pen, z0, z0, r, inv_m, inv_I, kn, cn, mu_box, mu_roll, dt, max_damp_coeff);
                    }
                } else {
                    float d_x = lx - hx, d_z = pos.z - B.zt;
                    float d = std::sqrt(d_x*d_x + d_z*d_z);
                    if (d < r + 0.5f*B.wt && d > 1e-7f)
                        apply_wall_contact(v, w, Vec3(B.c*(d_x/d), B.s*(d_x/d), d_z/d), r + 0.5f*B.wt - d, z0, z0, r, inv_m, inv_I, kn, cn, mu_box, mu_roll, dt, max_damp_coeff);
                }
            }
            if (lx < -hx + r && lx > -hx - B.wt - r) {
                if (pos.z <= B.zt) {
                    if (lx > -hx - 0.5f*B.wt) {
                        float pen = (-hx + r) - lx;
                        if (pen > 0.0f) {
                            float nlx = B.ilen_x, nlz = B.nx_slope * B.ilen_x;
                            apply_wall_contact(v, w, Vec3(B.c*nlx, B.s*nlx, nlz), pen*B.ilen_x, z0, z0, r, inv_m, inv_I, kn, cn, mu_box, mu_roll, dt, max_damp_coeff);
                        }
                    } else {
                        float pen = lx - (-hx - B.wt - r);
                        if (pen > 0.0f)
                            apply_wall_contact(v, w, Vec3(-B.c, -B.s, 0.0f), pen, z0, z0, r, inv_m, inv_I, kn, cn, mu_box, mu_roll, dt, max_damp_coeff);
                    }
                } else {
                    float d_x = lx + hx, d_z = pos.z - B.zt;
                    float d = std::sqrt(d_x*d_x + d_z*d_z);
                    if (d < r + 0.5f*B.wt && d > 1e-7f)
                        apply_wall_contact(v, w, Vec3(B.c*(d_x/d), B.s*(d_x/d), d_z/d), r + 0.5f*B.wt - d, z0, z0, r, inv_m, inv_I, kn, cn, mu_box, mu_roll, dt, max_damp_coeff);
                }
            }
        }
        if (inside_x) {
            if (ly > hy - r && ly < hy + B.wt + r) {
                if (pos.z <= B.zt) {
                    if (ly < hy + 0.5f*B.wt) {
                        float pen = ly - (hy - r);
                        if (pen > 0.0f) {
                            float nly = -B.ilen_y, nlz = B.ny_slope * B.ilen_y;
                            apply_wall_contact(v, w, Vec3(-B.s*nly, B.c*nly, nlz), pen*B.ilen_y, z0, z0, r, inv_m, inv_I, kn, cn, mu_box, mu_roll, dt, max_damp_coeff);
                        }
                    } else {
                        float pen = (hy + B.wt + r) - ly;
                        if (pen > 0.0f)
                            apply_wall_contact(v, w, Vec3(-B.s, B.c, 0.0f), pen, z0, z0, r, inv_m, inv_I, kn, cn, mu_box, mu_roll, dt, max_damp_coeff);
                    }
                } else {
                    float d_y = ly - hy, d_z = pos.z - B.zt;
                    float d = std::sqrt(d_y*d_y + d_z*d_z);
                    if (d < r + 0.5f*B.wt && d > 1e-7f)
                        apply_wall_contact(v, w, Vec3(-B.s*(d_y/d), B.c*(d_y/d), d_z/d), r + 0.5f*B.wt - d, z0, z0, r, inv_m, inv_I, kn, cn, mu_box, mu_roll, dt, max_damp_coeff);
                }
            }
            if (ly < -hy + r && ly > -hy - B.wt - r) {
                if (pos.z <= B.zt) {
                    if (ly > -hy - 0.5f*B.wt) {
                        float pen = (-hy + r) - ly;
                        if (pen > 0.0f) {
                            float nly = B.ilen_y, nlz = B.ny_slope * B.ilen_y;
                            apply_wall_contact(v, w, Vec3(-B.s*nly, B.c*nly, nlz), pen*B.ilen_y, z0, z0, r, inv_m, inv_I, kn, cn, mu_box, mu_roll, dt, max_damp_coeff);
                        }
                    } else {
                        float pen = ly - (-hy - B.wt - r);
                        if (pen > 0.0f)
                            apply_wall_contact(v, w, Vec3(B.s, -B.c, 0.0f), pen, z0, z0, r, inv_m, inv_I, kn, cn, mu_box, mu_roll, dt, max_damp_coeff);
                    }
                } else {
                    float d_y = ly + hy, d_z = pos.z - B.zt;
                    float d = std::sqrt(d_y*d_y + d_z*d_z);
                    if (d < r + 0.5f*B.wt && d > 1e-7f)
                        apply_wall_contact(v, w, Vec3(-B.s*(d_y/d), B.c*(d_y/d), d_z/d), r + 0.5f*B.wt - d, z0, z0, r, inv_m, inv_I, kn, cn, mu_box, mu_roll, dt, max_damp_coeff);
                }
            }
        }
    }
}

inline void collide_tray(
    const Vec3& pos, Vec3& v, Vec3& w, const TrayGeom& T,
    float r, float inv_m, float inv_I, float kn, float cn,
    float mu_tray, float mu_roll, float dt, float max_damp_coeff
) {
    if (pos.z > T.zr + r + T.wt || pos.z < T.zf - T.wt - r) return;
    float dx = pos.x - T.xc, dy = pos.y - T.yc;
    float lx =  T.c*dx + T.s*dy;
    float ly = -T.s*dx + T.c*dy;
    if (std::fabs(lx) > 0.5f*T.lx_b + T.tap_x + T.wt + r + 0.01f ||
        std::fabs(ly) > 0.5f*T.ly_b + T.tap_y + T.wt + r + 0.01f)
        return;

    Vec3 z0(0,0,0);
    float alpha = std::clamp((pos.z - T.zf) / T.H, 0.0f, 1.0f);
    float hx = 0.5f*T.lx_b + alpha * T.tap_x;
    float hy = 0.5f*T.ly_b + alpha * T.tap_y;
    float rc = T.rc_top * (0.8f + 0.2f * alpha);

    float ax = std::fabs(lx) - (hx - rc);
    float ay = std::fabs(ly) - (hy - rc);
    float sd, gx = 0.0f, gy = 0.0f;
    if (ax > 0.0f && ay > 0.0f) {
        float d = std::sqrt(ax*ax + ay*ay);
        sd = d - rc;
        float inv_d = (d > 1e-8f) ? (1.0f / d) : 0.0f;
        gx = (lx >= 0 ? 1.0f : -1.0f) * ax * inv_d;
        gy = (ly >= 0 ? 1.0f : -1.0f) * ay * inv_d;
    } else if (ax >= ay) {
        sd = ax - rc;
        gx = (lx >= 0 ? 1.0f : -1.0f);
    } else {
        sd = ay - rc;
        gy = (ly >= 0 ? 1.0f : -1.0f);
    }

    if (sd <= T.wt + r && pos.z >= T.zf - T.wt - r && pos.z <= T.zf + r) {
        if (pos.z >= T.zf - 0.5f*T.wt) {
            float pen = (T.zf + r) - pos.z;
            if (pen > 0.0f)
                apply_wall_contact(v, w, Vec3(0,0,1), pen, z0, z0, r, inv_m, inv_I, kn, cn, mu_tray, mu_roll, dt, max_damp_coeff);
        } else {
            float pen = pos.z - (T.zf - T.wt - r);
            if (pen > 0.0f)
                apply_wall_contact(v, w, Vec3(0,0,-1), pen, z0, z0, r, inv_m, inv_I, kn, cn, mu_tray, mu_roll, dt, max_damp_coeff);
        }
    }

    if (pos.z >= T.zf && pos.z <= T.zr) {
        if (sd > -r && sd < T.wt + r) {
            float slope = (std::fabs(gx) * T.tap_x + std::fabs(gy) * T.tap_y) / T.H;
            if (sd < 0.5f*T.wt) {
                float ilen = 1.0f / std::sqrt(1.0f + slope*slope);
                float pen = (sd + r) * ilen;
                if (pen > 0.0f) {
                    float nlx = -gx * ilen, nly = -gy * ilen, nlz = slope * ilen;
                    apply_wall_contact(v, w, Vec3(T.c*nlx - T.s*nly, T.s*nlx + T.c*nly, nlz), pen, z0, z0, r, inv_m, inv_I, kn, cn, mu_tray, mu_roll, dt, max_damp_coeff);
                }
            } else {
                float pen = (T.wt + r) - sd;
                if (pen > 0.0f)
                    apply_wall_contact(v, w, Vec3(T.c*gx - T.s*gy, T.s*gx + T.c*gy, 0.0f), pen, z0, z0, r, inv_m, inv_I, kn, cn, mu_tray, mu_roll, dt, max_damp_coeff);
            }
        }
    } else if (pos.z > T.zr && pos.z <= T.zr + r + 0.5f*T.wt) {
        float d_sd = sd - 0.5f*T.wt;
        float d_z = pos.z - T.zr;
        float d = std::sqrt(d_sd*d_sd + d_z*d_z);
        float rad_rim = r + 0.5f*T.wt;
        if (d < rad_rim && d > 1e-7f) {
            float ng = d_sd / d, nz = d_z / d;
            float nlx = gx * ng, nly = gy * ng;
            apply_wall_contact(v, w, Vec3(T.c*nlx - T.s*nly, T.s*nlx + T.c*nly, nz), rad_rim - d, z0, z0, r, inv_m, inv_I, kn, cn, mu_tray, mu_roll, dt, max_damp_coeff);
        }
    }
}

inline bool is_in_tray(const Vec3& pos, const TrayGeom& T) {
    if (pos.z < T.zf - 0.005f || pos.z > T.zr + 0.002f) return false;
    float dx = pos.x - T.xc, dy = pos.y - T.yc;
    float lx =  T.c*dx + T.s*dy;
    float ly = -T.s*dx + T.c*dy;
    float alpha = std::clamp((pos.z - T.zf) / T.H, 0.0f, 1.0f);
    float hx = 0.5f*T.lx_b + alpha * T.tap_x + 0.002f;
    float hy = 0.5f*T.ly_b + alpha * T.tap_y + 0.002f;
    float rc = T.rc_top * (0.8f + 0.2f * alpha);
    float ax = std::fabs(lx) - (hx - rc);
    float ay = std::fabs(ly) - (hy - rc);
    float sd = (ax > 0 && ay > 0) ? (std::sqrt(ax*ax + ay*ay) - rc) : (std::max(ax, ay) - rc);
    return sd <= 0.0f;
}

// Rasterize a 3D triangle (in camera coordinates) into z-buffer + label buffer
inline void raster_tri(
    const Vec3& p0, const Vec3& p1, const Vec3& p2,
    float f, float cx, float cy, int W, int H,
    float* zbuf, uint8_t* lbuf, uint8_t label
) {
    if (p0.z < 0.05f || p1.z < 0.05f || p2.z < 0.05f) return;
    float u0 = f * p0.x / p0.z + cx, v0 = f * p0.y / p0.z + cy;
    float u1 = f * p1.x / p1.z + cx, v1 = f * p1.y / p1.z + cy;
    float u2 = f * p2.x / p2.z + cx, v2 = f * p2.y / p2.z + cy;
    float iz0 = 1.0f / p0.z, iz1 = 1.0f / p1.z, iz2 = 1.0f / p2.z;

    int xmin = std::max(0, (int)std::floor(std::min({u0, u1, u2})));
    int xmax = std::min(W - 1, (int)std::ceil(std::max({u0, u1, u2})));
    int ymin = std::max(0, (int)std::floor(std::min({v0, v1, v2})));
    int ymax = std::min(H - 1, (int)std::ceil(std::max({v0, v1, v2})));
    if (xmin > xmax || ymin > ymax) return;

    float det = (v1 - v2) * (u0 - u2) + (u2 - u1) * (v0 - v2);
    if (std::fabs(det) < 1e-5f) return;
    float inv_det = 1.0f / det;

    for (int y = ymin; y <= ymax; ++y) {
        float py = (float)y;
        int row = y * W;
        for (int x = xmin; x <= xmax; ++x) {
            float px = (float)x;
            float l0 = ((v1 - v2) * (px - u2) + (u2 - u1) * (py - v2)) * inv_det;
            float l1 = ((v2 - v0) * (px - u2) + (u0 - u2) * (py - v2)) * inv_det;
            float l2 = 1.0f - l0 - l1;
            if (l0 >= -1e-4f && l1 >= -1e-4f && l2 >= -1e-4f) {
                float iz = l0 * iz0 + l1 * iz1 + l2 * iz2;
                if (iz > 1e-5f) {
                    float z = 1.0f / iz;
                    int idx = row + x;
                    if (z < zbuf[idx]) {
                        zbuf[idx] = z;
                        lbuf[idx] = label;
                    }
                }
            }
        }
    }
}

extern "C" {

void run_dem_sim(
    const SimParams* params_ptr,
    int n_frames,
    int n_particles,
    int n_settle_steps,
    const double* hand_pos,
    const double* hand_rot,
    const double* init_pos,
    float* out_pos,
    double* out_grams
) {
    const SimParams P = *params_ptr;
    const float r = (float)P.radius;
    const float diam = 2.0f * r;
    const float diam2 = diam * diam;
    const float mass = (float)P.mass;
    const float inv_m = 1.0f / mass;
    const float I = 0.4f * mass * r * r;
    const float inv_I = 1.0f / I;
    const float dt = (float)P.dt;
    const float kn = (float)P.kn;
    const float cn = (float)P.cn;
    const float cn_tray = (float)P.cn_tray;
    const float mu_pp = (float)P.mu_pp;
    const float mu_roll_pp = (float)P.mu_roll_pp;
    const float mu_scoop = (float)P.mu_scoop;
    const float mu_roll_scoop = (float)P.mu_roll_scoop;
    const float mu_tray = (float)P.mu_tray;
    const float mu_roll_tray = (float)P.mu_roll_tray;
    const float mu_box = (float)P.mu_box;
    const float scoop_r = r + (float)P.scoop_thick;
    const float scoop_r2 = scoop_r * scoop_r;
    const float z_table = (float)P.z_table;
    const float gravity = (float)P.gravity;
    const float damp_v = std::max(0.0f, 1.0f - (float)P.air_drag * dt);
    const float damp_w = std::max(0.0f, 1.0f - (float)P.ang_drag * dt);
    const float max_damp_coeff = 0.055f / (inv_m * dt);
    const float sleep_disp2 = (float)(P.sleep_disp * P.sleep_disp);
    const float wake_v2 = (float)(P.wake_v * P.wake_v);

    BoxGeom B;
    B.xc = 0.5f * (float)(P.box[0] + P.box[1]);
    B.yc = 0.5f * (float)(P.box[2] + P.box[3]);
    B.c = std::cos((float)P.box[8]); B.s = std::sin((float)P.box[8]);
    B.lx_t = (float)(P.box[1] - P.box[0]);
    B.ly_t = (float)(P.box[3] - P.box[2]);
    B.zt = (float)P.box[4]; B.zb = (float)P.box[5];
    B.H = std::max(B.zt - B.zb, 0.01f);
    B.tx = (float)P.box[6]; B.ty = (float)P.box[7];
    B.hx_b = B.lx_t * 0.5f - B.tx;
    B.hy_b = B.ly_t * 0.5f - B.ty;
    B.wt = 0.004f;
    B.nx_slope = B.tx / B.H; B.ny_slope = B.ty / B.H;
    B.ilen_x = 1.0f / std::sqrt(1.0f + B.nx_slope*B.nx_slope);
    B.ilen_y = 1.0f / std::sqrt(1.0f + B.ny_slope*B.ny_slope);

    TrayGeom T;
    T.xc = (float)P.tray[0]; T.yc = (float)P.tray[1];
    T.c = std::cos((float)P.tray[2]); T.s = std::sin((float)P.tray[2]);
    T.zf = (float)P.tray[3]; T.zr = (float)P.tray[4];
    T.H = std::max(T.zr - T.zf, 0.01f);
    T.lx_b = (float)P.tray[5]; T.ly_b = (float)P.tray[6];
    T.tap_x = (float)P.tray[7]; T.tap_y = (float)P.tray[8];
    T.rc_top = (float)P.tray[9]; T.wt = (float)P.tray[10];

    std::vector<Vec3> pos(n_particles), vel(n_particles), ang(n_particles), anchor(n_particles);
    std::vector<Vec3> pos_tmp(n_particles), vel_tmp(n_particles), ang_tmp(n_particles), anchor_tmp(n_particles);
    std::vector<uint8_t> asleep(n_particles, 0), asleep_tmp(n_particles, 0);
    std::vector<int> still_cnt(n_particles, 0), still_tmp(n_particles, 0);
    std::vector<int> orig_id(n_particles), orig_tmp(n_particles);
    std::vector<int> awake_list;
    awake_list.reserve(n_particles);

    for (int i = 0; i < n_particles; ++i) {
        pos[i] = Vec3((float)init_pos[3*i], (float)init_pos[3*i+1], (float)init_pos[3*i+2]);
        anchor[i] = pos[i];
        orig_id[i] = i;
    }

    const float cell = 2.05f * r;
    const float inv_cell = 1.0f / cell;
    const float gx0 = 0.10f, gy0 = -0.20f, gz0 = -0.09f;
    const int NX = (int)std::ceil(0.54f / cell) + 2;
    const int NY = (int)std::ceil(0.60f / cell) + 2;
    const int NZ = (int)std::ceil(0.45f / cell) + 2;
    const int NYZ = NY * NZ;
    const int NCELLS = NX * NYZ;

    std::vector<int> cell_cnt(NCELLS, 0), cell_start(NCELLS, 0), cell_end(NCELLS, 0);
    std::vector<int> p_cell(n_particles, 0);
    std::vector<uint8_t> p_ix(n_particles, 0), p_iy(n_particles, 0), p_iz(n_particles, 0);
    std::vector<int> touched_cells;
    touched_cells.reserve(n_particles);

    auto sort_into_grid = [&]() {
        for (int c : touched_cells) {
            cell_cnt[c] = 0; cell_start[c] = 0; cell_end[c] = 0;
        }
        touched_cells.clear();
        for (int i = 0; i < n_particles; ++i) {
            int ix = std::clamp((int)((pos[i].x - gx0) * inv_cell), 0, NX - 1);
            int iy = std::clamp((int)((pos[i].y - gy0) * inv_cell), 0, NY - 1);
            int iz = std::clamp((int)((pos[i].z - gz0) * inv_cell), 0, NZ - 1);
            int c = ix * NYZ + iy * NZ + iz;
            p_cell[i] = c;
            if (cell_cnt[c] == 0) touched_cells.push_back(c);
            cell_cnt[c]++;
        }
        int off = 0;
        for (int c : touched_cells) {
            cell_start[c] = off;
            cell_end[c] = off;
            off += cell_cnt[c];
        }
        for (int i = 0; i < n_particles; ++i) {
            int c = p_cell[i];
            int dst = cell_end[c]++;
            pos_tmp[dst] = pos[i];
            vel_tmp[dst] = vel[i];
            ang_tmp[dst] = ang[i];
            anchor_tmp[dst] = anchor[i];
            asleep_tmp[dst] = asleep[i];
            still_tmp[dst] = still_cnt[i];
            orig_tmp[dst] = orig_id[i];
        }
        pos.swap(pos_tmp); vel.swap(vel_tmp); ang.swap(ang_tmp);
        anchor.swap(anchor_tmp); asleep.swap(asleep_tmp);
        still_cnt.swap(still_tmp); orig_id.swap(orig_tmp);
        for (int c : touched_cells) {
            int ix = c / NYZ;
            int rem = c - ix * NYZ;
            int iy = rem / NZ;
            int iz = rem - iy * NZ;
            for (int i = cell_start[c]; i < cell_end[c]; ++i) {
                p_ix[i] = (uint8_t)ix; p_iy[i] = (uint8_t)iy; p_iz[i] = (uint8_t)iz;
            }
        }
    };

    const int SFACES[4][3] = {{0,1,4}, {0,2,4}, {1,3,4}, {2,3,4}};
    Vec3 scoop_local[5];
    for (int k = 0; k < 5; ++k)
        scoop_local[k] = Vec3((float)P.scoop_V[3*k], (float)P.scoop_V[3*k+1], (float)P.scoop_V[3*k+2]);

    int sort_counter = 0;
    long long total_awake_steps = 0, total_substeps = 0;

    auto step_physics = [&](const Vec3& hp, const float R[9], const Vec3& hv, const Vec3& hw, bool enable_scoop) {
        total_substeps++;
        Vec3 sv[5];
        Vec3 smin(1e9f, 1e9f, 1e9f), smax(-1e9f, -1e9f, -1e9f);
        if (enable_scoop) {
            for (int k = 0; k < 5; ++k) {
                const Vec3& v = scoop_local[k];
                sv[k] = Vec3(
                    hp.x + R[0]*v.x + R[1]*v.y + R[2]*v.z,
                    hp.y + R[3]*v.x + R[4]*v.y + R[5]*v.z,
                    hp.z + R[6]*v.x + R[7]*v.y + R[8]*v.z
                );
                smin.x = std::min(smin.x, sv[k].x); smax.x = std::max(smax.x, sv[k].x);
                smin.y = std::min(smin.y, sv[k].y); smax.y = std::max(smax.y, sv[k].y);
                smin.z = std::min(smin.z, sv[k].z); smax.z = std::max(smax.z, sv[k].z);
            }
            float pad = scoop_r + 0.015f;
            smin.x -= pad; smin.y -= pad; smin.z -= pad;
            smax.x += pad; smax.y += pad; smax.z += pad;
        }

        if ((sort_counter++ & 3) == 0) sort_into_grid();

        if (enable_scoop) {
            int ix0 = std::clamp((int)((smin.x - gx0) * inv_cell), 0, NX - 1);
            int ix1 = std::clamp((int)((smax.x - gx0) * inv_cell), 0, NX - 1);
            int iy0 = std::clamp((int)((smin.y - gy0) * inv_cell), 0, NY - 1);
            int iy1 = std::clamp((int)((smax.y - gy0) * inv_cell), 0, NY - 1);
            int iz0 = std::clamp((int)((smin.z - gz0) * inv_cell), 0, NZ - 1);
            int iz1 = std::clamp((int)((smax.z - gz0) * inv_cell), 0, NZ - 1);
            for (int ix = ix0; ix <= ix1; ++ix) {
                int bx = ix * NYZ;
                for (int iy = iy0; iy <= iy1; ++iy) {
                    int bxy = bx + iy * NZ;
                    for (int iz = iz0; iz <= iz1; ++iz) {
                        int cs = cell_start[bxy + iz], ce = cell_end[bxy + iz];
                        for (int i = cs; i < ce; ++i) {
                            if (asleep[i]) {
                                asleep[i] = 0; still_cnt[i] = 0; anchor[i] = pos[i];
                            }
                        }
                    }
                }
            }
        }

        awake_list.clear();
        for (int i = 0; i < n_particles; ++i) {
            if (!asleep[i]) {
                awake_list.push_back(i);
                vel[i].z -= gravity * dt;
                vel[i] = vel[i] * damp_v;
                ang[i] = ang[i] * damp_w;
            }
        }
        total_awake_steps += (long long)awake_list.size();

        const float pair_denom_both = 1.0f / (2.0f * (inv_m + r*r*inv_I));
        const float pair_denom_one  = 1.0f / (inv_m + r*r*inv_I);
        const float w_denom_both    = 1.0f / (2.0f * inv_I);
        const float w_denom_one     = 1.0f / inv_I;

        for (int idx = 0; idx < (int)awake_list.size(); ++idx) {
            int i = awake_list[idx];
            int ix = p_ix[i], iy = p_iy[i], iz = p_iz[i];
            Vec3 pi = pos[i], vi = vel[i], wi = ang[i];
            bool fast_i = (norm2(vi) > wake_v2) && (norm2(pi - anchor[i]) > sleep_disp2 * 0.25f);

            int x0 = (ix > 0) ? ix - 1 : 0, x1 = (ix + 1 < NX) ? ix + 1 : NX - 1;
            int y0 = (iy > 0) ? iy - 1 : 0, y1 = (iy + 1 < NY) ? iy + 1 : NY - 1;
            int z0 = (iz > 0) ? iz - 1 : 0, z1 = (iz + 1 < NZ) ? iz + 1 : NZ - 1;

            for (int nx = x0; nx <= x1; ++nx) {
                int bx = nx * NYZ;
                for (int ny = y0; ny <= y1; ++ny) {
                    int bxy = bx + ny * NZ;
                    for (int nz = z0; nz <= z1; ++nz) {
                        int cs = cell_start[bxy + nz], ce = cell_end[bxy + nz];
                        for (int j = cs; j < ce; ++j) {
                            uint8_t sj = asleep[j];
                            if (!sj && j <= i) continue;
                            Vec3 dp = pi - pos[j];
                            float d2 = norm2(dp);
                            if (d2 >= diam2 || d2 < 1e-12f) continue;

                            float d = std::sqrt(d2);
                            float pen = diam - d;
                            Vec3 n = dp * (1.0f / d);

                            if (sj && fast_i) {
                                asleep[j] = 0; still_cnt[j] = 0; anchor[j] = pos[j]; sj = 0;
                            }

                            Vec3 ri = n * (-r), rj = n * ( r);
                            Vec3 v_rel = (vi + cross(wi, ri)) - (vel[j] + cross(ang[j], rj));
                            float vn = dot(v_rel, n);
                            float f_damp = -cn * vn;
                            float md = max_damp_coeff * std::fabs(vn);
                            if (f_damp > md) f_damp = md;
                            else if (f_damp < -md) f_damp = -md;
                            float fn = kn * pen + f_damp;
                            if (fn <= 0.0f) continue;

                            float jn = fn * dt;
                            Vec3 Jn = n * (jn * inv_m);
                            vi += Jn;
                            if (!sj) vel[j] -= Jn;

                            Vec3 vt = v_rel - n * vn;
                            float vt2 = norm2(vt);
                            if (vt2 > 1e-14f && mu_pp > 0.0f) {
                                float vt_mag = std::sqrt(vt2);
                                float jt = std::min(vt_mag * (sj ? pair_denom_one : pair_denom_both), mu_pp * jn);
                                Vec3 Jt = vt * (-jt / vt_mag);
                                vi += Jt * inv_m;
                                wi += cross(ri, Jt) * inv_I;
                                if (!sj) {
                                    vel[j] -= Jt * inv_m;
                                    ang[j] -= cross(rj, Jt) * inv_I;
                                }
                            }

                            if (mu_roll_pp > 0.0f) {
                                Vec3 w_rel = wi - ang[j];
                                float w2 = norm2(w_rel);
                                if (w2 > 1e-14f) {
                                    float w_mag = std::sqrt(w2);
                                    float L = std::min(w_mag * (sj ? w_denom_one : w_denom_both), mu_roll_pp * r * jn);
                                    Vec3 dL = w_rel * (L * inv_I / w_mag);
                                    wi -= dL;
                                    if (!sj) ang[j] += dL;
                                }
                            }
                        }
                    }
                }
            }
            vel[i] = vi;
            ang[i] = wi;
        }

        for (int idx = 0; idx < (int)awake_list.size(); ++idx) {
            int i = awake_list[idx];
            bool near_scoop = enable_scoop &&
                pos[i].x >= smin.x && pos[i].x <= smax.x &&
                pos[i].y >= smin.y && pos[i].y <= smax.y &&
                pos[i].z >= smin.z && pos[i].z <= smax.z;

            if (near_scoop) {
                for (int f = 0; f < 4; ++f) {
                    Vec3 cp = closest_point_triangle(pos[i], sv[SFACES[f][0]], sv[SFACES[f][1]], sv[SFACES[f][2]]);
                    Vec3 dp = pos[i] - cp;
                    float d2 = norm2(dp);
                    if (d2 < scoop_r2 && d2 > 1e-12f) {
                        float d = std::sqrt(d2);
                        Vec3 n = dp * (1.0f / d);
                        float pen = scoop_r - d;
                        Vec3 v_surf = hv + cross(hw, cp - hp);
                        apply_wall_contact(vel[i], ang[i], n, pen, v_surf, hw,
                                           r, inv_m, inv_I, kn * 1.3f, cn * 1.2f, mu_scoop, mu_roll_scoop, dt, max_damp_coeff);
                    }
                }
            }

            collide_box(pos[i], vel[i], ang[i], B, r, inv_m, inv_I, kn * 1.1f, cn * 1.1f, mu_box, mu_roll_pp, dt, max_damp_coeff);
            collide_tray(pos[i], vel[i], ang[i], T, r, inv_m, inv_I, kn * 1.1f, cn_tray, mu_tray, mu_roll_tray, dt, max_damp_coeff);

            if (pos[i].z < z_table + r) {
                float pen = (z_table + r) - pos[i].z;
                apply_wall_contact(vel[i], ang[i], Vec3(0,0,1), pen, Vec3(0,0,0), Vec3(0,0,0),
                                   r, inv_m, inv_I, kn * 1.1f, cn_tray, mu_tray, mu_roll_tray, dt, max_damp_coeff);
            }

            pos[i] += vel[i] * dt;

            if (P.use_sleep) {
                if (!near_scoop && norm2(pos[i] - anchor[i]) < sleep_disp2) {
                    if (++still_cnt[i] >= 50) {
                        asleep[i] = 1;
                        vel[i] = Vec3(0,0,0);
                        ang[i] = Vec3(0,0,0);
                    }
                } else {
                    anchor[i] = pos[i];
                    still_cnt[i] = 0;
                }
            }
        }
    };

    float I9[9] = {1,0,0, 0,1,0, 0,0,1};
    for (int s = 0; s < n_settle_steps; ++s) {
        step_physics(Vec3(0,0,1), I9, Vec3(0,0,0), Vec3(0,0,0), false);
    }
    for (int i = 0; i < n_particles; ++i) {
        vel[i] = Vec3(0,0,0); ang[i] = Vec3(0,0,0);
        anchor[i] = pos[i]; asleep[i] = P.use_sleep ? 1 : 0; still_cnt[i] = 0;
    }
    sort_into_grid();
    total_awake_steps = 0; total_substeps = 0;

    auto record_frame = [&](int fr) {
        float* dst = out_pos + (size_t)fr * n_particles * 3;
        int cnt_tray = 0;
        for (int i = 0; i < n_particles; ++i) {
            int oi = orig_id[i];
            dst[3*oi  ] = pos[i].x;
            dst[3*oi+1] = pos[i].y;
            dst[3*oi+2] = pos[i].z;
            if (is_in_tray(pos[i], T)) cnt_tray++;
        }
        out_grams[fr] = cnt_tray * P.mass * 1000.0;
    };

    record_frame(0);

    const int sub = P.substeps_per_frame;
    const double frame_dt = sub * P.dt;
    for (int fr = 0; fr < n_frames - 1; ++fr) {
        double p0x = hand_pos[3*fr], p0y = hand_pos[3*fr+1], p0z = hand_pos[3*fr+2];
        double p1x = hand_pos[3*(fr+1)], p1y = hand_pos[3*(fr+1)+1], p1z = hand_pos[3*(fr+1)+2];
        Vec3 hv((float)((p1x-p0x)/frame_dt), (float)((p1y-p0y)/frame_dt), (float)((p1z-p0z)/frame_dt));

        const double* R0 = hand_rot + 9*fr;
        const double* R1 = hand_rot + 9*(fr+1);

        double Rrel[9];
        for (int r0 = 0; r0 < 3; ++r0)
            for (int c0 = 0; c0 < 3; ++c0)
                Rrel[3*r0+c0] = R1[3*r0+0]*R0[3*c0+0] + R1[3*r0+1]*R0[3*c0+1] + R1[3*r0+2]*R0[3*c0+2];

        double tr = std::clamp((Rrel[0] + Rrel[4] + Rrel[8] - 1.0) * 0.5, -1.0, 1.0);
        double ang_rel = std::acos(tr);
        double ax = 0, ay = 0, az = 1;
        if (ang_rel > 1e-7) {
            double s = 1.0 / (2.0 * std::sin(ang_rel));
            ax = (Rrel[7]-Rrel[5])*s; ay = (Rrel[2]-Rrel[6])*s; az = (Rrel[3]-Rrel[1])*s;
            double al = std::sqrt(ax*ax + ay*ay + az*az);
            if (al > 1e-12) { ax /= al; ay /= al; az /= al; }
        }
        Vec3 hw((float)(ax * ang_rel / frame_dt), (float)(ay * ang_rel / frame_dt), (float)(az * ang_rel / frame_dt));

        for (int k = 1; k <= sub; ++k) {
            double alpha = (double)k / sub;
            Vec3 hp((float)(p0x + (p1x-p0x)*alpha), (float)(p0y + (p1y-p0y)*alpha), (float)(p0z + (p1z-p0z)*alpha));
            double th = ang_rel * alpha;
            double ct = std::cos(th), st = std::sin(th), omc = 1.0 - ct;
            double dR[9] = {
                ct + ax*ax*omc,    ax*ay*omc - az*st, ax*az*omc + ay*st,
                ay*ax*omc + az*st, ct + ay*ay*omc,    ay*az*omc - ax*st,
                az*ax*omc - ay*st, az*ay*omc + ax*st, ct + az*az*omc
            };
            float Rcur[9];
            for (int r0 = 0; r0 < 3; ++r0)
                for (int c0 = 0; c0 < 3; ++c0)
                    Rcur[3*r0+c0] = (float)(dR[3*r0+0]*R0[0+c0] + dR[3*r0+1]*R0[3+c0] + dR[3*r0+2]*R0[6+c0]);
            step_physics(hp, Rcur, hv, hw, true);
        }
        record_frame(fr + 1);
    }
}

// Ultra-fast exact Z-buffer mask renderer for all frames:
// Renders static occluder triangles (red tray walls + white box walls), dynamic scoop triangles (4 faces),
// and all simulated 3D pea spheres with exact spherical front-surface depth!
// Output: out_masks (n_frames, H, W) uint8 (0 or 1), masked by region_mask (H, W).
void render_masks_c(
    int n_frames, int n_particles, int H, int W,
    float f, float cx, float cy,
    const float* R_c, const float* t_c,
    float r_vis,
    const float* scoop_V,       // (5, 3) local scoop vertices
    const double* hand_pos,     // (n_frames, 3)
    const double* hand_rot,     // (n_frames, 9)
    const float* occ_tris,      // (n_occ_tris, 9) static world triangles (tray walls + box walls)
    int n_occ_tris,
    const float* all_pos,       // (n_frames, n_particles, 3)
    const uint8_t* region_mask, // (H, W)
    uint8_t* out_masks          // (n_frames, H, W)
) {
    auto w2c = [&](const Vec3& pw) -> Vec3 {
        return Vec3(
            R_c[0]*pw.x + R_c[1]*pw.y + R_c[2]*pw.z + t_c[0],
            R_c[3]*pw.x + R_c[4]*pw.y + R_c[5]*pw.z + t_c[1],
            R_c[6]*pw.x + R_c[7]*pw.y + R_c[8]*pw.z + t_c[2]
        );
    };

    const int HW = H * W;
    std::vector<float> base_zbuf(HW, 1e9f);
    std::vector<uint8_t> base_lbuf(HW, 0);

    // Pre-rasterize static occluder triangles (tray walls + box walls) ONCE!
    for (int t = 0; t < n_occ_tris; ++t) {
        const float* p = occ_tris + 9 * t;
        Vec3 c0 = w2c(Vec3(p[0], p[1], p[2]));
        Vec3 c1 = w2c(Vec3(p[3], p[4], p[5]));
        Vec3 c2 = w2c(Vec3(p[6], p[7], p[8]));
        raster_tri(c0, c1, c2, f, cx, cy, W, H, base_zbuf.data(), base_lbuf.data(), 2);
    }

    std::vector<float> zbuf(HW);
    std::vector<uint8_t> lbuf(HW);
    const int SFACES[4][3] = {{0,1,4}, {0,2,4}, {1,3,4}, {2,3,4}};

    for (int fr = 0; fr < n_frames; ++fr) {
        std::memcpy(zbuf.data(), base_zbuf.data(), HW * sizeof(float));
        std::memcpy(lbuf.data(), base_lbuf.data(), HW * sizeof(uint8_t));

        // 1. Rasterize the 4 dynamic scoop triangles (expanded slightly by 2.5mm to match physical wall thickness)
        float hp[3] = {(float)hand_pos[3*fr], (float)hand_pos[3*fr+1], (float)hand_pos[3*fr+2]};
        const double* Rh = hand_rot + 9*fr;
        Vec3 sc_raw[5], sc_cen(0,0,0);
        for (int k = 0; k < 5; ++k) {
            float vx = scoop_V[3*k], vy = scoop_V[3*k+1], vz = scoop_V[3*k+2];
            sc_raw[k] = Vec3(
                hp[0] + (float)(Rh[0]*vx + Rh[1]*vy + Rh[2]*vz),
                hp[1] + (float)(Rh[3]*vx + Rh[4]*vy + Rh[5]*vz),
                hp[2] + (float)(Rh[6]*vx + Rh[7]*vy + Rh[8]*vz)
            );
            sc_cen += sc_raw[k];
        }
        sc_cen = sc_cen * 0.2f;
        Vec3 sc[5];
        for (int k = 0; k < 5; ++k) {
            Vec3 d = sc_raw[k] - sc_cen;
            float dl = std::sqrt(norm2(d));
            Vec3 pw = sc_raw[k] + (dl > 1e-6f ? d * (0.0028f / dl) : Vec3(0,0,0));
            sc[k] = w2c(pw);
        }
        for (int sf = 0; sf < 4; ++sf) {
            raster_tri(sc[SFACES[sf][0]], sc[SFACES[sf][1]], sc[SFACES[sf][2]],
                       f, cx, cy, W, H, zbuf.data(), lbuf.data(), 2);
        }

        // 2. Rasterize all 3D pea spheres with exact spherical front-surface z!
        const float* pts = all_pos + (size_t)fr * n_particles * 3;
        for (int i = 0; i < n_particles; ++i) {
            Vec3 pc = w2c(Vec3(pts[3*i], pts[3*i+1], pts[3*i+2]));
            if (pc.z < 0.1f) continue;
            float u = f * pc.x / pc.z + cx;
            float v = f * pc.y / pc.z + cy;
            float rad_px = f * r_vis / pc.z;
            int u0 = std::max(0, (int)std::floor(u - rad_px));
            int u1 = std::min(W - 1, (int)std::ceil(u + rad_px));
            int v0 = std::max(0, (int)std::floor(v - rad_px));
            int v1 = std::min(H - 1, (int)std::ceil(v + rad_px));
            if (u0 > u1 || v0 > v1) continue;
            float r2_px = rad_px * rad_px;
            float inv_r2 = 1.0f / std::max(r2_px, 1e-4f);
            for (int py = v0; py <= v1; ++py) {
                float dy = (float)py - v;
                float dy2 = dy * dy;
                int row = py * W;
                for (int px = u0; px <= u1; ++px) {
                    int idx = row + px;
                    if (!region_mask[idx]) continue;
                    float dx = (float)px - u;
                    float d2 = dx * dx + dy2;
                    if (d2 <= r2_px) {
                        // Exact front surface of sphere (slightly conservative depth so peas behind thin
                        // scoop walls never poke through when the scoop plunges rapidly into the box)
                        float dz = r_vis * 0.35f * std::sqrt(std::max(0.0f, 1.0f - d2 * inv_r2));
                        float zp = pc.z - dz;
                        if (zp < zbuf[idx]) {
                            zbuf[idx] = zp;
                            lbuf[idx] = 1;
                        }
                    }
                }
            }
        }

        uint8_t* dst = out_masks + (size_t)fr * HW;
        for (int idx = 0; idx < HW; ++idx) {
            dst[idx] = (region_mask[idx] && lbuf[idx] == 1) ? 1 : 0;
        }
    }
}

} // extern "C"
