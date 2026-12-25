// Fast CPU 3D Phong + Shadow-Map Software Renderer for camera.mp4 and novel.mp4
// Zero external GPU/OpenGL/X11 dependencies; runs cleanly on 1 CPU thread in headless containers.

#include <cmath>
#include <cstring>
#include <cstdint>
#include <vector>
#include <algorithm>

struct RVec3 {
    float x, y, z;
    inline RVec3() : x(0), y(0), z(0) {}
    inline RVec3(float a, float b, float c) : x(a), y(b), z(c) {}
    inline RVec3 operator+(const RVec3& o) const { return RVec3(x+o.x, y+o.y, z+o.z); }
    inline RVec3 operator-(const RVec3& o) const { return RVec3(x-o.x, y-o.y, z-o.z); }
    inline RVec3 operator*(float s) const { return RVec3(x*s, y*s, z*s); }
};

inline float rdot(const RVec3& a, const RVec3& b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
inline RVec3 rcross(const RVec3& a, const RVec3& b) {
    return RVec3(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x);
}
inline RVec3 rnorm(const RVec3& a) {
    float l = std::sqrt(a.x*a.x + a.y*a.y + a.z*a.z);
    return (l > 1e-8f) ? RVec3(a.x/l, a.y/l, a.z/l) : RVec3(0,0,1);
}

struct ShadowMap {
    int S;
    float scale;
    RVec3 origin, lx, ly, lz;
    std::vector<float> depth;

    void init(int size, const RVec3& light_dir_to_scene, const RVec3& center, float half_extent) {
        S = size;
        scale = (S * 0.5f) / half_extent;
        origin = center;
        lz = rnorm(light_dir_to_scene);
        RVec3 up = (std::fabs(lz.z) < 0.9f) ? RVec3(0,0,1) : RVec3(1,0,0);
        lx = rnorm(rcross(up, lz));
        ly = rcross(lz, lx);
        depth.assign(S * S, 1e9f);
    }

    inline void project(const RVec3& pw, float& u, float& v, float& d) const {
        RVec3 r = pw - origin;
        u = rdot(r, lx) * scale + S * 0.5f;
        v = rdot(r, ly) * scale + S * 0.5f;
        d = rdot(r, lz);
    }

    void raster_tri(const RVec3& a, const RVec3& b, const RVec3& c) {
        float u0, v0, d0, u1, v1, d1, u2, v2, d2;
        project(a, u0, v0, d0);
        project(b, u1, v1, d1);
        project(c, u2, v2, d2);
        int xmin = std::max(0, (int)std::floor(std::min({u0, u1, u2})));
        int xmax = std::min(S - 1, (int)std::ceil(std::max({u0, u1, u2})));
        int ymin = std::max(0, (int)std::floor(std::min({v0, v1, v2})));
        int ymax = std::min(S - 1, (int)std::ceil(std::max({v0, v1, v2})));
        if (xmin > xmax || ymin > ymax) return;
        float det = (v1 - v2) * (u0 - u2) + (u2 - u1) * (v0 - v2);
        if (std::fabs(det) < 1e-5f) return;
        float idet = 1.0f / det;
        for (int y = ymin; y <= ymax; ++y) {
            float py = (float)y;
            int row = y * S;
            for (int x = xmin; x <= xmax; ++x) {
                float px = (float)x;
                float l0 = ((v1 - v2) * (px - u2) + (u2 - u1) * (py - v2)) * idet;
                float l1 = ((v2 - v0) * (px - u2) + (u0 - u2) * (py - v2)) * idet;
                float l2 = 1.0f - l0 - l1;
                if (l0 >= -1e-4f && l1 >= -1e-4f && l2 >= -1e-4f) {
                    float d = l0 * d0 + l1 * d1 + l2 * d2;
                    if (d < depth[row + x]) depth[row + x] = d;
                }
            }
        }
    }

    void raster_sphere(const RVec3& p, float r) {
        float u, v, d;
        project(p, u, v, d);
        float rp = r * scale;
        int x0 = std::max(0, (int)std::floor(u - rp));
        int x1 = std::min(S - 1, (int)std::ceil(u + rp));
        int y0 = std::max(0, (int)std::floor(v - rp));
        int y1 = std::min(S - 1, (int)std::ceil(v + rp));
        float r2 = rp * rp;
        for (int y = y0; y <= y1; ++y) {
            float dy = (float)y - v;
            int row = y * S;
            for (int x = x0; x <= x1; ++x) {
                float dx = (float)x - u;
                if (dx*dx + dy*dy <= r2) {
                    float ds = d - r * 0.5f;
                    if (ds < depth[row + x]) depth[row + x] = ds;
                }
            }
        }
    }

    inline float visibility(const RVec3& pw, float bias = 0.008f) const {
        float u, v, d;
        project(pw, u, v, d);
        int ix = (int)std::round(u);
        int iy = (int)std::round(v);
        if (ix < 1 || ix >= S - 1 || iy < 1 || iy >= S - 1) return 1.0f;
        int lit = 0;
        float dt = d - bias;
        for (int dy = -1; dy <= 1; ++dy) {
            int row = (iy + dy) * S;
            for (int dx = -1; dx <= 1; ++dx) {
                if (dt <= depth[row + ix + dx]) lit++;
            }
        }
        return 0.44f + 0.56f * (lit / 9.0f);
    }
};

static void render_view_with_sm(
    const ShadowMap& sm, const RVec3& L_dir, const RVec3& L_fill,
    int H, int W, float f, float cx, float cy,
    const float* R_c, const float* t_c,
    const float* tris, int n_tris,
    const float* spheres, const float* sphere_colors, int n_spheres, float sphere_r,
    int bg_base,
    uint8_t* out_rgb
) {
    auto w2c = [&](const RVec3& pw) -> RVec3 {
        return RVec3(
            R_c[0]*pw.x + R_c[1]*pw.y + R_c[2]*pw.z + t_c[0],
            R_c[3]*pw.x + R_c[4]*pw.y + R_c[5]*pw.z + t_c[1],
            R_c[6]*pw.x + R_c[7]*pw.y + R_c[8]*pw.z + t_c[2]
        );
    };
    RVec3 cam_w(
        -(R_c[0]*t_c[0] + R_c[3]*t_c[1] + R_c[6]*t_c[2]),
        -(R_c[1]*t_c[0] + R_c[4]*t_c[1] + R_c[7]*t_c[2]),
        -(R_c[2]*t_c[0] + R_c[5]*t_c[1] + R_c[8]*t_c[2])
    );

    const int HW = H * W;
    std::vector<float> zbuf(HW, 1e9f);
    for (int y = 0; y < H; ++y) {
        int bg = bg_base + 18 * y / H;
        uint8_t r0 = (uint8_t)std::clamp(bg, 0, 255);
        uint8_t g0 = (uint8_t)std::clamp(bg + 2, 0, 255);
        uint8_t b0 = (uint8_t)std::clamp(bg + 7, 0, 255);
        int row = y * W * 3;
        for (int x = 0; x < W; ++x) {
            out_rgb[row + 3*x + 0] = r0;
            out_rgb[row + 3*x + 1] = g0;
            out_rgb[row + 3*x + 2] = b0;
        }
    }

    for (int t = 0; t < n_tris; ++t) {
        const float* td = tris + 14 * t;
        RVec3 w0(td[0], td[1], td[2]);
        RVec3 w1(td[3], td[4], td[5]);
        RVec3 w2(td[6], td[7], td[8]);
        RVec3 c0 = w2c(w0), c1 = w2c(w1), c2 = w2c(w2);
        if (c0.z < 0.05f || c1.z < 0.05f || c2.z < 0.05f) continue;

        float u0 = f * c0.x / c0.z + cx, v0 = f * c0.y / c0.z + cy;
        float u1 = f * c1.x / c1.z + cx, v1 = f * c1.y / c1.z + cy;
        float u2 = f * c2.x / c2.z + cx, v2 = f * c2.y / c2.z + cy;
        float iz0 = 1.0f / c0.z, iz1 = 1.0f / c1.z, iz2 = 1.0f / c2.z;

        int xmin = std::max(0, (int)std::floor(std::min({u0, u1, u2})));
        int xmax = std::min(W - 1, (int)std::ceil(std::max({u0, u1, u2})));
        int ymin = std::max(0, (int)std::floor(std::min({v0, v1, v2})));
        int ymax = std::min(H - 1, (int)std::ceil(std::max({v0, v1, v2})));
        if (xmin > xmax || ymin > ymax) continue;

        float det = (v1 - v2) * (u0 - u2) + (u2 - u1) * (v0 - v2);
        if (std::fabs(det) < 1e-5f) continue;
        float idet = 1.0f / det;

        RVec3 N = rnorm(rcross(w1 - w0, w2 - w0));
        RVec3 tri_mid = (w0 + w1 + w2) * (1.0f / 3.0f);
        RVec3 Vdir = rnorm(cam_w - tri_mid);
        if (rdot(N, Vdir) < 0.0f) N = N * (-1.0f);

        float ndl1 = std::max(0.0f, rdot(N, L_dir));
        float ndl2 = std::max(0.0f, rdot(N, L_fill));
        RVec3 Hvec = rnorm(L_dir + Vdir);
        float spec_val = td[12] * std::pow(std::max(0.0f, rdot(N, Hvec)), 24.0f);
        float cr = td[9], cg = td[10], cb = td[11];
        bool is_wood = (N.z > 0.99f && cr > 0.68f && cg > 0.52f && cg < 0.66f && cb > 0.38f && cb < 0.52f);
        RVec3 w0z = w0 * iz0, w1z = w1 * iz1, w2z = w2 * iz2;

        for (int y = ymin; y <= ymax; ++y) {
            float py = (float)y;
            int row = y * W;
            for (int x = xmin; x <= xmax; ++x) {
                float px = (float)x;
                float l0 = ((v1 - v2) * (px - u2) + (u2 - u1) * (py - v2)) * idet;
                float l1 = ((v2 - v0) * (px - u2) + (u0 - u2) * (py - v2)) * idet;
                float l2 = 1.0f - l0 - l1;
                if (l0 >= -1e-4f && l1 >= -1e-4f && l2 >= -1e-4f) {
                    float iz = l0 * iz0 + l1 * iz1 + l2 * iz2;
                    if (iz > 1e-5f) {
                        float z = 1.0f / iz;
                        int idx = row + x;
                        if (z < zbuf[idx]) {
                            zbuf[idx] = z;
                            RVec3 pw = (w0z * l0 + w1z * l1 + w2z * l2) * z;
                            float vis = sm.visibility(pw, 0.010f);
                            float shade = 0.28f + 0.18f * ndl2 + 0.58f * ndl1 * vis;
                            float sp = spec_val * vis;
                            float grain = is_wood ? (0.98f + 0.02f * std::sin(pw.y * 130.0f + 1.5f * std::sin(pw.x * 16.0f))) : 1.0f;
                            float rr = std::clamp(cr * shade * grain + sp, 0.0f, 1.0f);
                            float gg = std::clamp(cg * shade * grain + sp, 0.0f, 1.0f);
                            float bb = std::clamp(cb * shade * grain + sp, 0.0f, 1.0f);
                            out_rgb[3*idx + 0] = (uint8_t)(rr * 255.0f);
                            out_rgb[3*idx + 1] = (uint8_t)(gg * 255.0f);
                            out_rgb[3*idx + 2] = (uint8_t)(bb * 255.0f);
                        }
                    }
                }
            }
        }
    }

    RVec3 L_cam(
        R_c[0]*L_dir.x + R_c[1]*L_dir.y + R_c[2]*L_dir.z,
        R_c[3]*L_dir.x + R_c[4]*L_dir.y + R_c[5]*L_dir.z,
        R_c[6]*L_dir.x + R_c[7]*L_dir.y + R_c[8]*L_dir.z
    );
    RVec3 Lf_cam(
        R_c[0]*L_fill.x + R_c[1]*L_fill.y + R_c[2]*L_fill.z,
        R_c[3]*L_fill.x + R_c[4]*L_fill.y + R_c[5]*L_fill.z,
        R_c[6]*L_fill.x + R_c[7]*L_fill.y + R_c[8]*L_fill.z
    );

    for (int i = 0; i < n_spheres; ++i) {
        RVec3 pw(spheres[3*i], spheres[3*i+1], spheres[3*i+2]);
        RVec3 pc = w2c(pw);
        if (pc.z < 0.08f) continue;
        float u = f * pc.x / pc.z + cx;
        float v = f * pc.y / pc.z + cy;
        float rad_px = f * sphere_r / pc.z;
        int u0 = std::max(0, (int)std::floor(u - rad_px));
        int u1 = std::min(W - 1, (int)std::ceil(u + rad_px));
        int v0 = std::max(0, (int)std::floor(v - rad_px));
        int v1 = std::min(H - 1, (int)std::ceil(v + rad_px));
        if (u0 > u1 || v0 > v1) continue;

        float r2 = rad_px * rad_px;
        float inv_r = 1.0f / std::max(rad_px, 1e-3f);
        float vis = sm.visibility(pw, 0.012f);
        float cr = sphere_colors[3*i], cg = sphere_colors[3*i+1], cb = sphere_colors[3*i+2];

        for (int py = v0; py <= v1; ++py) {
            float dy = (float)py - v;
            float dy2 = dy * dy;
            int row = py * W;
            for (int px = u0; px <= u1; ++px) {
                float dx = (float)px - u;
                float d2 = dx * dx + dy2;
                if (d2 <= r2) {
                    float nx = dx * inv_r;
                    float ny = dy * inv_r;
                    float nz_mag = std::sqrt(std::max(0.0f, 1.0f - nx*nx - ny*ny));
                    float zp = pc.z - sphere_r * 0.45f * nz_mag;
                    int idx = row + px;
                    if (zp < zbuf[idx]) {
                        zbuf[idx] = zp;
                        float ndl1 = std::max(0.0f, nx*L_cam.x + ny*L_cam.y - nz_mag*L_cam.z);
                        float ndl2 = std::max(0.0f, nx*Lf_cam.x + ny*Lf_cam.y - nz_mag*Lf_cam.z);
                        float shade = 0.28f + 0.16f * ndl2 + 0.62f * ndl1 * vis;
                        float rim = 0.78f + 0.22f * nz_mag;
                        float s = shade * rim;
                        out_rgb[3*idx + 0] = (uint8_t)(std::clamp(cr * s, 0.0f, 1.0f) * 255.0f);
                        out_rgb[3*idx + 1] = (uint8_t)(std::clamp(cg * s, 0.0f, 1.0f) * 255.0f);
                        out_rgb[3*idx + 2] = (uint8_t)(std::clamp(cb * s, 0.0f, 1.0f) * 255.0f);
                    }
                }
            }
        }
    }
}

extern "C" {

// Build shadow map ONCE and render BOTH recorded camera view and novel viewpoint!
void render_two_views_c(
    int H, int W,
    float f1, float cx1, float cy1, const float* R1, const float* t1,
    float f2, float cx2, float cy2, const float* R2, const float* t2,
    const float* tris, int n_tris,
    const float* spheres, const float* sphere_colors, int n_spheres, float sphere_r,
    uint8_t* out_rgb1, uint8_t* out_rgb2
) {
    RVec3 L_dir = rnorm(RVec3(-0.22f, 0.30f, 0.93f));
    RVec3 L_fill = rnorm(RVec3(0.50f, -0.40f, 0.76f));

    ShadowMap sm;
    sm.init(384, RVec3(-L_dir.x, -L_dir.y, -L_dir.z), RVec3(0.32f, 0.16f, 0.02f), 0.50f);
    for (int t = 0; t < n_tris; ++t) {
        const float* td = tris + 14 * t;
        if (td[13] > 0.5f) {
            sm.raster_tri(RVec3(td[0],td[1],td[2]), RVec3(td[3],td[4],td[5]), RVec3(td[6],td[7],td[8]));
        }
    }
    for (int i = 0; i < n_spheres; ++i) {
        const float* p = spheres + 3 * i;
        if (p[2] > -0.015f) sm.raster_sphere(RVec3(p[0], p[1], p[2]), sphere_r);
    }

    render_view_with_sm(sm, L_dir, L_fill, H, W, f1, cx1, cy1, R1, t1,
                        tris, n_tris, spheres, sphere_colors, n_spheres, sphere_r, 24, out_rgb1);
    render_view_with_sm(sm, L_dir, L_fill, H, W, f2, cx2, cy2, R2, t2,
                        tris, n_tris, spheres, sphere_colors, n_spheres, sphere_r, 62, out_rgb2);
}

} // extern "C"
