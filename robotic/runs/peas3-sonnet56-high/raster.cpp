// Small z-buffer rasteriser (pinhole camera with one radial term), used for the pea masks and the videos.
#include <algorithm>
#include <cmath>
#include <cstdint>

struct Cam {
    float R[9], t[3], f, k1, cx, cy;
    int W, H;
};

static inline void to_cam(const Cam &C, const float *p, float *q) {
    for (int i = 0; i < 3; i++) q[i] = C.R[3 * i] * p[0] + C.R[3 * i + 1] * p[1] + C.R[3 * i + 2] * p[2] + C.t[i];
}
static inline void to_pix(const Cam &C, const float *q, float &u, float &v) {
    float x = q[0] / q[2], y = q[1] / q[2], r2 = std::min(x * x + y * y, 2.5f), d = 1 + C.k1 * r2;
    u = C.f * x * d + C.cx;
    v = C.f * y * d + C.cy;
}

extern "C" {

// triangles (n,3,3) in world coordinates; writes id and barycentric weights where nearer
void ras_tris(const float *cam, int W, int H, int n, const float *tri, const int *ids, float *depth, int *idbuf, float *bary) {
    Cam C;
    for (int i = 0; i < 9; i++) C.R[i] = cam[i];
    for (int i = 0; i < 3; i++) C.t[i] = cam[9 + i];
    C.f = cam[12]; C.k1 = cam[13]; C.cx = cam[14]; C.cy = cam[15];
    const float NEAR = 0.03f;
    for (int k = 0; k < n; k++) {
        float q[3][3];
        for (int i = 0; i < 3; i++) to_cam(C, tri + 9 * k + 3 * i, q[i]);
        // clip against the near plane (keeps barycentric coordinates of the original triangle)
        float poly[4][6];
        int m = 0;
        for (int i = 0; i < 3; i++) {
            int j = (i + 1) % 3;
            float bi[3] = {0, 0, 0}, bj[3] = {0, 0, 0};
            bi[i] = 1; bj[j] = 1;
            if (q[i][2] >= NEAR) {
                for (int a = 0; a < 3; a++) { poly[m][a] = q[i][a]; poly[m][3 + a] = bi[a]; }
                m++;
            }
            if ((q[i][2] >= NEAR) != (q[j][2] >= NEAR)) {
                float s = (NEAR - q[i][2]) / (q[j][2] - q[i][2]);
                for (int a = 0; a < 3; a++) { poly[m][a] = q[i][a] + s * (q[j][a] - q[i][a]); poly[m][3 + a] = bi[a] + s * (bj[a] - bi[a]); }
                m++;
            }
        }
        for (int f = 1; f + 1 < m; f++) {
            const float *P[3] = {poly[0], poly[f], poly[f + 1]};
            float u[3], v[3], iz[3];
            for (int i = 0; i < 3; i++) { to_pix(C, P[i], u[i], v[i]); iz[i] = 1.f / P[i][2]; }
            float area = (u[1] - u[0]) * (v[2] - v[0]) - (u[2] - u[0]) * (v[1] - v[0]);
            if (std::fabs(area) < 1e-9f) continue;
            int x0 = std::max(0, (int)std::floor(std::min({u[0], u[1], u[2]})));
            int x1 = std::min(W - 1, (int)std::ceil(std::max({u[0], u[1], u[2]})));
            int y0 = std::max(0, (int)std::floor(std::min({v[0], v[1], v[2]})));
            int y1 = std::min(H - 1, (int)std::ceil(std::max({v[0], v[1], v[2]})));
            float ia = 1.f / area;
            for (int y = y0; y <= y1; y++)
                for (int x = x0; x <= x1; x++) {
                    float px = x, py = y;
                    float w0 = ((u[1] - px) * (v[2] - py) - (u[2] - px) * (v[1] - py)) * ia;
                    float w1 = ((u[2] - px) * (v[0] - py) - (u[0] - px) * (v[2] - py)) * ia;
                    float w2 = 1 - w0 - w1;
                    if (w0 < -1e-4f || w1 < -1e-4f || w2 < -1e-4f) continue;
                    float z = 1.f / (w0 * iz[0] + w1 * iz[1] + w2 * iz[2]);
                    int p = y * W + x;
                    if (z < depth[p]) {
                        depth[p] = z;
                        idbuf[p] = ids[k];
                        if (bary) {
                            float a0 = w0 * iz[0] * z, a1 = w1 * iz[1] * z, a2 = w2 * iz[2] * z;
                            for (int a = 0; a < 3; a++) bary[3 * p + a] = a0 * P[0][3 + a] + a1 * P[1][3 + a] + a2 * P[2][3 + a];
                        }
                    }
                }
        }
    }
}

// flattened ellipsoids: centre (n,3), unit short axis (n,3) or null for spheres, radius; flat = short/long ratio
// normal (if not null) receives the world normal of the visible point
void ras_grains(const float *cam, int W, int H, int n, const float *cen, const float *axis, const float *rad, float flat,
                int id0, float *depth, int *idbuf, float *normal) {
    Cam C;
    for (int i = 0; i < 9; i++) C.R[i] = cam[i];
    for (int i = 0; i < 3; i++) C.t[i] = cam[9 + i];
    C.f = cam[12]; C.k1 = cam[13]; C.cx = cam[14]; C.cy = cam[15];
    for (int k = 0; k < n; k++) {
        float q[3];
        to_cam(C, cen + 3 * k, q);
        if (q[2] < 0.05f) continue;
        float u, v;
        to_pix(C, q, u, v);
        float r = rad[k], rp = C.f * r / q[2];
        if (u < -rp || v < -rp || u > W + rp || v > H + rp) continue;
        float a[3] = {0, 0, 1};
        if (axis) {
            const float *s = axis + 3 * k;
            for (int i = 0; i < 3; i++) a[i] = C.R[3 * i] * s[0] + C.R[3 * i + 1] * s[1] + C.R[3 * i + 2] * s[2];
        }
        float fl = axis ? flat : 1.f;
        float g = 1.f / (fl * fl) - 1.f;
        int x0 = std::max(0, (int)std::floor(u - rp)), x1 = std::min(W - 1, (int)std::ceil(u + rp));
        int y0 = std::max(0, (int)std::floor(v - rp)), y1 = std::min(H - 1, (int)std::ceil(v + rp));
        for (int y = y0; y <= y1; y++)
            for (int x = x0; x <= x1; x++) {
                // orthographic approximation over the small grain: p = (dx, dy, dz) relative to the centre
                float dx = (x - u) / rp, dy = (y - v) / rp;  // in radii
                // |p|^2 + g (p.a)^2 = 1
                float b0 = dx * a[0] + dy * a[1];
                float A = 1 + g * a[2] * a[2], B = 2 * g * a[2] * b0, Cc = dx * dx + dy * dy + g * b0 * b0 - 1;
                float disc = B * B - 4 * A * Cc;
                if (disc < 0) continue;
                float dz = (-B - std::sqrt(disc)) / (2 * A);
                float z = q[2] + dz * r;
                int p = y * W + x;
                if (z < depth[p]) {
                    depth[p] = z;
                    idbuf[p] = id0 + k;
                    if (normal) {
                        float pa = b0 + dz * a[2];
                        float nc[3] = {dx + g * pa * a[0], dy + g * pa * a[1], dz + g * pa * a[2]};
                        float l = std::sqrt(nc[0] * nc[0] + nc[1] * nc[1] + nc[2] * nc[2]);
                        for (int i = 0; i < 3; i++)
                            normal[3 * p + i] = (C.R[i] * nc[0] + C.R[3 + i] * nc[1] + C.R[6 + i] * nc[2]) / l;
                    }
                }
            }
    }
}
}
