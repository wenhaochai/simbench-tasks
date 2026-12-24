// Position-based particle simulation of beads on a table, pushed by two compliant paint brushes.
// Beads move only through: gravity, bead-bead contact+friction, bead-table contact+friction,
// bead-brush contact+friction, a velocity damping (rolling resistance / air), and a sleep test that stops
// beads which did not move for a whole frame until something touches them or their support goes away.
// The brushes are kinematic (given by the recorded robot motion); their bristle tips drag on the table.
//
// Each step: predict positions from velocity and gravity; project the contact constraints (Gauss-Seidel,
// friction as a limit on tangential slip proportional to the penetration); take velocity from the motion.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

struct V { float x, y, z; };
static inline V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline V operator*(V a, float s) { return {a.x * s, a.y * s, a.z * s}; }
static inline float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V lerp(V a, V b, float t) { return a + (b - a) * t; }

struct Blade { V ra, rb, pa, pb; };   // roots at the ferrule, (bent) bristle tips

struct Grid {
    float cell; int n; float lo;
    std::vector<std::vector<int>> c;
    std::vector<int> where;
    int key(const V& p) const {
        int i = (int)((p.x - lo) / cell), j = (int)((p.y - lo) / cell);
        i = std::min(std::max(i, 0), n - 1); j = std::min(std::max(j, 0), n - 1);
        return j * n + i;
    }
    void init(float cs, int N) { cell = cs; lo = -0.6f; n = (int)(1.2f / cs) + 1; c.assign((size_t)n * n, {}); where.assign(N, -1); }
    void place(int i, const V& p) {
        int k = key(p);
        if (k == where[i]) return;
        if (where[i] >= 0) {
            auto& v = c[where[i]];
            for (size_t t = 0; t < v.size(); ++t) if (v[t] == i) { v[t] = v.back(); v.pop_back(); break; }
        }
        c[k].push_back(i); where[i] = k;
    }
};

// parameters (order used by sim.py)
enum { P_R, P_SUB, P_ITER, P_MUT, P_MUP, P_MUB, P_RB, P_LAG, P_STIFF, P_DAMP, P_VSLEEP, P_ZT, P_POLY, P_COUNT };

extern "C" int simulate(int N, const float* x0, int F, const float* tools /* F x 2 x 12 */,
                        const float* prm, float* out /* F x N x 3 */, float* tips /* F x 2 x 6 */) {
    const float r = prm[P_R], mut = prm[P_MUT], mup = prm[P_MUP], mub = prm[P_MUB], Rb = prm[P_RB];
    const float lag = std::max(prm[P_LAG], 1e-5f), stiff = prm[P_STIFF], vsleep = prm[P_VSLEEP], zt = prm[P_ZT];
    const int sub = std::max(1, (int)prm[P_SUB]), iters = std::max(1, (int)prm[P_ITER]);
    const float dt = 0.1f / sub, g = 9.81f;
    const float keep = std::exp(-prm[P_DAMP] * dt);
    const float d2r = 2 * r, vmax = 0.8f;

    std::vector<V> x(N), prev(N), v(N, V{0, 0, 0});
    std::vector<float> tabl(N, 0.f);
    std::vector<uint8_t> awake(N, 0);
    std::vector<V> anchor(N);
    std::vector<int> act;
    const float still = vsleep * 0.1f;   // a bead that moved less than this during a whole frame goes to sleep
    act.reserve(N);
    // bead radii differ a little (as real beads do): contacts then also push up and down, and beads can pile
    std::vector<float> rad(N);
    for (int i = 0; i < N; ++i) {
        uint32_t h = (uint32_t)i * 2654435761u; h ^= h >> 15; h *= 2246822519u; h ^= h >> 13;
        rad[i] = r * (1.f + prm[P_POLY] * ((h & 0xffff) / 65535.f - 0.5f));
    }
    const float near = d2r * (1.f + 0.5f * prm[P_POLY]) + 0.7f * r;   // neighbour list radius, rebuilt every substep
    Grid grid; grid.init(near, N);
    std::vector<int> nb, start;
    nb.reserve((size_t)N * 12); start.reserve(N + 1);
    for (int i = 0; i < N; ++i) { x[i] = {x0[3 * i], x0[3 * i + 1], x0[3 * i + 2]}; prev[i] = x[i]; grid.place(i, x[i]); }

    auto wake = [&](int i) {
        if (!awake[i]) { awake[i] = 1; anchor[i] = x[i]; v[i] = {0, 0, 0}; prev[i] = x[i]; tabl[i] = 0; act.push_back(i); }
    };
    auto corner = [&](int f, int t, int k) {
        const float* p = tools + ((size_t)f * 2 + t) * 12 + 3 * k;
        return V{p[0], p[1], p[2]};
    };

    Blade cur[2], old[2];
    V rigidPrev[2][2];
    for (int t = 0; t < 2; ++t) {
        cur[t] = {corner(0, t, 0), corner(0, t, 1), corner(0, t, 2), corner(0, t, 3)};
        cur[t].pa.z = std::max(cur[t].pa.z, zt); cur[t].pb.z = std::max(cur[t].pb.z, zt);
        rigidPrev[t][0] = cur[t].ra; rigidPrev[t][1] = cur[t].rb;
    }
    auto record = [&](int f) {
        for (int i = 0; i < N; ++i) { float* o = out + ((size_t)f * N + i) * 3; o[0] = x[i].x; o[1] = x[i].y; o[2] = x[i].z; }
        if (tips) for (int t = 0; t < 2; ++t) {
            float* o = tips + ((size_t)f * 2 + t) * 6;
            o[0] = cur[t].pa.x; o[1] = cur[t].pa.y; o[2] = cur[t].pa.z; o[3] = cur[t].pb.x; o[4] = cur[t].pb.y; o[5] = cur[t].pb.z;
        }
    };
    record(0);

    // bristle tip: free in the air; on the table it sticks and is dragged behind (compliance of the bristles)
    auto tipUpdate = [&](V root, V rigid, V tipOld, float moved) {
        if (rigid.z >= zt) return rigid;
        float k = 1.f - std::exp(-moved / lag);
        V p{tipOld.x + k * (rigid.x - tipOld.x), tipOld.y + k * (rigid.y - tipOld.y), zt};
        V L = rigid - root;
        float len2 = dot(L, L), h = root.z - zt, reach2 = len2 - h * h;
        float dx = p.x - root.x, dy = p.y - root.y, d2 = dx * dx + dy * dy;
        if (h > 0 && reach2 > 0 && d2 > reach2) { float s = std::sqrt(reach2 / d2); p.x = root.x + dx * s; p.y = root.y + dy * s; }
        return p;
    };

    for (int f = 1; f < F; ++f) {
        for (int s = 1; s <= sub; ++s) {
            const float a = (float)s / sub;
            bool moving[2];
            for (int t = 0; t < 2; ++t) {
                old[t] = cur[t];
                V ra = lerp(corner(f - 1, t, 0), corner(f, t, 0), a), rb = lerp(corner(f - 1, t, 1), corner(f, t, 1), a);
                V ta = lerp(corner(f - 1, t, 2), corner(f, t, 2), a), tb = lerp(corner(f - 1, t, 3), corner(f, t, 3), a);
                V da = ra - rigidPrev[t][0], db = rb - rigidPrev[t][1];
                float ma = std::sqrt(dot(da, da)), mb = std::sqrt(dot(db, db));
                cur[t] = {ra, rb, tipUpdate(ra, ta, old[t].pa, ma), tipUpdate(rb, tb, old[t].pb, mb)};
                rigidPrev[t][0] = ra; rigidPrev[t][1] = rb;
                moving[t] = ma + mb > 2e-6f;
            }
            // wake beads that a moving brush reaches
            for (int t = 0; t < 2; ++t) {
                if (!moving[t]) continue;
                const Blade& b = cur[t];
                const float m = Rb + r + 0.002f;
                float zmin = std::min(std::min(b.pa.z, b.pb.z), std::min(b.ra.z, b.rb.z));
                if (zmin - m > 0.08f) continue;
                float xl = std::min(std::min(b.ra.x, b.rb.x), std::min(b.pa.x, b.pb.x)) - m;
                float xh = std::max(std::max(b.ra.x, b.rb.x), std::max(b.pa.x, b.pb.x)) + m;
                float yl = std::min(std::min(b.ra.y, b.rb.y), std::min(b.pa.y, b.pb.y)) - m;
                float yh = std::max(std::max(b.ra.y, b.rb.y), std::max(b.pa.y, b.pb.y)) + m;
                int k0 = grid.key({xl, yl, 0}), k1 = grid.key({xh, yh, 0});
                for (int j = k0 / grid.n; j <= k1 / grid.n; ++j)
                    for (int i = k0 % grid.n; i <= k1 % grid.n; ++i)
                        for (int p : grid.c[(size_t)j * grid.n + i]) {
                            if (awake[p]) continue;
                            V ma = lerp(b.ra, b.pa, 0.5f), mb = lerp(b.rb, b.pb, 0.5f), e = mb - ma;
                            float u = std::min(std::max(dot(x[p] - ma, e) / (dot(e, e) + 1e-12f), 0.f), 1.f);
                            V A = lerp(b.ra, b.rb, u), B = lerp(b.pa, b.pb, u), sg = B - A;
                            float q = std::min(std::max(dot(x[p] - A, sg) / (dot(sg, sg) + 1e-12f), 0.f), 1.f);
                            V d = x[p] - (A + sg * q);
                            if (dot(d, d) < (Rb + rad[p] + 0.002f) * (Rb + rad[p] + 0.002f)) wake(p);
                        }
            }
            // predict
            for (size_t k = 0; k < act.size(); ++k) {
                int i = act[k];
                prev[i] = x[i]; tabl[i] = 0;
                v[i].z -= g * dt;
                x[i] = x[i] + v[i] * dt;
            }
            // neighbours of the awake beads
            nb.clear(); start.clear(); start.push_back(0);
            const size_t listed = act.size();
            for (size_t k = 0; k < listed; ++k) {
                const int i = act[k];
                const int key = grid.where[i], ci = key % grid.n, cj = key / grid.n;
                for (int jj = std::max(cj - 1, 0); jj <= std::min(cj + 1, grid.n - 1); ++jj)
                    for (int ii = std::max(ci - 1, 0); ii <= std::min(ci + 1, grid.n - 1); ++ii)
                        for (int j : grid.c[(size_t)jj * grid.n + ii]) {
                            if (j == i || (awake[j] && j < i)) continue;
                            V d = x[i] - x[j];
                            if (dot(d, d) < near * near) nb.push_back(j);
                        }
                start.push_back((int)nb.size());
            }
            for (int it = 0; it < iters; ++it) {
                // bead - bead
                for (size_t k = 0; k < listed; ++k) {
                    const int i = act[k];
                    for (int e = start[k]; e < start[k + 1]; ++e) {
                        const int j = nb[e];
                        V d = x[i] - x[j];
                        float d2 = dot(d, d);
                        const float rs = rad[i] + rad[j];
                        if (d2 >= rs * rs || d2 < 1e-12f) continue;
                        float dist = std::sqrt(d2), pen = rs - dist;
                        V n = d * (1.f / dist);
                        bool wj = awake[j];
                        if (!wj && pen > 0.06f * r) { wake(j); wj = true; }
                        float wa = wj ? 0.5f : 1.f;
                        V rel = (x[i] - prev[i]) - (wj ? x[j] - prev[j] : V{0, 0, 0});
                        V tang = rel - n * dot(rel, n);
                        float tl = std::sqrt(dot(tang, tang));
                        float fr = tl > 1e-12f ? std::min(1.f, mup * pen / tl) : 0.f;
                        V corr = n * pen - tang * fr;
                        x[i] = x[i] + corr * wa;
                        if (wj) x[j] = x[j] - corr * (1.f - wa);
                    }
                }
                // bead - brush
                for (int t = 0; t < 2; ++t) {
                    const Blade& b = cur[t];
                    const Blade& o = old[t];
                    const float m = Rb + r;
                    float zmin = std::min(std::min(b.pa.z, b.pb.z), std::min(b.ra.z, b.rb.z));
                    if (zmin - m > 0.08f) continue;
                    float xl = std::min(std::min(b.ra.x, b.rb.x), std::min(b.pa.x, b.pb.x)) - m;
                    float xh = std::max(std::max(b.ra.x, b.rb.x), std::max(b.pa.x, b.pb.x)) + m;
                    float yl = std::min(std::min(b.ra.y, b.rb.y), std::min(b.pa.y, b.pb.y)) - m;
                    float yh = std::max(std::max(b.ra.y, b.rb.y), std::max(b.pa.y, b.pb.y)) + m;
                    V ma = lerp(b.ra, b.pa, 0.5f), mb = lerp(b.rb, b.pb, 0.5f), e = mb - ma;
                    float ie = 1.f / (dot(e, e) + 1e-12f);
                    for (size_t k = 0; k < act.size(); ++k) {
                        const int i = act[k];
                        V p = x[i];
                        if (p.x < xl || p.x > xh || p.y < yl || p.y > yh) continue;
                        float u = std::min(std::max(dot(p - ma, e) * ie, 0.f), 1.f);
                        V A = lerp(b.ra, b.rb, u), B = lerp(b.pa, b.pb, u), sg = B - A;
                        float q = std::min(std::max(dot(p - A, sg) / (dot(sg, sg) + 1e-12f), 0.f), 1.f);
                        V c = A + sg * q, d = p - c;
                        float d2 = dot(d, d);
                        const float mi = Rb + rad[i];
                        if (d2 >= mi * mi || d2 < 1e-12f) continue;
                        float dist = std::sqrt(d2), pen = (mi - dist) * stiff;
                        V n = d * (1.f / dist);
                        x[i] = p + n * pen;
                        V co = lerp(lerp(o.ra, o.rb, u), lerp(o.pa, o.pb, u), q);
                        V rel = (x[i] - prev[i]) - (c - co);
                        V tang = rel - n * dot(rel, n);
                        float tl = std::sqrt(dot(tang, tang));
                        if (tl > 1e-12f) x[i] = x[i] - tang * std::min(1.f, mub * pen / tl);
                    }
                }
                // bead - table
                for (size_t k = 0; k < act.size(); ++k) {
                    int i = act[k];
                    if (x[i].z < rad[i]) { tabl[i] += rad[i] - x[i].z; x[i].z = rad[i]; }
                }
            }
            // table friction, velocities, sleeping
            size_t w = 0;
            for (size_t k = 0; k < act.size(); ++k) {
                const int i = act[k];
                if (tabl[i] > 0) {
                    float dx = x[i].x - prev[i].x, dy = x[i].y - prev[i].y, l = std::sqrt(dx * dx + dy * dy);
                    if (l > 1e-12f) { float fr = std::min(1.f, mut * tabl[i] / l); x[i].x -= dx * fr; x[i].y -= dy * fr; }
                }
                V nv = (x[i] - prev[i]) * (1.f / dt);
                float sp = std::sqrt(dot(nv, nv));
                if (sp > vmax) nv = nv * (vmax / sp);
                v[i] = nv * keep;
                grid.place(i, x[i]);
                if (s == sub) {
                    V m = x[i] - anchor[i];
                    if (dot(m, m) < still * still) { awake[i] = 0; v[i] = {0, 0, 0}; continue; }
                }
                act[w++] = i;
            }
            act.resize(w);
            // a stacked bead loses its support when the bead below moves away
            const size_t na = s == sub ? act.size() : 0;
            for (size_t k = 0; k < na; ++k) {
                const int i = act[k];
                V mv = x[i] - anchor[i];
                anchor[i] = x[i];
                if (dot(mv, mv) < 0.25f * r * r) continue;
                const int key = grid.where[i], ci = key % grid.n, cj = key / grid.n;
                for (int jj = std::max(cj - 1, 0); jj <= std::min(cj + 1, grid.n - 1); ++jj)
                    for (int ii = std::max(ci - 1, 0); ii <= std::min(ci + 1, grid.n - 1); ++ii)
                        for (int j : grid.c[(size_t)jj * grid.n + ii]) {
                            if (awake[j] || x[j].z < 1.5f * r || x[j].z < x[i].z + 0.3f * r) continue;
                            V d = x[j] - x[i];
                            if (dot(d, d) < 5.f * r * r) wake(j);
                        }
            }
        }
        record(f);
    }
    return 0;
}

// Silhouette of the beads as the camera sees them: union of the projected spheres, 3x3 supersampled.
// cam = R (9, row major), t (3), f, k1, cx, cy.  occ: pixels hidden by the robot (may be null).
extern "C" void render_masks(int F, int N, const float* pos, const float* cam, float radius,
                             const uint8_t* occ, uint8_t* out /* F x 224 x 224 */) {
    const int W = 224, S = 3, H = W * S;
    std::vector<uint8_t> hi((size_t)H * H);
    const float* R = cam;
    const float* t = cam + 9;
    const float f = cam[12], k1 = cam[13], cx = cam[14], cy = cam[15];
    for (int fr = 0; fr < F; ++fr) {
        std::fill(hi.begin(), hi.end(), 0);
        for (int i = 0; i < N; ++i) {
            const float* p = pos + ((size_t)fr * N + i) * 3;
            float X = R[0] * p[0] + R[1] * p[1] + R[2] * p[2] + t[0];
            float Y = R[3] * p[0] + R[4] * p[1] + R[5] * p[2] + t[1];
            float Z = R[6] * p[0] + R[7] * p[1] + R[8] * p[2] + t[2];
            if (Z < 0.05f) continue;
            float x = X / Z, y = Y / Z, d = 1 + k1 * (x * x + y * y);
            float u = (cx + f * x * d + 0.5f) * S - 0.5f, v = (cy + f * y * d + 0.5f) * S - 0.5f;
            float rr = f * radius / Z * S;
            if (u < -20 || v < -20 || u > H + 20 || v > H + 20) continue;
            int y0 = std::max(0, (int)std::ceil(v - rr)), y1 = std::min(H - 1, (int)std::floor(v + rr));
            for (int yy = y0; yy <= y1; ++yy) {
                float w = std::sqrt(std::max(rr * rr - (yy - v) * (yy - v), 0.f));
                int x0 = std::max(0, (int)std::ceil(u - w)), x1 = std::min(H - 1, (int)std::floor(u + w));
                for (int xx = x0; xx <= x1; ++xx) hi[(size_t)yy * H + xx] = 1;
            }
        }
        uint8_t* o = out + (size_t)fr * W * W;
        for (int y = 0; y < W; ++y) {
            const uint8_t* a = &hi[(size_t)(y * S) * H];
            for (int x = 0; x < W; ++x) {
                int s = 0;
                for (int j = 0; j < S; ++j) s += a[j * H + x * S] + a[j * H + x * S + 1] + a[j * H + x * S + 2];
                o[y * W + x] = s >= 5 && !(occ && occ[(size_t)fr * W * W + y * W + x]);
            }
        }
    }
}
