// Towel simulator: XPBD cloth (small substeps) + contact with table, itself and the robot fingers.
// All motion of the towel comes from gravity, the material constraints and contact/friction impulses.
// The colliders are kinematic (poses given per substep); nothing is ever attached to them.
//
// Build: g++ -O3 -march=x86-64-v3 -ffast-math -shared -fPIC cloth.cpp -o libsim.so
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>

struct V3 {
    double x, y, z;
    V3() : x(0), y(0), z(0) {}
    V3(double a, double b, double c) : x(a), y(b), z(c) {}
    V3 operator+(const V3 &o) const { return {x + o.x, y + o.y, z + o.z}; }
    V3 operator-(const V3 &o) const { return {x - o.x, y - o.y, z - o.z}; }
    V3 operator*(double s) const { return {x * s, y * s, z * s}; }
    V3 &operator+=(const V3 &o) { x += o.x; y += o.y; z += o.z; return *this; }
    V3 &operator-=(const V3 &o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
};
static inline double dot(const V3 &a, const V3 &b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V3 cross(const V3 &a, const V3 &b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static inline double norm(const V3 &a) { return std::sqrt(dot(a, a)); }

struct Edge { int i, j; double rest, compliance; };
struct Tri3 { int a, b, c; double rest, compliance; };

// Parameter vector layout (see engine.py)
enum { P_DT, P_GRAV, P_DAMP, P_C_STRETCH, P_C_SHEAR, P_C_BEND, P_THICK, P_MU_TABLE, P_MU_FINGER, P_MU_SELF,
       P_SELF_THICK, P_ITERS, P_MASS, P_TABLE_Z, P_SELF_EVERY, P_MARGIN, P_COUNT };

// Coulomb friction on a relative displacement, bounded by mu * normal correction
static inline V3 friction(const V3 &rel, const V3 &n, double depth, double mu) {
    V3 t = rel - n * dot(rel, n);
    double lt = norm(t);
    if (lt < 1e-12) return V3();
    double k = std::min(1.0, mu * depth / lt);
    return t * (-k);
}

// closest point on triangle (Ericson), returns barycentric weights
static inline void closest_bary(const V3 &p, const V3 &a, const V3 &b, const V3 &c, double *w) {
    V3 ab = b - a, ac = c - a, ap = p - a;
    double d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0 && d2 <= 0) { w[0] = 1; w[1] = 0; w[2] = 0; return; }
    V3 bp = p - b; double d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0 && d4 <= d3) { w[0] = 0; w[1] = 1; w[2] = 0; return; }
    double vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) { double v = d1 / (d1 - d3); w[0] = 1 - v; w[1] = v; w[2] = 0; return; }
    V3 cp = p - c; double d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0 && d5 <= d6) { w[0] = 0; w[1] = 0; w[2] = 1; return; }
    double vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) { double v = d2 / (d2 - d6); w[0] = 1 - v; w[1] = 0; w[2] = v; return; }
    double va = d3 * d6 - d5 * d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) { double v = (d4 - d3) / ((d4 - d3) + (d5 - d6)); w[0] = 0; w[1] = 1 - v; w[2] = v; return; }
    double den = 1.0 / (va + vb + vc), v = vb * den, u = vc * den;
    w[0] = 1 - v - u; w[1] = v; w[2] = u;
}

extern "C" {

// x0: (nu*nv,3) start positions (grid index = i*nv + j)
// restpos: (nu*nv,3) positions that define the rest lengths
// planes: (ntype, NPL, 4) local half-spaces n.x <= c of convex colliders
// ctype: (ncol) type of each collider; bound: (ntype) bounding radius about the local origin
// poses: (nsteps+1, ncol, 12) rotation (row major, local->world) then translation
// out: (nframes, nu*nv, 3), a frame every `substeps` steps; frame 0 = start
void simulate(int nu, int nv, const double *x0, const double *restpos, int nframes, int substeps,
              int ncol, int ntype, int npl, const double *planes, const int *ctype, const double *bound,
              const double *poses, const double *par, double *out) {
    const int N = nu * nv;
    const double dt = par[P_DT], thick = par[P_THICK], tz = par[P_TABLE_Z], self_t = par[P_SELF_THICK];
    const double mu_t = par[P_MU_TABLE], mu_f = par[P_MU_FINGER], mu_s = par[P_MU_SELF];
    const int iters = std::max(1, (int)par[P_ITERS]), self_every = std::max(1, (int)par[P_SELF_EVERY]);
    const double w = N / par[P_MASS];   // inverse particle mass
    const double margin = par[P_MARGIN];

    std::vector<V3> x(N), prev(N), v(N), rest(N);
    for (int i = 0; i < N; i++) {
        x[i] = V3(x0[3 * i], x0[3 * i + 1], x0[3 * i + 2]);
        rest[i] = V3(restpos[3 * i], restpos[3 * i + 1], restpos[3 * i + 2]);
    }
    auto id = [&](int i, int j) { return i * nv + j; };

    std::vector<Edge> edges;
    std::vector<Tri3> bends;
    auto add_edge = [&](int a, int b, double c) { edges.push_back({a, b, norm(rest[a] - rest[b]), c}); };
    for (int i = 0; i < nu; i++)
        for (int j = 0; j < nv; j++) {
            if (i + 1 < nu) add_edge(id(i, j), id(i + 1, j), par[P_C_STRETCH]);
            if (j + 1 < nv) add_edge(id(i, j), id(i, j + 1), par[P_C_STRETCH]);
        }
    for (int i = 0; i + 1 < nu; i++)
        for (int j = 0; j + 1 < nv; j++) {
            add_edge(id(i, j), id(i + 1, j + 1), par[P_C_SHEAR]);
            add_edge(id(i + 1, j), id(i, j + 1), par[P_C_SHEAR]);
        }
    auto add_bend = [&](int a, int b, int c) {
        bends.push_back({a, b, c, norm(rest[b] - (rest[a] + rest[c]) * 0.5), par[P_C_BEND]});
    };
    for (int i = 0; i < nu; i++)
        for (int j = 0; j < nv; j++) {
            if (i > 0 && i + 1 < nu) add_bend(id(i - 1, j), id(i, j), id(i + 1, j));
            if (j > 0 && j + 1 < nv) add_bend(id(i, j - 1), id(i, j), id(i, j + 1));
        }

    // triangles for self contact
    std::vector<int> tri;
    for (int i = 0; i + 1 < nu; i++)
        for (int j = 0; j + 1 < nv; j++) {
            int a = id(i, j), b = id(i + 1, j), c = id(i + 1, j + 1), d = id(i, j + 1);
            tri.insert(tri.end(), {a, b, c});
            tri.insert(tri.end(), {a, c, d});
        }
    const int NT = (int)tri.size() / 3;
    double spacing = 0.5 * (norm(rest[id(1, 0)] - rest[id(0, 0)]) + norm(rest[id(0, 1)] - rest[id(0, 0)]));
    std::vector<std::pair<int, int>> pairs;
    std::vector<V3> built(N, V3(1e9, 0, 0));

    // spatial hash
    const double cell = std::max(2.0 * spacing, 4.0 * self_t);
    const int HS = 4096;
    std::vector<std::vector<int>> hash(HS);
    auto hkey = [&](int a, int b, int c) { return (unsigned)(a * 92837111 ^ b * 689287499 ^ c * 283923481) % HS; };
    const double skin = 0.6 * spacing;

    auto rebuild = [&]() {
        for (auto &h : hash) h.clear();
        for (int p = 0; p < N; p++) {
            const V3 &q = x[p];
            hash[hkey((int)std::floor(q.x / cell), (int)std::floor(q.y / cell), (int)std::floor(q.z / cell))].push_back(p);
            built[p] = q;
        }
        pairs.clear();
        std::vector<int> mark(N, -1);
        for (int t = 0; t < NT; t++) {
            const int *tv = &tri[3 * t];
            V3 lo = x[tv[0]], hi = x[tv[0]];
            for (int k = 1; k < 3; k++) {
                const V3 &q = x[tv[k]];
                lo.x = std::min(lo.x, q.x); lo.y = std::min(lo.y, q.y); lo.z = std::min(lo.z, q.z);
                hi.x = std::max(hi.x, q.x); hi.y = std::max(hi.y, q.y); hi.z = std::max(hi.z, q.z);
            }
            double m = self_t + skin;
            lo = lo - V3(m, m, m); hi = hi + V3(m, m, m);
            int ti = tv[0] / nv, tj = tv[0] % nv;
            for (int a = (int)std::floor(lo.x / cell); a <= (int)std::floor(hi.x / cell); a++)
                for (int b = (int)std::floor(lo.y / cell); b <= (int)std::floor(hi.y / cell); b++)
                    for (int c = (int)std::floor(lo.z / cell); c <= (int)std::floor(hi.z / cell); c++)
                        for (int p : hash[hkey(a, b, c)]) {
                            if (mark[p] == t) continue;
                            const V3 &q = x[p];
                            if (q.x < lo.x || q.y < lo.y || q.z < lo.z || q.x > hi.x || q.y > hi.y || q.z > hi.z) continue;
                            mark[p] = t;
                            int pi = p / nv, pj = p % nv;
                            // exclude material neighbours
                            int near = 0;
                            for (int k = 0; k < 3; k++) {
                                int vi = tv[k] / nv, vj = tv[k] % nv;
                                int du = pi - vi, dv = pj - vj;
                                if (du * du + dv * dv <= 5) near = 1;
                            }
                            (void)ti; (void)tj;
                            if (!near) pairs.push_back({p, t});
                        }
        }
    };

    for (int i = 0; i < N; i++) { out[3 * i] = x[i].x; out[3 * i + 1] = x[i].y; out[3 * i + 2] = x[i].z; }

    const int nsteps = (nframes - 1) * substeps;
    std::vector<double> lam_e(edges.size()), lam_b(bends.size());
    std::vector<int> active(ncol);
    V3 lo, hi;
    auto bbox = [&]() {
        lo = x[0]; hi = x[0];
        for (int i = 1; i < N; i++) {
            lo.x = std::min(lo.x, x[i].x); lo.y = std::min(lo.y, x[i].y); lo.z = std::min(lo.z, x[i].z);
            hi.x = std::max(hi.x, x[i].x); hi.y = std::max(hi.y, x[i].y); hi.z = std::max(hi.z, x[i].z);
        }
    };
    bbox();

    for (int s = 0; s < nsteps; s++) {
        const double *P0 = poses + (size_t)s * ncol * 12, *P1 = poses + (size_t)(s + 1) * ncol * 12;
        // which colliders can touch the towel at all this step
        int nact = 0;
        for (int c = 0; c < ncol; c++) {
            const double *T = P1 + 12 * c + 9;
            double r = bound[ctype[c]] + thick + margin;
            double dx = std::max({lo.x - T[0], 0.0, T[0] - hi.x});
            double dy = std::max({lo.y - T[1], 0.0, T[1] - hi.y});
            double dz = std::max({lo.z - T[2], 0.0, T[2] - hi.z});
            if (dx * dx + dy * dy + dz * dz < r * r) active[nact++] = c;
        }
        const double damp = std::max(0.0, 1.0 - par[P_DAMP] * dt);
        for (int i = 0; i < N; i++) {
            prev[i] = x[i];
            v[i] = v[i] * damp;
            v[i].z -= par[P_GRAV] * dt;
            x[i] += v[i] * dt;
        }
        std::fill(lam_e.begin(), lam_e.end(), 0.0);
        std::fill(lam_b.begin(), lam_b.end(), 0.0);
        const double idt2 = 1.0 / (dt * dt);
        for (int it = 0; it < iters; it++) {
            const size_t ne = edges.size();
            const bool rev = (s + it) & 1;
            for (size_t kk = 0; kk < ne; kk++) {
                size_t k = rev ? ne - 1 - kk : kk;
                const Edge &e = edges[k];
                V3 d = x[e.i] - x[e.j];
                double l = norm(d);
                if (l < 1e-9) continue;
                double C = l - e.rest, al = e.compliance * idt2;
                double dl = (-C - al * lam_e[k]) / (2 * w + al);
                lam_e[k] += dl;
                V3 g = d * (dl * w / l);
                x[e.i] += g;
                x[e.j] -= g;
            }
            const size_t nb = bends.size();
            for (size_t kk = 0; kk < nb; kk++) {
                size_t k = rev ? nb - 1 - kk : kk;
                const Tri3 &b = bends[k];
                V3 d = x[b.b] - (x[b.a] + x[b.c]) * 0.5;
                double l = norm(d);
                if (l < 1e-9) continue;
                double C = l - b.rest, al = b.compliance * idt2;
                double dl = (-C - al * lam_b[k]) / (1.5 * w + al);
                lam_b[k] += dl;
                V3 g = d * (dl * w / l);
                x[b.b] += g;
                x[b.a] -= g * 0.5;
                x[b.c] -= g * 0.5;
            }
        }
        // self contact (point - triangle)
        if (self_t > 0) {
            if (s % self_every == 0) {
                bool need = false;
                for (int i = 0; i < N && !need; i++) {
                    V3 d = x[i] - built[i];
                    if (dot(d, d) > 0.09 * skin * skin) need = true;
                }
                if (need) rebuild();
            }
            for (const auto &pr : pairs) {
                int p = pr.first;
                const int *t = &tri[3 * pr.second];
                const V3 &a = x[t[0]], &b = x[t[1]], &c = x[t[2]];
                double bw[3];
                closest_bary(x[p], a, b, c, bw);
                V3 q = a * bw[0] + b * bw[1] + c * bw[2];
                V3 d = x[p] - q;
                double d2 = dot(d, d);
                if (d2 > 4 * self_t * self_t) continue;
                // which side was the particle on at the start of the step
                V3 qp = prev[t[0]] * bw[0] + prev[t[1]] * bw[1] + prev[t[2]] * bw[2];
                V3 np = cross(prev[t[1]] - prev[t[0]], prev[t[2]] - prev[t[0]]);
                double side = dot(prev[p] - qp, np) >= 0 ? 1.0 : -1.0;
                V3 n = cross(b - a, c - a);
                double ln = norm(n);
                if (ln < 1e-12) continue;
                n = n * (side / ln);
                double sd = dot(d, n);
                bool interior = bw[0] > 1e-6 && bw[1] > 1e-6 && bw[2] > 1e-6;
                V3 dirn = n;
                double depth;
                if (interior) {
                    depth = self_t - sd;
                } else {
                    double l = std::sqrt(d2);
                    if (l >= self_t || l < 1e-9) continue;
                    dirn = d * (1.0 / l);
                    depth = self_t - l;
                }
                if (depth <= 0 || depth > 2.5 * self_t) continue;
                double wsum = 1.0 + bw[0] * bw[0] + bw[1] * bw[1] + bw[2] * bw[2];
                double k = depth / wsum;
                x[p] += dirn * k;
                for (int m = 0; m < 3; m++) x[t[m]] -= dirn * (k * bw[m]);
                // friction between layers
                V3 rel = (x[p] - prev[p]) - ((x[t[0]] - prev[t[0]]) * bw[0] + (x[t[1]] - prev[t[1]]) * bw[1] + (x[t[2]] - prev[t[2]]) * bw[2]);
                V3 f = friction(rel, dirn, depth, mu_s);
                x[p] += f * (1.0 / wsum);
                for (int m = 0; m < 3; m++) x[t[m]] -= f * (bw[m] / wsum);
            }
        }
        // fingers and gripper bodies (convex, kinematic)
        for (int k = 0; k < nact; k++) {
            int c = active[k];
            const double *R = P1 + 12 * c, *T = R + 9;
            const double *Rp = P0 + 12 * c, *Tp = Rp + 9;
            const double *pl = planes + (size_t)ctype[c] * npl * 4;
            const double br = bound[ctype[c]] + thick;
            for (int i = 0; i < N; i++) {
                V3 d(x[i].x - T[0], x[i].y - T[1], x[i].z - T[2]);
                if (dot(d, d) > br * br) continue;
                V3 q(R[0] * d.x + R[3] * d.y + R[6] * d.z, R[1] * d.x + R[4] * d.y + R[7] * d.z, R[2] * d.x + R[5] * d.y + R[8] * d.z);
                double best = -1e9;
                int bi = -1;
                for (int m = 0; m < npl; m++) {
                    const double *h = pl + 4 * m;
                    double sd = h[0] * q.x + h[1] * q.y + h[2] * q.z - h[3];
                    if (sd > best) { best = sd; bi = m; if (sd >= thick) break; }
                }
                if (best >= thick) continue;
                double depth = thick - best;
                const double *h = pl + 4 * bi;
                V3 n(R[0] * h[0] + R[1] * h[1] + R[2] * h[2], R[3] * h[0] + R[4] * h[1] + R[5] * h[2], R[6] * h[0] + R[7] * h[1] + R[8] * h[2]);
                // where the same material point of the collider was at the start of the step
                V3 was(Rp[0] * q.x + Rp[1] * q.y + Rp[2] * q.z + Tp[0], Rp[3] * q.x + Rp[4] * q.y + Rp[5] * q.z + Tp[1], Rp[6] * q.x + Rp[7] * q.y + Rp[8] * q.z + Tp[2]);
                V3 colmove = x[i] - was;
                x[i] += n * depth;
                V3 rel = (x[i] - n * depth - prev[i]) - colmove;
                x[i] += friction(rel, n, depth, mu_f);
            }
        }
        // table
        for (int i = 0; i < N; i++) {
            double depth = tz + thick - x[i].z;
            if (depth > 0) {
                x[i].z += depth;
                V3 rel = x[i] - prev[i];
                x[i] += friction(rel, V3(0, 0, 1), depth, mu_t);
            }
        }
        for (int i = 0; i < N; i++) v[i] = (x[i] - prev[i]) * (1.0 / dt);
        bbox();
        if ((s + 1) % substeps == 0) {
            double *o = out + (size_t)((s + 1) / substeps) * N * 3;
            for (int i = 0; i < N; i++) { o[3 * i] = x[i].x; o[3 * i + 1] = x[i].y; o[3 * i + 2] = x[i].z; }
        }
    }
}

// Z-buffer rasteriser. v: (nvert,3) pixel coords and camera depth; depth/ids are updated in place.
void raster(int nvert, const float *v, int ntri, const int *f, int W, int H, float *depth, int *ids, int id0) {
    for (int t = 0; t < ntri; t++) {
        const float *a = v + 3 * f[3 * t], *b = v + 3 * f[3 * t + 1], *c = v + 3 * f[3 * t + 2];
        if (a[2] <= 0.02f || b[2] <= 0.02f || c[2] <= 0.02f) continue;
        float area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        if (std::fabs(area) < 1e-9f) continue;
        float inv = 1.0f / area;
        float fx0 = std::min({a[0], b[0], c[0]}), fx1 = std::max({a[0], b[0], c[0]});
        float fy0 = std::min({a[1], b[1], c[1]}), fy1 = std::max({a[1], b[1], c[1]});
        if (fx1 < 0 || fy1 < 0 || fx0 > W - 1 || fy0 > H - 1) continue;
        int x0 = std::max(0, (int)std::ceil(fx0)), x1 = std::min(W - 1, (int)std::floor(fx1));
        int y0 = std::max(0, (int)std::ceil(fy0)), y1 = std::min(H - 1, (int)std::floor(fy1));
        float ia = 1.0f / a[2], ib = 1.0f / b[2], ic = 1.0f / c[2];
        for (int y = y0; y <= y1; y++)
            for (int x = x0; x <= x1; x++) {
                float w0 = ((b[0] - x) * (c[1] - y) - (b[1] - y) * (c[0] - x)) * inv;
                float w1 = ((c[0] - x) * (a[1] - y) - (c[1] - y) * (a[0] - x)) * inv;
                float w2 = 1.0f - w0 - w1;
                if (w0 < -1e-5f || w1 < -1e-5f || w2 < -1e-5f) continue;
                float z = 1.0f / (w0 * ia + w1 * ib + w2 * ic);
                int k = y * W + x;
                if (z < depth[k]) {
                    depth[k] = z;
                    if (ids) ids[k] = id0 + t;
                }
            }
    }
}
}
