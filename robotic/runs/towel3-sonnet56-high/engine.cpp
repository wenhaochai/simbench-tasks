// Cloth simulator (XPBD, small substeps) and a small z-buffer rasteriser.
// The only things that move the cloth: gravity, air drag, its own stretch/shear/bend constraints,
// and contact + Coulomb friction against the table, itself and the (kinematic) robot boxes.
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <algorithm>
#include <vector>

namespace {
typedef float real;
struct V { real x, y, z; V() : x(0), y(0), z(0) {} V(double a, double b, double c) : x((real)a), y((real)b), z((real)c) {} };
inline V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V operator*(real s, V a) { return {s * a.x, s * a.y, s * a.z}; }
inline real dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline real norm(V a) { return std::sqrt(dot(a, a)); }

struct Box { V c; real R[9]; V h; };  // R row-major, columns are the box axes in world
inline V toLocal(const Box& b, V p) {
    V d = p - b.c;
    return {b.R[0] * d.x + b.R[3] * d.y + b.R[6] * d.z, b.R[1] * d.x + b.R[4] * d.y + b.R[7] * d.z,
            b.R[2] * d.x + b.R[5] * d.y + b.R[8] * d.z};
}
inline V rot(const Box& b, V q) {
    return {b.R[0] * q.x + b.R[1] * q.y + b.R[2] * q.z, b.R[3] * q.x + b.R[4] * q.y + b.R[5] * q.z,
            b.R[6] * q.x + b.R[7] * q.y + b.R[8] * q.z};
}
}  // namespace

extern "C" {

// par: 0 table z, 1 particle radius over table/robot, 2 self distance, 3 mu table, 4 mu self,
//      5 mu robot, 6 air damping (1/s), 7 gravity, 8 rounding radius of robot boxes, 9 solver iterations
// cons: (m,2) indices; rest (m); comp (m) compliance in m/N; mass per particle in `mass`
// boxes: (nsamp, nbox, 15) = centre(3), rotation(9), half sizes(3); sample s is at frame s/spf
// out: (nframes, n, 3)
int simulate(int n, const double* pos0, const double* mass, int m, const int* cidx, const double* rest,
             const double* comp, int nbox, int nsamp, const double* boxes, const double* boxmu, int spf,
             int nframes, int substeps, double fps, const double* par, const int* excl_start,
             const int* excl, double* out) {
    const double zt = par[0], rad = par[1], dself = par[2], muT = par[3], muS = par[4], muR = par[5],
                 damp = par[6], grav = par[7], round_r = par[8];
    const int iters = std::max(1, (int)par[9]);
    const double h = 1.0 / (fps * substeps);
    std::vector<V> p(n), q(n), v(n);
    std::vector<real> w(n);
    for (int i = 0; i < n; i++) {
        p[i] = {pos0[3 * i], pos0[3 * i + 1], pos0[3 * i + 2]};
        w[i] = 1.0 / mass[i];
    }
    std::vector<real> alpha(m), lam(m), restf(m);
    for (int k = 0; k < m; k++) {
        alpha[k] = (real)(comp[k] / (h * h));
        restf[k] = (real)rest[k];
    }

    // self collision: hashed grid, neighbour pairs refreshed when something moved too far
    const double margin = std::max(0.6 * dself, 0.003);
    const double cell = dself + margin;
    const int HS = 1 << 14;
    std::vector<int> head(HS), nxt(n);
    std::vector<std::pair<int, int>> pairs;
    std::vector<V> built(n, {1e9, 1e9, 1e9});
    auto hsh = [&](int a, int b, int c) {
        return (int)(((uint32_t)a * 73856093u ^ (uint32_t)b * 19349663u ^ (uint32_t)c * 83492791u) & (HS - 1));
    };
    auto rebuild = [&]() {
        std::fill(head.begin(), head.end(), -1);
        pairs.clear();
        for (int i = 0; i < n; i++) {
            int cx = (int)std::floor(p[i].x / cell), cy = (int)std::floor(p[i].y / cell),
                cz = (int)std::floor(p[i].z / cell);
            int seen[27], ns = 0;
            for (int dx = -1; dx <= 1; dx++)
                for (int dy = -1; dy <= 1; dy++)
                    for (int dz = -1; dz <= 1; dz++) {
                        int H = hsh(cx + dx, cy + dy, cz + dz);
                        bool dup = false;
                        for (int s = 0; s < ns; s++) dup |= seen[s] == H;
                        if (dup) continue;
                        seen[ns++] = H;
                        for (int j = head[H]; j >= 0; j = nxt[j]) {
                            V d = p[i] - p[j];
                            if (dot(d, d) >= cell * cell) continue;
                            bool ex = false;
                            for (int e = excl_start[i]; e < excl_start[i + 1]; e++)
                                if (excl[e] == j) { ex = true; break; }
                            if (!ex) pairs.push_back({i, j});
                        }
                    }
            int H = hsh(cx, cy, cz);
            nxt[i] = head[H];
            head[H] = i;
            built[i] = p[i];
        }
    };

    std::vector<Box> cur(nbox), prv(nbox);
    auto boxAt = [&](double frame, std::vector<Box>& B) {
        double s = frame * spf;
        if (s < 0) s = 0;
        int i0 = (int)s;
        if (i0 > nsamp - 2) i0 = nsamp - 2;
        double f = s - i0;
        if (f > 1) f = 1;
        for (int b = 0; b < nbox; b++) {
            const double* a0 = boxes + (size_t)(i0 * nbox + b) * 15;
            const double* a1 = a0 + (size_t)nbox * 15;
            double t[15];
            for (int k = 0; k < 15; k++) t[k] = a0[k] + f * (a1[k] - a0[k]);
            B[b].c = {t[0], t[1], t[2]};
            for (int k = 0; k < 9; k++) B[b].R[k] = t[3 + k];
            B[b].h = {t[12], t[13], t[14]};
        }
    };
    boxAt(0, cur);
    auto store = [&](int fr) {
        double* o = out + (size_t)fr * n * 3;
        for (int i = 0; i < n; i++) {
            o[3 * i] = p[i].x;
            o[3 * i + 1] = p[i].y;
            o[3 * i + 2] = p[i].z;
        }
    };
    store(0);
    // sleeping: a cloth at rest with no robot part nearby has no unbalanced force on it
    auto robotNear = [&](int fr) {
        double lo[3] = {1e9, 1e9, 1e9}, hi[3] = {-1e9, -1e9, -1e9};
        for (int i = 0; i < n; i++) {
            const double c[3] = {p[i].x, p[i].y, p[i].z};
            for (int a = 0; a < 3; a++) {
                lo[a] = std::min(lo[a], c[a]);
                hi[a] = std::max(hi[a], c[a]);
            }
        }
        const int s0 = std::max(0, (fr - 1) * spf), s1 = std::min(nsamp - 1, fr * spf);
        for (int s = s0; s <= s1; s++)
            for (int b = 0; b < nbox; b++) {
                const double* a0 = boxes + (size_t)(s * nbox + b) * 15;
                const double r = std::sqrt(a0[12] * a0[12] + a0[13] * a0[13] + a0[14] * a0[14]) + 0.02;
                bool near = true;
                for (int a = 0; a < 3; a++) near &= a0[a] > lo[a] - r && a0[a] < hi[a] + r;
                if (near) return true;
            }
        return false;
    };
    int quiet = 0;

    for (int fr = 1; fr < nframes; fr++) {
        if (quiet >= 3 && !robotNear(fr)) {
            boxAt(fr, cur);
            std::fill(v.begin(), v.end(), V());
            store(fr);
            continue;
        }
        for (int ss = 1; ss <= substeps; ss++) {
            const double frame = fr - 1 + (double)ss / substeps;
            prv = cur;
            boxAt(frame, cur);
            const double decay = std::max(0.0, 1.0 - damp * h);
            for (int i = 0; i < n; i++) {
                v[i].z -= grav * h;
                v[i] = decay * v[i];
                q[i] = p[i];
                p[i] = p[i] + h * v[i];
            }
            std::fill(lam.begin(), lam.end(), (real)0);
            for (int it = 0; it < iters; it++) {
                const bool back = ((ss + it) & 1);
                for (int kk = 0; kk < m; kk++) {
                    const int k = back ? m - 1 - kk : kk;
                    const int i = cidx[2 * k], j = cidx[2 * k + 1];
                    V d = p[i] - p[j];
                    const real l2 = dot(d, d);
                    if (l2 < 1e-14f) continue;
                    const real l = std::sqrt(l2);
                    const real C = l - restf[k];
                    const real dl = (-C - alpha[k] * lam[k]) / (w[i] + w[j] + alpha[k]);
                    lam[k] += dl;
                    const V g = (dl / l) * d;
                    p[i] = p[i] + w[i] * g;
                    p[j] = p[j] - w[j] * g;
                }
            }
            // self contact
            if (dself > 0) {
                double moved = 0;
                for (int i = 0; i < n; i++) {
                    V d = p[i] - built[i];
                    moved = std::max(moved, (double)dot(d, d));
                }
                if (moved > 0.25 * margin * margin) rebuild();
                for (auto& pr : pairs) {
                    const int i = pr.first, j = pr.second;
                    V d = p[i] - p[j];
                    const double l2 = dot(d, d);
                    if (l2 >= dself * dself || l2 < 1e-14) continue;
                    const double l = std::sqrt(l2), depth = dself - l;
                    const V nn = (1.0 / l) * d;
                    p[i] = p[i] + (0.5 * depth) * nn;
                    p[j] = p[j] - (0.5 * depth) * nn;
                    V rel = (p[i] - q[i]) - (p[j] - q[j]);
                    rel = rel - dot(rel, nn) * nn;
                    const double rl = norm(rel);
                    if (rl > 1e-12) {
                        const double s = std::min(1.0, muS * depth / rl);
                        p[i] = p[i] - (0.5 * s) * rel;
                        p[j] = p[j] + (0.5 * s) * rel;
                    }
                }
            }
            // robot contact (the robot is kinematic: it is never pushed back)
            for (int b = 0; b < nbox; b++) {
                const Box& B = cur[b];
                const V hh = B.h;
                const double R = rad + round_r;
                const double bound = norm(hh) + R;
                const double mu = boxmu[b] * muR;
                for (int i = 0; i < n; i++) {
                    V d0 = p[i] - B.c;
                    if (std::fabs(d0.x) > bound || std::fabs(d0.y) > bound || std::fabs(d0.z) > bound) continue;
                    V l = toLocal(B, p[i]);
                    V cl = {std::max(-hh.x, std::min(hh.x, l.x)), std::max(-hh.y, std::min(hh.y, l.y)),
                            std::max(-hh.z, std::min(hh.z, l.z))};
                    V e = l - cl;
                    double e2 = dot(e, e), depth;
                    V nw;
                    if (e2 > 1e-14) {
                        if (e2 >= R * R) continue;
                        double el = std::sqrt(e2);
                        depth = R - el;
                        nw = rot(B, (1.0 / el) * e);
                        if (nw.z < 0 && p[i].z + depth * nw.z < zt + rad) {
                            // the table is in the way: leave sideways instead
                            double hl = std::sqrt(nw.x * nw.x + nw.y * nw.y);
                            if (hl > 1e-6) { depth *= std::min(1.0, hl * 2); nw = {nw.x / hl, nw.y / hl, 0}; }
                        }
                    } else {
                        const double lc[3] = {l.x, l.y, l.z}, hc[3] = {hh.x, hh.y, hh.z};
                        double best = 1e18;
                        V bn = {0, 0, 1};
                        double bd = 0;
                        for (int a = 0; a < 3; a++)
                            for (int sg = -1; sg <= 1; sg += 2) {
                                const double dd = hc[a] - sg * lc[a] + R;
                                V an = {sg * B.R[a], sg * B.R[3 + a], sg * B.R[6 + a]};
                                double cost = dd;
                                if (p[i].z + dd * an.z < zt + rad - 1e-4) cost += 1.0;  // would end inside the table
                                if (cost < best) { best = cost; bn = an; bd = dd; }
                            }
                        depth = bd;
                        nw = bn;
                    }
                    p[i] = p[i] + depth * nw;
                    // friction relative to the moving surface point
                    V lq = toLocal(B, p[i]);
                    V sc = B.c + rot(B, lq), sp = prv[b].c + rot(prv[b], lq);
                    V rel = (p[i] - q[i]) - (sc - sp);
                    rel = rel - dot(rel, nw) * nw;
                    const double rl = norm(rel);
                    if (rl > 1e-12) {
                        const double s = std::min(1.0, mu * depth / rl);
                        p[i] = p[i] - s * rel;
                    }
                }
            }
            // table
            for (int i = 0; i < n; i++) {
                const double depth = zt + rad - p[i].z;
                if (depth <= 0) continue;
                p[i].z = zt + rad;
                double dx = p[i].x - q[i].x, dy = p[i].y - q[i].y;
                const double rl = std::sqrt(dx * dx + dy * dy);
                if (rl > 1e-12) {
                    const double s = std::min(1.0, muT * depth / rl);
                    p[i].x -= s * dx;
                    p[i].y -= s * dy;
                }
            }
            for (int i = 0; i < n; i++) {
                v[i] = (1.0 / h) * (p[i] - q[i]);
                const double sp = dot(v[i], v[i]);
                if (sp > 9.0) v[i] = (3.0 / std::sqrt(sp)) * v[i];
            }
        }
        double vmax = 0;
        for (int i = 0; i < n; i++) vmax = std::max(vmax, (double)dot(v[i], v[i]));
        quiet = vmax < 0.004 * 0.004 ? quiet + 1 : 0;
        store(fr);
        if (!std::isfinite(p[0].x)) return 1;
    }
    return 0;
}

// Rasterise triangles given in image coordinates with depth.
// xyz: (nt,3,3) = u, v, depth per corner. col: (nt,3,3) colour per corner (already shaded).
// uv: (nt,3,2) texture coordinates, used where texflag[t] != 0 (colour then multiplies the texel/255).
// image (H,W,3) float, zbuf (H,W) float, idbuf (H,W) int are updated in place.
void raster(int nt, const double* xyz, const double* col, const double* uv, const int* texflag,
            const int* ids, int W, int H, const float* tex, int TW, int TH, float* image, float* zbuf,
            int* idbuf) {
    for (int t = 0; t < nt; t++) {
        const double* a = xyz + 9 * t;
        const double x0 = a[0], y0 = a[1], z0 = a[2], x1 = a[3], y1 = a[4], z1 = a[5], x2 = a[6], y2 = a[7], z2 = a[8];
        if (z0 < 0.03 || z1 < 0.03 || z2 < 0.03) continue;
        const double area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
        if (std::fabs(area) < 1e-9) continue;
        const int ux0 = std::max(0, (int)std::floor(std::min({x0, x1, x2})));
        const int ux1 = std::min(W - 1, (int)std::ceil(std::max({x0, x1, x2})));
        const int vy0 = std::max(0, (int)std::floor(std::min({y0, y1, y2})));
        const int vy1 = std::min(H - 1, (int)std::ceil(std::max({y0, y1, y2})));
        const double ia = 1.0 / area, iz0 = 1 / z0, iz1 = 1 / z1, iz2 = 1 / z2;
        for (int y = vy0; y <= vy1; y++) {
            for (int x = ux0; x <= ux1; x++) {
                const double px = x, py = y;
                double b0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) * ia;
                double b1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) * ia;
                double b2 = 1 - b0 - b1;
                if (b0 < -1e-9 || b1 < -1e-9 || b2 < -1e-9) continue;
                const double iz = b0 * iz0 + b1 * iz1 + b2 * iz2;
                const double z = 1 / iz;
                const size_t k = (size_t)y * W + x;
                if (z >= zbuf[k]) continue;
                zbuf[k] = (float)z;
                idbuf[k] = ids[t];
                if (!image) continue;
                const double c0 = b0 * iz0 * z, c1 = b1 * iz1 * z, c2 = b2 * iz2 * z;
                double rgb[3];
                for (int c = 0; c < 3; c++)
                    rgb[c] = c0 * col[9 * t + c] + c1 * col[9 * t + 3 + c] + c2 * col[9 * t + 6 + c];
                if (texflag[t]) {
                    double tu = c0 * uv[6 * t] + c1 * uv[6 * t + 2] + c2 * uv[6 * t + 4];
                    double tv = c0 * uv[6 * t + 1] + c1 * uv[6 * t + 3] + c2 * uv[6 * t + 5];
                    tu = std::max(0.0, std::min(TW - 1.001, tu));
                    tv = std::max(0.0, std::min(TH - 1.001, tv));
                    const int iu = (int)tu, iv = (int)tv;
                    const double fu = tu - iu, fv = tv - iv;
                    for (int c = 0; c < 3; c++) {
                        const float* T = tex + ((size_t)iv * TW + iu) * 3 + c;
                        const double s = (1 - fv) * ((1 - fu) * T[0] + fu * T[3]) +
                                         fv * ((1 - fu) * T[3 * TW] + fu * T[3 * TW + 3]);
                        rgb[c] *= s / 255.0;
                    }
                }
                for (int c = 0; c < 3; c++) image[3 * k + c] = (float)rgb[c];
            }
        }
    }
}
}
