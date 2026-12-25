// Rope simulator (extended position-based dynamics, small substeps) and a small triangle rasteriser.
// Forces on the rope: gravity; stretch, bending and twisting of the material (an elastic rod with a material
// frame per segment, after Kugelstadt & Schoemer, "Position and orientation based Cosserat rods", with a rest
// shape that slowly follows the shape the rope is held in); air and internal damping; contact and Coulomb
// friction with the table and the two fingers (convex solids posed by the recorded motion); itself.
// The bead is a mass that slides on the rope between two knots, driven by gravity, the rope's acceleration
// and friction. Nothing here sees the gripper value or decides whether a grasp happens.
//
// build: g++ -O3 -ffast-math -shared -fPIC -o engine.so engine.cpp
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

struct V { double x, y, z; };
static inline V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline V operator*(V a, double s) { return {a.x * s, a.y * s, a.z * s}; }
static inline double dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V cross(V a, V b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static inline double len(V a) { return std::sqrt(dot(a, a)); }

struct Pose { double R[9]; V p; };
static inline V rot(const double *R, V a) { return {R[0] * a.x + R[1] * a.y + R[2] * a.z, R[3] * a.x + R[4] * a.y + R[5] * a.z, R[6] * a.x + R[7] * a.y + R[8] * a.z}; }
static inline V irot(const double *R, V a) { return {R[0] * a.x + R[3] * a.y + R[6] * a.z, R[1] * a.x + R[4] * a.y + R[7] * a.z, R[2] * a.x + R[5] * a.y + R[8] * a.z}; }

// closest point on triangle (Ericson)
static V closest_tri(V p, V a, V b, V c) {
    V ab = b - a, ac = c - a, ap = p - a;
    double d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0 && d2 <= 0) return a;
    V bp = p - b; double d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0 && d4 <= d3) return b;
    double vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) return a + ab * (d1 / (d1 - d3));
    V cp = p - c; double d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0 && d5 <= d6) return c;
    double vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) return a + ac * (d2 / (d2 - d6));
    double va = d3 * d6 - d5 * d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    double den = 1.0 / (va + vb + vc);
    return a + ab * (vb * den) + ac * (vc * den);
}

struct Piece { int body; int p0, np, t0, nt; V centre; double radius; };

// signed distance of a point (body frame) to a convex solid, with outward normal; false if farther than reach
static bool convex_distance(V q, const Piece &pc, const double *planes, const double *tris, double reach, double &d, V &n) {
    V dc = q - pc.centre;
    if (dot(dc, dc) > (pc.radius + reach) * (pc.radius + reach)) return false;
    double best = -1e9; int bi = 0;
    for (int i = 0; i < pc.np; i++) {
        const double *pl = planes + 4 * (pc.p0 + i);
        double s = pl[0] * q.x + pl[1] * q.y + pl[2] * q.z - pl[3];
        if (s > best) { best = s; bi = i; }
    }
    if (best >= reach) return false;
    const double *pl = planes + 4 * (pc.p0 + bi);
    if (best <= 0) { d = best; n = {pl[0], pl[1], pl[2]}; return true; }
    double bd = 1e18; V bc = q;
    for (int i = 0; i < pc.nt; i++) {
        const double *t = tris + 9 * (pc.t0 + i);
        V c = closest_tri(q, {t[0], t[1], t[2]}, {t[3], t[4], t[5]}, {t[6], t[7], t[8]});
        V e = q - c; double dd = dot(e, e);
        if (dd < bd) { bd = dd; bc = c; }
    }
    d = std::sqrt(bd);
    if (d >= reach) return false;
    n = d > 1e-9 ? (q - bc) * (1.0 / d) : V{pl[0], pl[1], pl[2]};
    return true;
}

enum { P_DT, P_NSUB, P_ITERS, P_G, P_MU_TABLE, P_MU_JAW, P_AIR, P_INTERNAL, P_SELF, P_STATIC,
       P_BEAD_U0, P_BEAD_UMIN, P_BEAD_UMAX, P_BEAD_MASS, P_BEAD_RADIUS, P_BEAD_MU, P_BEAD_DRAG, P_JAW_SOFT,
       P_TABLE_SOFT, P_SETTLE, P_TWIST, P_PLAST, P_CREEP, P_SPIN, P_TAUT, P_N };

// unit quaternions: the material frame of every segment (its third axis is the tangent)
struct Q { double w, x, y, z; };
static inline Q operator+(Q a, Q b) { return {a.w + b.w, a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline Q operator*(Q a, double s) { return {a.w * s, a.x * s, a.y * s, a.z * s}; }
static inline Q operator*(Q a, Q b) {
    return {a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z, a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x, a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w};
}
static inline Q conj(Q a) { return {a.w, -a.x, -a.y, -a.z}; }
static inline Q unit(Q a) { return a * (1.0 / std::sqrt(a.w * a.w + a.x * a.x + a.y * a.y + a.z * a.z)); }
static inline V axis3(Q q) { return {2 * (q.x * q.z + q.w * q.y), 2 * (q.y * q.z - q.w * q.x), q.w * q.w - q.x * q.x - q.y * q.y + q.z * q.z}; }
static inline V darboux(Q a, Q b) { Q r = conj(a) * b; double s = r.w < 0 ? -1 : 1; return {s * r.x, s * r.y, s * r.z}; }
// smallest rotation taking unit vector a to unit vector b
static inline Q between(V a, V b) {
    V c = cross(a, b); double d = 1 + dot(a, b);
    if (d < 1e-9) return {0, 1, 0, 0};
    return unit({d, c.x, c.y, c.z});
}

extern "C" int rope_sim(int n, const double *x0, const double *radius, const double *mass, const double *rest,
                        const double *bend, const double *par,
                        int nsample, const double *poses /* nsample*2*12 */,
                        int npiece, const int *piece_info /* body,p0,np,t0,nt */, const double *piece_sphere,
                        const double *planes, const double *tris,
                        int nout, const int *out_sample, double *out_x, double *out_bead) {
    const double dt = par[P_DT];
    const int nsub = (int)par[P_NSUB], iters = (int)par[P_ITERS];
    const double g = par[P_G], mu_t = par[P_MU_TABLE], mu_j = par[P_MU_JAW], stat = par[P_STATIC];
    std::vector<Piece> pieces(npiece);
    for (int i = 0; i < npiece; i++) {
        const int *a = piece_info + 5 * i; const double *s = piece_sphere + 4 * i;
        pieces[i] = {a[0], a[1], a[2], a[3], a[4], {s[0], s[1], s[2]}, s[3]};
    }
    std::vector<V> x(n), xp(n), v(n, V{0, 0, 0}), vold(n);
    std::vector<double> m(n), w(n), arc(n);
    for (int i = 0; i < n; i++) x[i] = {x0[3 * i], x0[3 * i + 1], x0[3 * i + 2]};
    arc[0] = 0;
    for (int i = 1; i < n; i++) arc[i] = arc[i - 1] + rest[i - 1];
    // bead
    double u = par[P_BEAD_U0], du = 0;
    const double umin = par[P_BEAD_UMIN], umax = par[P_BEAD_UMAX], mb = par[P_BEAD_MASS], rb = par[P_BEAD_RADIUS];
    int bi = 0; double bf = 0;
    auto locate = [&]() {
        bi = 0;
        while (bi < n - 2 && arc[bi + 1] < u) bi++;
        bf = std::min(1.0, std::max(0.0, (u - arc[bi]) / rest[bi]));
    };
    locate();
    std::vector<Pose> prev(2), cur(2);
    // elastic rod: segment frames, their rest rotation from one to the next (a share of the lay seen in frame 0)
    std::vector<Q> q(n - 1), qp(n - 1);
    std::vector<V> om(n - 1, V{0, 0, 0}), rest_om(n, V{0, 0, 0}), rlam(n);
    std::vector<double> wq(n - 1), grip(n, 0.0);
    std::vector<int> gripjaw(n, -1);
    {
        auto frames = [&](const std::vector<V> &p, std::vector<Q> &f) {
            V t0 = {0, 0, 1};
            Q acc = {1, 0, 0, 0};
            for (int i = 0; i < n - 1; i++) {
                V e = p[i + 1] - p[i]; V t = e * (1.0 / std::max(len(e), 1e-9));
                acc = unit(between(t0, t) * acc);
                f[i] = acc; t0 = t;
            }
        };
        std::vector<V> flat = x;
        for (int i = 0; i < n; i++) flat[i].z = 0;
        std::vector<Q> f(n - 1);
        frames(flat, f);
        for (int i = 1; i < n - 1; i++) rest_om[i] = darboux(f[i - 1], f[i]);
        for (int pass = 0; pass < 2; pass++) {
            std::vector<V> a = rest_om;
            for (int i = 2; i < n - 2; i++) rest_om[i] = a[i] * 0.5 + (a[i - 1] + a[i + 1]) * 0.25;
        }
        for (int i = 1; i < n - 1; i++) { rest_om[i] = rest_om[i] * par[P_PLAST]; rest_om[i].z = 0; }
        frames(x, q);
        for (int i = 0; i < n - 1; i++) wq[i] = 1.0 / (std::max(mass[i], mass[i + 1]) * rest[i] * rest[i]);
    }
    auto pose_at = [&](int s, double f, int body) {
        const double *a = poses + (s * 2 + body) * 12, *b = poses + (std::min(s + 1, nsample - 1) * 2 + body) * 12;
        Pose P;
        for (int k = 0; k < 9; k++) P.R[k] = a[k] + f * (b[k] - a[k]);
        P.p = {a[9] + f * (b[9] - a[9]), a[10] + f * (b[10] - a[10]), a[11] + f * (b[11] - a[11])};
        return P;
    };
    for (int b = 0; b < 2; b++) cur[b] = pose_at(0, 0, b);

    int no = 0;
    auto record = [&](int s) {
        while (no < nout && out_sample[no] == s) {
            for (int i = 0; i < n; i++) { out_x[(no * n + i) * 3] = x[i].x; out_x[(no * n + i) * 3 + 1] = x[i].y; out_x[(no * n + i) * 3 + 2] = x[i].z; }
            out_bead[no] = u;
            no++;
        }
    };
    record(0);

    // jaw contact of a sphere of radius r at position q; returns correction (normal + friction)
    int touched = 0;
    auto jaw_contact = [&](V q, V qprev, double r, V &corr) -> bool {
        V sum = {0, 0, 0}, fr = {0, 0, 0}; int nc = 0; double maxd = 0;
        for (int b = 0; b < 2; b++) {
            V ql = irot(cur[b].R, q - cur[b].p);
            double pen = 0; V nl{0, 0, 0};
            for (const Piece &pc : pieces) {
                if (pc.body != b) continue;
                double d; V nn;
                if (convex_distance(ql, pc, planes, tris, r, d, nn) && r - d > pen) { pen = r - d; nl = nn; }
            }
            if (pen <= 0) continue;
            V nw = rot(cur[b].R, nl);
            if (pen > maxd) touched = b;
            double push = pen * par[P_JAW_SOFT];
            sum = sum + nw * push;
            // motion of the finger surface under the contact point during this substep
            V was = prev[b].p + rot(prev[b].R, ql);
            V rel = (q - qprev) - (q - was);
            V t = rel - nw * dot(rel, nw);
            double tl = len(t);
            if (tl > 0) {
                double lim = mu_j * push;                 // Coulomb: in proportion to the normal correction
                double k = tl <= stat * lim ? 1.0 : std::min(1.0, lim / tl);
                fr = fr + t * (-k);
            }
            nc++; maxd = std::max(maxd, pen);
        }
        if (!nc) return false;
        corr = sum + fr * (1.0 / nc);
        return true;
    };

    auto lengths = [&](int order) {
        for (int k = 0; k < n - 1; k++) {
            int i = (order & 1) ? n - 2 - k : k;
            V e = x[i + 1] - x[i]; double l = len(e);
            if (l < 1e-9) continue;
            V c = e * ((l - rest[i]) / l / (w[i] + w[i + 1]));
            x[i] = x[i] + c * w[i];
            x[i + 1] = x[i + 1] - c * w[i + 1];
        }
    };

    for (int s = 0; s < nsample - 1; s++) {
        for (int sub = 0; sub < nsub; sub++) {
            double f = double(sub + 1) / nsub;
            prev = cur;
            for (int b = 0; b < 2; b++) cur[b] = pose_at(s, f, b);
            // masses with the bead shared between its two neighbours
            for (int i = 0; i < n; i++) m[i] = mass[i];
            m[bi] += mb * (1 - bf); m[bi + 1] += mb * bf;
            for (int i = 0; i < n; i++) w[i] = 1.0 / m[i];
            vold = v;
            for (int i = 0; i < n; i++) {
                v[i].z -= g * dt;
                xp[i] = x[i];
                x[i] = x[i] + v[i] * dt;
            }
            for (int i = 0; i < n - 1; i++) {
                qp[i] = q[i];
                q[i] = unit(q[i] + (Q{0, om[i].x, om[i].y, om[i].z} * q[i]) * (0.5 * dt));
            }
            std::fill(rlam.begin(), rlam.end(), V{0, 0, 0});
            std::fill(grip.begin(), grip.end(), 0.0);
            for (int it = 0; it < iters; it++) {
                // bending and twisting: rotation from one segment frame to the next against its rest value
                for (int k = 1; k < n - 1; k++) {
                    int i = ((it + sub) & 1) ? n - 1 - k : k;
                    double ab = bend[i] / (dt * dt), at = ab * par[P_TWIST];
                    V C = darboux(q[i - 1], q[i]) - rest_om[i];
                    double W = wq[i - 1] + wq[i];
                    V dl = {(-C.x - ab * rlam[i].x) / (W + ab), (-C.y - ab * rlam[i].y) / (W + ab), (-C.z - at * rlam[i].z) / (W + at)};
                    rlam[i] = rlam[i] + dl;
                    Q d = {0, dl.x, dl.y, dl.z};
                    Q a = q[i - 1], b = q[i];
                    q[i - 1] = unit(a + (b * d) * (-wq[i - 1]));
                    q[i] = unit(b + (a * d) * wq[i]);
                }
                // stretch and shear: the segment follows the third axis of its frame
                for (int k = 0; k < n - 1; k++) {
                    int i = ((it + sub) & 1) ? n - 2 - k : k;
                    double l = rest[i];
                    V C = (x[i + 1] - x[i]) * (1.0 / l) - axis3(q[i]);
                    V gm = C * (1.0 / ((w[i] + w[i + 1]) / l + 4 * wq[i] * l));
                    x[i] = x[i] + gm * w[i];
                    x[i + 1] = x[i + 1] - gm * w[i + 1];
                    Q c = Q{0, gm.x, gm.y, gm.z} * (q[i] * Q{0, 0, 0, -1});
                    q[i] = unit(q[i] + c * (2 * wq[i] * l));
                }
                // the cord does not stretch (the constraint above mostly turns the frames, which cannot change a length)
                lengths(it + sub);
                // rope against itself
                if (par[P_SELF] > 0) {
                    for (int i = 0; i < n; i++)
                        for (int j = i + 5; j < n; j++) {
                            V e = x[j] - x[i]; double mind = (radius[i] + radius[j]) * par[P_SELF];
                            double d2 = dot(e, e);
                            if (d2 >= mind * mind || d2 < 1e-12) continue;
                            double d = std::sqrt(d2);
                            V c = e * ((mind - d) / d / (w[i] + w[j]));
                            x[i] = x[i] - c * w[i];
                            x[j] = x[j] + c * w[j];
                        }
                }
                // fingers
                for (int i = 0; i < n; i++) {
                    V c;
                    if (jaw_contact(x[i], xp[i], radius[i], c)) {
                        x[i] = x[i] + c;
                        if (len(c) > grip[i]) { grip[i] = len(c); gripjaw[i] = touched; }
                    }
                }
                if (mb > 0) {
                    V q = x[bi] * (1 - bf) + x[bi + 1] * bf, qp = xp[bi] * (1 - bf) + xp[bi + 1] * bf, c;
                    if (jaw_contact(q, qp, rb, c)) {
                        double k = 1.0 / ((1 - bf) * (1 - bf) + bf * bf);
                        x[bi] = x[bi] + c * ((1 - bf) * k);
                        x[bi + 1] = x[bi + 1] + c * (bf * k);
                    }
                }
                // table (z = 0)
                auto table = [&](V q, V qp, double r, V &c) -> bool {
                    double pen = r - q.z;
                    if (pen <= 0) return false;
                    c = {0, 0, std::min(pen, 0.0005) * par[P_TABLE_SOFT]};
                    V t = {q.x - qp.x, q.y - qp.y, 0};
                    double tl = len(t);
                    if (tl > 0) {
                        double lim = mu_t * c.z;
                        double k = tl <= stat * lim ? 1.0 : std::min(1.0, lim / tl);
                        c = c - t * k;
                    }
                    return true;
                };
                for (int i = 0; i < n; i++) {
                    V c;
                    if (table(x[i], xp[i], radius[i], c)) x[i] = x[i] + c;
                }
                if (mb > 0) {
                    V q = x[bi] * (1 - bf) + x[bi + 1] * bf, qp = xp[bi] * (1 - bf) + xp[bi + 1] * bf, c;
                    if (table(q, qp, rb, c)) {
                        double k = 1.0 / ((1 - bf) * (1 - bf) + bf * bf);
                        x[bi] = x[bi] + c * ((1 - bf) * k);
                        x[bi + 1] = x[bi + 1] + c * (bf * k);
                    }
                }
            }
            // contacts were applied last: give the length the final word
            for (int k = 0; k < (int)par[P_TAUT]; k++) lengths(k);
            // friction torque of the fingers about the rope's own axis
            for (int i = 0; i < n - 1; i++) {
                int a = grip[i] >= grip[i + 1] ? i : i + 1;
                if (grip[a] <= 0) continue;
                int b = gripjaw[a];
                const double *R1 = cur[b].R, *R0 = prev[b].R;
                auto D = [&](int r, int c) { return R1[3 * r] * R0[3 * c] + R1[3 * r + 1] * R0[3 * c + 1] + R1[3 * r + 2] * R0[3 * c + 2]; };
                V jaw = {0.5 * (D(2, 1) - D(1, 2)), 0.5 * (D(0, 2) - D(2, 0)), 0.5 * (D(1, 0) - D(0, 1))};
                Q r = q[i] * conj(qp[i]);
                V seg = V{r.x, r.y, r.z} * (r.w < 0 ? -2.0 : 2.0);
                V t = axis3(q[i]);
                double rel = dot(seg - jaw, t), lim = par[P_SPIN] * grip[a] / radius[a];
                double c = -std::max(-lim, std::min(lim, rel));
                V d = t * c;
                q[i] = unit(q[i] + (Q{0, d.x, d.y, d.z} * q[i]) * 0.5);
            }
            for (int i = 0; i < n - 1; i++) {
                Q r = q[i] * conj(qp[i]);
                om[i] = V{r.x, r.y, r.z} * ((r.w < 0 ? -2.0 : 2.0) / dt);
                double s2 = dot(om[i], om[i]);
                if (s2 > 3600.0) om[i] = om[i] * (60.0 / std::sqrt(s2));
                om[i] = om[i] * std::max(0.0, 1.0 - 20.0 * dt);
            }
            double k = std::min(0.24, par[P_INTERNAL] * dt);
            for (int i = 0; i < n - 2; i++) {
                V d = (om[i + 1] - om[i]) * (0.5 * k);
                om[i] = om[i] + d; om[i + 1] = om[i + 1] - d;
            }
            // the rope slowly takes the shape it is held in
            if (par[P_CREEP] > 0)
                for (int i = 1; i < n - 1; i++) {
                    V d = darboux(q[i - 1], q[i]) - rest_om[i];
                    d.z = 0;
                    rest_om[i] = rest_om[i] + d * std::min(0.1, par[P_CREEP] * dt);
                }
            double air = std::max(0.0, 1.0 - par[P_AIR] * dt);
            for (int i = 0; i < n; i++) {
                v[i] = (x[i] - xp[i]) * (air / dt);
                double s2 = dot(v[i], v[i]);
                if (s2 > 1.44) v[i] = v[i] * (1.2 / std::sqrt(s2));
                // pushing out of the table must not throw the rope into the air
                if (x[i].z < radius[i] + 1e-4 && v[i].z > 0.03) v[i].z = 0.03;
            }
            if (mb > 0 && x[bi].z * (1 - bf) + x[bi + 1].z * bf < rb + 1e-4) {
                v[bi].z = std::min(v[bi].z, 0.03);
                v[bi + 1].z = std::min(v[bi + 1].z, 0.03);
            }
            // acceleration of the rope where the bead sits (for the bead below)
            V ab = ((v[bi] * (1 - bf) + v[bi + 1] * bf) - (vold[bi] * (1 - bf) + vold[bi + 1] * bf)) * (1.0 / dt);
            // internal friction of the rope: damp relative velocity of neighbours, momentum conserved
            {
                double k = std::min(0.24, par[P_INTERNAL] * dt);
                for (int i = 0; i < n - 1; i++) {
                    V d = (v[i + 1] - v[i]) * k;
                    double s1 = m[i + 1] / (m[i] + m[i + 1]);
                    v[i] = v[i] + d * s1;
                    v[i + 1] = v[i + 1] - d * (1 - s1);
                }
            }
            // the start state is at rest: no velocity while small constraint errors of the start work out
            if (s * nsub + sub < par[P_SETTLE]) {
                for (int i = 0; i < n; i++) v[i] = {0, 0, 0};
                for (int i = 0; i < n - 1; i++) om[i] = {0, 0, 0};
                ab = {0, 0, 0};
                du = 0;
            }
            // bead sliding along the rope
            if (mb > 0) {
                double am = len(ab);
                if (am > 30.0) ab = ab * (30.0 / am);
                V e = x[bi + 1] - x[bi]; double l = len(e);
                if (l > 1e-9) {
                    V t = e * (1.0 / l);
                    V a = V{0, 0, -g} - ab;                  // apparent gravity at the bead
                    double at = dot(a, t);
                    V an = a - t * at;
                    double fric = par[P_BEAD_MU] * len(an) + par[P_BEAD_DRAG];
                    if (du == 0) {
                        if (std::fabs(at) > fric) du = (at - (at > 0 ? fric : -fric)) * dt;
                    } else {
                        double nv = du + (at - (du > 0 ? fric : -fric)) * dt;
                        du = (nv * du <= 0 && std::fabs(at) <= fric) ? 0 : nv;
                    }
                    u += du * dt;
                    if (u <= umin) { u = umin; du = 0; }
                    if (u >= umax) { u = umax; du = 0; }
                    locate();
                }
            }
        }
        record(s + 1);
    }
    return no;
}

// ---------------------------------------------------------------------------------------- rasteriser
// triangles with vertices already in pixel coordinates (u, v, depth); flat colour per triangle.
extern "C" void raster(int W, int H, int ntri, const double *uvz /* ntri*9 */, const uint8_t *colour /* ntri*3 */,
                       const int32_t *ids, float *depth, uint8_t *image, int32_t *idmap) {
    for (int t = 0; t < ntri; t++) {
        const double *a = uvz + 9 * t, *b = a + 3, *c = a + 6;
        if (a[2] <= 0.01 || b[2] <= 0.01 || c[2] <= 0.01) continue;
        double area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        if (std::fabs(area) < 1e-12) continue;
        double x0 = std::min({a[0], b[0], c[0]}), x1 = std::max({a[0], b[0], c[0]});
        double y0 = std::min({a[1], b[1], c[1]}), y1 = std::max({a[1], b[1], c[1]});
        if (x1 < 0 || y1 < 0 || x0 > W - 1 || y0 > H - 1) continue;
        int ix0 = std::max(0, (int)std::ceil(x0)), ix1 = std::min(W - 1, (int)std::floor(x1));
        int iy0 = std::max(0, (int)std::ceil(y0)), iy1 = std::min(H - 1, (int)std::floor(y1));
        double ia = 1.0 / area, za = 1.0 / a[2], zb = 1.0 / b[2], zc = 1.0 / c[2];
        for (int y = iy0; y <= iy1; y++)
            for (int x = ix0; x <= ix1; x++) {
                double w0 = ((b[0] - x) * (c[1] - y) - (b[1] - y) * (c[0] - x)) * ia;
                double w1 = ((c[0] - x) * (a[1] - y) - (c[1] - y) * (a[0] - x)) * ia;
                double w2 = 1 - w0 - w1;
                if (w0 < -1e-9 || w1 < -1e-9 || w2 < -1e-9) continue;
                float z = (float)(1.0 / (w0 * za + w1 * zb + w2 * zc));
                int i = y * W + x;
                if (z < depth[i]) {
                    depth[i] = z;
                    if (image) std::memcpy(image + 3 * i, colour + 3 * t, 3);
                    if (idmap) idmap[i] = ids[t];
                }
            }
    }
}
