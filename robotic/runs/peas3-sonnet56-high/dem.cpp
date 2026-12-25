// Discrete-element simulation of dried peas (soft spheres) against thick triangle meshes.
// Every motion of a grain comes from gravity and contact forces computed here:
//   normal spring-dashpot, tangential spring with Coulomb friction, against other grains,
//   static container triangles, the table plane and the moving scoop triangles.
// Grains are non-rotating (flat split peas hardly roll).
// To save time, grains at rest on something are put to sleep (not integrated; they keep their place)
// and are woken when a fast grain hits them, when the moving body comes close, when a grain they rest
// on moves away, and all together every few seconds.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

struct V3 {
    float x, y, z;
    V3() : x(0), y(0), z(0) {}
    V3(float a, float b, float c) : x(a), y(b), z(c) {}
    V3 operator+(const V3 &o) const { return {x + o.x, y + o.y, z + o.z}; }
    V3 operator-(const V3 &o) const { return {x - o.x, y - o.y, z - o.z}; }
    V3 operator*(float s) const { return {x * s, y * s, z * s}; }
    V3 &operator+=(const V3 &o) { x += o.x; y += o.y; z += o.z; return *this; }
    V3 &operator-=(const V3 &o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
};
static inline float dot(const V3 &a, const V3 &b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V3 cross(const V3 &a, const V3 &b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static inline float len(const V3 &a) { return std::sqrt(dot(a, a)); }

struct Params {
    float dt, kn, zeta, kt_ratio;
    float mu_pp, mu_scoop, mu_box, mu_tray;
    float mu_table, v_sleep, t_sleep, v_wake;
    float skin, fmax, scoop_th, wall_th;
    float table_z, wake_margin, resettle_period;
    float gravity, density, k_wall_ratio, roll_damp;
    float flat;  // short/long axis of the oblate grain (short axis stays vertical)
    float table_x0, table_x1, table_y0, table_y1;  // extent of the table top
};

// closest point on triangle (Ericson); returns barycentric weights
static inline V3 closest_tri(const V3 &p, const V3 &a, const V3 &b, const V3 &c, float &u, float &v, float &w) {
    V3 ab = b - a, ac = c - a, ap = p - a;
    float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0 && d2 <= 0) { u = 1; v = w = 0; return a; }
    V3 bp = p - b;
    float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0 && d4 <= d3) { v = 1; u = w = 0; return b; }
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) { v = d1 / (d1 - d3); u = 1 - v; w = 0; return a + ab * v; }
    V3 cp = p - c;
    float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0 && d5 <= d6) { w = 1; u = v = 0; return c; }
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) { w = d2 / (d2 - d6); u = 1 - w; v = 0; return a + ac * w; }
    float va = d3 * d6 - d5 * d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6)); v = 1 - w; u = 0; return b + (c - b) * w;
    }
    float den = 1.f / (va + vb + vc);
    v = vb * den; w = vc * den; u = 1 - v - w;
    return a + ab * v + ac * w;
}

static const int MAXNB = 32, MAXWC = 6;
struct Nb { int j; V3 xi; };
struct WallC { int tri; float side; V3 xi; };
struct Tri { V3 a, b, c, n, lo, hi; int body; };

struct Sim {
    Params P;
    int n;
    std::vector<V3> x, v, f, xref;
    std::vector<float> r, m;
    std::vector<uint8_t> active, alive, wakeflag;
    std::vector<float> still;
    std::vector<int> nnb, nwc, act;
    std::vector<Nb> nb;
    std::vector<WallC> wc;
    std::vector<Tri> st;  // static triangles
    // what a sleeping grain rests on: up to 4 lower grains, or a motionless surface
    std::vector<int> sup;
    std::vector<uint8_t> nsup, onstatic;
    // uniform grid
    float cell; V3 g0; int gx, gy, gz;
    std::vector<int> head, next, used;
    // the grid contents again as contiguous runs per cell (faster to search)
    struct Item { V3 x; float r; int id; };
    std::vector<Item> item;
    std::vector<int> start, count;
    bool need_rebuild = true, pending = false;  // pending: sleep/wake requests not yet applied
    std::vector<uint8_t> sleepflag;

    int cell_of(const V3 &p, int &i, int &j, int &k) const {
        i = (int)((p.x - g0.x) / cell); j = (int)((p.y - g0.y) / cell); k = (int)((p.z - g0.z) / cell);
        i = std::max(1, std::min(gx - 2, i)); j = std::max(1, std::min(gy - 2, j)); k = std::max(1, std::min(gz - 2, k));
        return (k * gy + j) * gx + i;
    }

    void rebuild() {
        for (int p = 0; p < n; p++) {  // apply the sleep and wake requests collected since last time
            if (!(wakeflag[p] | sleepflag[p])) continue;
            if (wakeflag[p]) {
                if (!active[p] && alive[p]) { active[p] = 1; nnb[p] = 0; nwc[p] = 0; }
                still[p] = 0;
            } else if (active[p]) { active[p] = 0; v[p] = V3(); }
            wakeflag[p] = sleepflag[p] = 0;
        }
        pending = false;
        for (int c : used) head[c] = -1;
        used.clear();
        for (int p = 0; p < n; p++) {
            if (!alive[p]) continue;
            int i, j, k, c = cell_of(x[p], i, j, k);
            if (head[c] < 0) used.push_back(c);
            next[p] = head[c]; head[c] = p;
        }
        int at = 0;
        for (int c : used) {
            start[c] = at;
            for (int q = head[c]; q >= 0; q = next[q]) item[at++] = {x[q], r[q], q};
            count[c] = at - start[c];
        }
        act.clear();
        for (int p = 0; p < n; p++)
            if (alive[p] && active[p]) act.push_back(p);
        Nb tmp[MAXNB];
        for (int p : act) {
            int i, j, k; cell_of(x[p], i, j, k);
            int cnt = 0;
            const V3 xp = x[p];
            for (int dk = -1; dk <= 1; dk++)
                for (int dj = -1; dj <= 1; dj++) {
                    int base = ((k + dk) * gy + (j + dj)) * gx + i;
                    for (int di = -1; di <= 1; di++) {
                        const int c = base + di;
                        if (head[c] < 0) continue;
                        for (const Item *it = &item[start[c]], *end = it + count[c]; it != end; ++it) {
                            V3 d = it->x - xp;
                            float R = r[p] + it->r + P.skin;
                            const int q = it->id;
                            if (dot(d, d) < R * R && q != p && !(active[q] && q < p) && cnt < MAXNB) {
                                tmp[cnt].j = q; tmp[cnt].xi = V3(); cnt++;
                            }
                        }
                    }
                }
            Nb *L = &nb[(size_t)p * MAXNB];
            for (int a = 0; a < cnt; a++)
                for (int b = 0; b < nnb[p]; b++)
                    if (L[b].j == tmp[a].j) { tmp[a].xi = L[b].xi; break; }
            std::memcpy(L, tmp, cnt * sizeof(Nb));
            nnb[p] = cnt;
        }
        for (int p = 0; p < n; p++) xref[p] = x[p];
        need_rebuild = false;
    }

    // distance of the centres of two oblate grains at which they touch, along the offset d
    float touch_dist(int p, int q, const V3 &d, float d2) const {
        float nz2 = d2 > 1e-18f ? d.z * d.z / d2 : 1.f;
        return (r[p] + r[q]) / std::sqrt(1.f + (1.f / (P.flat * P.flat) - 1.f) * nz2);
    }

    void find_supports(int p) {
        int i, j, k; cell_of(x[p], i, j, k);
        int cnt = 0;
        for (int dk = -1; dk <= 1 && cnt < 4; dk++)
            for (int dj = -1; dj <= 1 && cnt < 4; dj++) {
                int base = ((k + dk) * gy + (j + dj)) * gx + i;
                for (int di = -1; di <= 1 && cnt < 4; di++)
                    for (int q = head[base + di]; q >= 0 && cnt < 4; q = next[q]) {
                        V3 d = x[p] - x[q];
                        if (q == p || d.z < 0.2f * r[p]) continue;
                        float d2 = dot(d, d), c = touch_dist(p, q, d, d2) + 0.0002f;
                        if (d2 < c * c) sup[(size_t)p * 4 + cnt++] = q;
                    }
            }
        nsup[p] = cnt;
    }

    // has the sleeping grain p lost something it was resting on?
    bool lost_support(int p) const {
        if (onstatic[p]) return false;
        for (int a = 0; a < nsup[p]; a++) {
            int q = sup[(size_t)p * 4 + a];
            V3 d = x[p] - x[q];
            float d2 = dot(d, d), c = touch_dist(p, q, d, d2) + 0.0005f;
            if (!alive[q] || d2 > c * c) return true;
        }
        return nsup[p] == 0;
    }

    void wake(int p) {
        if (alive[p] && (!active[p] || sleepflag[p])) { wakeflag[p] = 1; pending = true; }
    }

    // one contact with a mesh/plane: normal nrm (towards grain), overlap delta, surface velocity vs
    inline void surface_force(int p, const V3 &nrm, float delta, const V3 &vs, V3 &xi, float mu, float kn, float cn) {
        V3 rel = v[p] - vs;
        float vn = dot(rel, nrm);
        float fn = kn * delta - cn * vn;
        if (fn < 0) fn = 0;
        if (fn > P.fmax * 3) fn = P.fmax * 3;
        V3 vt = rel - nrm * vn;
        xi -= nrm * dot(xi, nrm);
        xi += vt * P.dt;
        float kt = kn * P.kt_ratio;
        V3 ft = xi * (-kt) - vt * (cn * 0.5f);
        float fl = len(ft), lim = mu * fn;
        if (fl > lim) {
            float s = fl > 0 ? lim / fl : 0;
            ft = ft * s;
            xi = ft * (-1.f / kt);
        }
        f[p] += nrm * fn + ft;
    }
};

extern "C" {

// traj: (nT, nv, 3) vertex positions of the moving body sampled every traj_dt; mtri: (nm,3) indices
// out: (nframes, n, 3) grain positions at t = k*frame_dt
int dem_run(const float *params, int n, float *pos, float *vel, const float *radius, int nstat, const float *stat,
            const int *stat_body, int nT, int nv, const float *traj, float traj_dt, int nm, const int *mtri, const int *mgroup, int ngroup,
            int nframes, float frame_dt, float *out, int start_asleep) {
    Sim S;
    std::memcpy(&S.P, params, sizeof(Params));
    const Params &P = S.P;
    S.n = n;
    S.x.resize(n); S.v.resize(n); S.f.resize(n); S.xref.resize(n); S.r.assign(radius, radius + n); S.m.resize(n);
    S.active.assign(n, start_asleep ? 0 : 1); S.alive.assign(n, 1); S.wakeflag.assign(n, 0); S.sleepflag.assign(n, 0); S.still.assign(n, 0);
    S.nnb.assign(n, 0); S.nwc.assign(n, 0); S.nb.resize((size_t)n * MAXNB); S.wc.resize((size_t)n * MAXWC);
    float rmax = 0, mmean = 0;
    for (int i = 0; i < n; i++) {
        S.x[i] = {pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]};
        S.v[i] = {vel[3 * i], vel[3 * i + 1], vel[3 * i + 2]};
        S.m[i] = P.density * 4.18879f * radius[i] * radius[i] * radius[i] * P.flat;
        rmax = std::max(rmax, radius[i]); mmean += S.m[i];
    }
    mmean /= std::max(n, 1);
    for (int t = 0; t < nstat; t++) {
        Tri T;
        const float *s = stat + 9 * t;
        T.a = {s[0], s[1], s[2]}; T.b = {s[3], s[4], s[5]}; T.c = {s[6], s[7], s[8]};
        V3 nn = cross(T.b - T.a, T.c - T.a); T.n = nn * (1.f / std::max(len(nn), 1e-12f));
        float pad = rmax + P.wall_th;
        T.lo = {std::min({s[0], s[3], s[6]}) - pad, std::min({s[1], s[4], s[7]}) - pad, std::min({s[2], s[5], s[8]}) - pad};
        T.hi = {std::max({s[0], s[3], s[6]}) + pad, std::max({s[1], s[4], s[7]}) + pad, std::max({s[2], s[5], s[8]}) + pad};
        T.body = stat_body[t];
        S.st.push_back(T);
    }
    // overall bounds of static geometry (grains outside skip the triangle loop)
    V3 slo(1e9f, 1e9f, 1e9f), shi(-1e9f, -1e9f, -1e9f);
    for (auto &T : S.st) {
        slo = {std::min(slo.x, T.lo.x), std::min(slo.y, T.lo.y), std::min(slo.z, T.lo.z)};
        shi = {std::max(shi.x, T.hi.x), std::max(shi.y, T.hi.y), std::max(shi.z, T.hi.z)};
    }
    S.cell = 2 * rmax + P.skin;
    S.g0 = {-0.15f, -0.6f, P.table_z - 0.05f};
    S.gx = (int)(1.0f / S.cell) + 3; S.gy = (int)(1.3f / S.cell) + 3; S.gz = (int)(0.6f / S.cell) + 3;
    S.head.assign((size_t)S.gx * S.gy * S.gz, -1); S.next.assign(n, -1);
    S.start.assign(S.head.size(), 0); S.count.assign(S.head.size(), 0); S.item.resize(n);
    // for every grid cell: which motionless triangles a grain centred in it could touch (bit mask)
    if (nstat > 64) return 1;
    std::vector<uint64_t> near_static(S.head.size(), 0);
    {
        const float reach = 0.87f * S.cell + rmax + P.wall_th + 0.0005f;  // half diagonal of a cell
        for (int tr = 0; tr < nstat; tr++) {
            const Tri &T = S.st[tr];
            int i0, j0, k0, i1, j1, k1;
            S.cell_of(T.lo - V3(S.cell, S.cell, S.cell), i0, j0, k0);
            S.cell_of(T.hi + V3(S.cell, S.cell, S.cell), i1, j1, k1);
            for (int k = k0; k <= k1; k++)
                for (int j = j0; j <= j1; j++)
                    for (int i = i0; i <= i1; i++) {
                        V3 c = S.g0 + V3(i + 0.5f, j + 0.5f, k + 0.5f) * S.cell;
                        float a, b, w;
                        V3 d = c - closest_tri(c, T.a, T.b, T.c, a, b, w);
                        if (dot(d, d) < reach * reach) near_static[(size_t)(k * S.gy + j) * S.gx + i] |= (uint64_t)1 << tr;
                    }
        }
    }
    S.sup.assign((size_t)n * 4, 0); S.nsup.assign(n, 0); S.onstatic.assign(n, 0);
    if (start_asleep) {  // the given start state is at rest: note what every grain rests on
        S.rebuild();
        for (int p = 0; p < n; p++) {
            S.find_supports(p);
            const V3 &q = S.x[p];
            if (std::fabs(q.z - P.table_z - S.r[p] * P.flat) < 0.0003f) S.onstatic[p] = 1;
            for (int tr = 0; tr < nstat && !S.onstatic[p]; tr++) {
                const Tri &T = S.st[tr];
                if (q.x < T.lo.x || q.x > T.hi.x || q.y < T.lo.y || q.y > T.hi.y || q.z < T.lo.z || q.z > T.hi.z) continue;
                float a, b, c;
                V3 d = q - closest_tri(q, T.a, T.b, T.c, a, b, c);
                float R = S.r[p] + P.wall_th + 0.0003f;
                if (dot(d, d) < R * R) S.onstatic[p] = 1;
            }
        }
    }

    const float cn_pp = 2 * P.zeta * std::sqrt(P.kn * mmean * 0.5f);
    const float kw = P.kn * P.k_wall_ratio;
    const float cn_w = 2 * P.zeta * std::sqrt(kw * mmean);
    const float kt_pp = P.kn * P.kt_ratio;
    const float gflat = 1.f / (P.flat * P.flat) - 1.f, f2 = P.flat * P.flat - 1.f;

    std::vector<V3> mv(nv), mvv(nv);
    std::vector<Tri> mt(nm);
    std::vector<V3> glo(ngroup), ghi(ngroup);
    const float T_end = (nframes - 1) * frame_dt;
    const long nsteps = (long)std::ceil(T_end / P.dt);
    int frame = 0;
    const int body_scoop = 3;  // tag of moving triangles (static ones: 1 box, 2 tray)
    auto dump = [&](int k) {
        for (int i = 0; i < n; i++) {
            out[(size_t)(k * n + i) * 3] = S.x[i].x; out[(size_t)(k * n + i) * 3 + 1] = S.x[i].y; out[(size_t)(k * n + i) * 3 + 2] = S.x[i].z;
        }
    };
    dump(0); frame = 1;
    float next_resettle = P.resettle_period;
    std::vector<int> towake;

    long last_rebuild = 0;
    for (long step = 0; step < nsteps; step++) {
        const float t = step * P.dt;
        // ---- moving body pose ----
        float vmax_scoop = 0;
        V3 mlo(1e9f, 1e9f, 1e9f), mhi(-1e9f, -1e9f, -1e9f);
        for (int g = 0; g < ngroup; g++) { glo[g] = V3(1e9f, 1e9f, 1e9f); ghi[g] = V3(-1e9f, -1e9f, -1e9f); }
        if (nm) {
            float u = t / traj_dt;
            int a = std::min((int)u, nT - 2); a = std::max(a, 0);
            float w = std::min(std::max(u - a, 0.f), 1.f);
            for (int q = 0; q < nv; q++) {
                const float *p0 = traj + ((size_t)a * nv + q) * 3, *p1 = p0 + 3 * nv;
                V3 A(p0[0], p0[1], p0[2]), B(p1[0], p1[1], p1[2]);
                mv[q] = A + (B - A) * w;
                mvv[q] = (B - A) * (1.f / traj_dt);
                vmax_scoop = std::max(vmax_scoop, len(mvv[q]));
            }
            for (int tr = 0; tr < nm; tr++) {
                Tri &T = mt[tr];
                T.a = mv[mtri[3 * tr]]; T.b = mv[mtri[3 * tr + 1]]; T.c = mv[mtri[3 * tr + 2]];
                V3 nn = cross(T.b - T.a, T.c - T.a); T.n = nn * (1.f / std::max(len(nn), 1e-12f));
                T.body = body_scoop;
                int g = mgroup[tr];
                for (const V3 *q : {&T.a, &T.b, &T.c}) {
                    glo[g] = {std::min(glo[g].x, q->x), std::min(glo[g].y, q->y), std::min(glo[g].z, q->z)};
                    ghi[g] = {std::max(ghi[g].x, q->x), std::max(ghi[g].y, q->y), std::max(ghi[g].z, q->z)};
                }
            }
            float pad = rmax + P.scoop_th;
            for (int g = 0; g < ngroup; g++) {
                glo[g] -= V3(pad, pad, pad); ghi[g] += V3(pad, pad, pad);
                mlo = {std::min(mlo.x, glo[g].x), std::min(mlo.y, glo[g].y), std::min(mlo.z, glo[g].z)};
                mhi = {std::max(mhi.x, ghi[g].x), std::max(mhi.y, ghi[g].y), std::max(mhi.z, ghi[g].z)};
            }
        }
        // ---- wake grains close to the moving scoop ----
        if (nm && vmax_scoop > 0.004f && step % 12 == 0) {
            const float M = P.wake_margin;
            for (int p = 0; p < n; p++) {
                if (S.active[p] || !S.alive[p]) continue;
                const V3 &q = S.x[p];
                if (q.x < mlo.x - M || q.x > mhi.x + M || q.y < mlo.y - M || q.y > mhi.y + M || q.z < mlo.z - M || q.z > mhi.z + M) continue;
                for (int tr = 0; tr < nm; tr++) {
                    const V3 &lo = glo[mgroup[tr]], &hi = ghi[mgroup[tr]];
                    if (q.x < lo.x - M || q.x > hi.x + M || q.y < lo.y - M || q.y > hi.y + M || q.z < lo.z - M || q.z > hi.z + M) continue;
                    float R = S.r[p] + P.scoop_th + M;
                    if (std::fabs(dot(q - mt[tr].a, mt[tr].n)) >= R) continue;
                    float a, b, c;
                    V3 cp = closest_tri(q, mt[tr].a, mt[tr].b, mt[tr].c, a, b, c);
                    V3 d = q - cp;
                    if (dot(d, d) < R * R) { S.wake(p); break; }
                }
            }
        }
        // ---- wake sleeping grains whose support has gone ----
        if (step % 40 == 20) {
            for (int p = 0; p < n; p++)
                if (!S.active[p] && S.alive[p] && S.lost_support(p)) S.wake(p);
        }
        // ---- periodic global resettle so nothing stays floating ----
        if (P.resettle_period > 0 && t >= next_resettle) {
            for (int p = 0; p < n; p++) S.wake(p);
            next_resettle += P.resettle_period;
        }
        if (!S.need_rebuild && step % 2 == 0) {
            float lim = 0.25f * P.skin * P.skin;
            for (int p : S.act) {
                V3 d = S.x[p] - S.xref[p];
                if (dot(d, d) > lim) { S.need_rebuild = true; break; }
            }
        }
        if (S.need_rebuild || (S.pending && step - last_rebuild >= 24)) { S.rebuild(); last_rebuild = step; }
        const std::vector<int> &act = S.act;
        for (int p : act) S.f[p] = V3(0, 0, -S.m[p] * P.gravity);
        towake.clear();
        // ---- grain-grain ----
        for (int p : act) {
            Nb *L = &S.nb[(size_t)p * MAXNB];
            const V3 xp = S.x[p], vp = S.v[p];
            const float rp = S.r[p];
            V3 fp(0, 0, 0);
            const bool fast = dot(vp, vp) > P.v_wake * P.v_wake;
            for (int a = 0, na = S.nnb[p]; a < na; a++) {
                int q = L[a].j;
                V3 d = xp - S.x[q];
                float d2 = dot(d, d), R = rp + S.r[q];
                if (d2 >= R * R) { L[a].xi = V3(); continue; }
                float dist = std::sqrt(d2);
                V3 nrm = dist > 1e-9f ? d * (1.f / dist) : V3(0, 0, 1);
                // oblate grains: the touching distance along nrm is shorter towards the vertical
                float delta = R / std::sqrt(1.f + gflat * nrm.z * nrm.z) - dist;
                if (delta <= 0) { L[a].xi = V3(); continue; }
                V3 rel = vp - S.v[q];
                float vn = dot(rel, nrm);
                float fn = P.kn * delta - cn_pp * vn;
                if (fn < 0) fn = 0;
                if (fn > P.fmax) fn = P.fmax;
                V3 vt = rel - nrm * vn;
                V3 xi = L[a].xi;
                xi -= nrm * dot(xi, nrm);
                xi += vt * P.dt;
                V3 ft = xi * (-kt_pp) - vt * (cn_pp * 0.5f);
                float fl2 = dot(ft, ft), lim = P.mu_pp * fn;
                if (fl2 > lim * lim) {
                    float s = fl2 > 0 ? lim / std::sqrt(fl2) : 0;
                    ft = ft * s;
                    xi = ft * (-1.f / kt_pp);
                }
                L[a].xi = xi;
                V3 F = nrm * fn + ft;
                fp += F;
                if (S.active[q]) S.f[q] -= F;
                else if (fast && delta > 0.00005f) towake.push_back(q);
            }
            S.f[p] += fp;
        }
        // ---- grain-surfaces ----
        for (int p : act) {
            const V3 xp = S.x[p];
            const float rp = S.r[p];
            WallC *W = &S.wc[(size_t)p * MAXWC];
            WallC nw[MAXWC];
            int nnew = 0;
            V3 cps[MAXWC];
            auto contact = [&](int id, const Tri &T, float th, float mu, const V3 *cvel, float k, float cn) {
                float R = rp + th;
                if (std::fabs(dot(xp - T.a, T.n)) >= R) return;  // too far from the triangle's plane
                float a, b, c;
                V3 cp = closest_tri(xp, T.a, T.b, T.c, a, b, c);
                V3 d = xp - cp;
                float d2 = dot(d, d);
                if (d2 >= R * R || nnew >= MAXWC) return;
                int old = -1;
                for (int s = 0; s < S.nwc[p]; s++)
                    if (W[s].tri == id) { old = s; break; }
                float sd = dot(d, T.n);
                float side = old >= 0 ? W[old].side : (sd >= 0 ? 1.f : -1.f);
                V3 nrm;
                float delta;
                bool face = a > 0 && b > 0 && c > 0;
                if (face) {
                    nrm = T.n * side;
                    // support distance of the oblate grain towards this face
                    delta = rp * std::sqrt(1.f + f2 * nrm.z * nrm.z) + th - sd * side;
                } else {
                    float dist = std::sqrt(d2);
                    nrm = dist > 1e-9f ? d * (1.f / dist) : T.n * side;
                    delta = rp * std::sqrt(1.f + f2 * nrm.z * nrm.z) + th - dist;
                    for (int s = 0; s < nnew; s++) {
                        V3 e = cps[s] - cp;
                        if (dot(e, e) < 4e-6f) return;  // same edge/vertex already counted
                    }
                }
                if (delta <= 0) return;
                V3 vs = cvel ? (cvel[0] * a + cvel[1] * b + cvel[2] * c) : V3();
                V3 xi = old >= 0 ? W[old].xi : V3();
                S.surface_force(p, nrm, delta, vs, xi, mu, k, cn);
                cps[nnew] = cp;
                nw[nnew].tri = id; nw[nnew].side = side; nw[nnew].xi = xi;
                nnew++;
            };
            if (xp.x > slo.x && xp.x < shi.x && xp.y > slo.y && xp.y < shi.y && xp.z > slo.z && xp.z < shi.z) {
                int ci, cj, ck;
                for (uint64_t bits = near_static[S.cell_of(xp, ci, cj, ck)]; bits; bits &= bits - 1) {
                    const int tr = __builtin_ctzll(bits);
                    const Tri &T = S.st[tr];
                    if (xp.x < T.lo.x || xp.x > T.hi.x || xp.y < T.lo.y || xp.y > T.hi.y || xp.z < T.lo.z || xp.z > T.hi.z) continue;
                    contact(tr, T, P.wall_th, T.body == 1 ? P.mu_box : P.mu_tray, nullptr, kw, cn_w);
                }
            }
            if (nm && xp.x > mlo.x && xp.x < mhi.x && xp.y > mlo.y && xp.y < mhi.y && xp.z > mlo.z && xp.z < mhi.z) {
                for (int tr = 0; tr < nm; tr++) {
                    const V3 &lo = glo[mgroup[tr]], &hi = ghi[mgroup[tr]];
                    if (xp.x < lo.x || xp.x > hi.x || xp.y < lo.y || xp.y > hi.y || xp.z < lo.z || xp.z > hi.z) continue;
                    V3 cv[3] = {mvv[mtri[3 * tr]], mvv[mtri[3 * tr + 1]], mvv[mtri[3 * tr + 2]]};
                    contact(1000 + tr, mt[tr], P.scoop_th, P.mu_scoop, cv, kw, cn_w);
                }
            }
            if (xp.z < P.table_z + rp * P.flat && xp.z > P.table_z - 0.01f && xp.x > P.table_x0 && xp.x < P.table_x1
                && xp.y > P.table_y0 && xp.y < P.table_y1 && nnew < MAXWC) {
                int old = -1;
                for (int s = 0; s < S.nwc[p]; s++)
                    if (W[s].tri == 999) { old = s; break; }
                V3 xi = old >= 0 ? W[old].xi : V3();
                S.surface_force(p, V3(0, 0, 1), P.table_z + rp * P.flat - xp.z, V3(), xi, P.mu_table, kw, cn_w);
                // grains on the bare table come to rest (flat grains do not roll away)
                S.f[p] -= V3(S.v[p].x, S.v[p].y, 0) * (P.roll_damp * S.m[p]);
                nw[nnew].tri = 999; nw[nnew].side = 1; nw[nnew].xi = xi; nnew++;
            }
            std::memcpy(W, nw, nnew * sizeof(WallC));
            S.nwc[p] = nnew;
        }
        // ---- integrate ----
        bool changed = false;
        const bool check_sleep = step % 16 == 15;
        for (int p : act) {
            V3 vv = S.v[p] + S.f[p] * (P.dt / S.m[p]);
            float s2 = dot(vv, vv);
            if (s2 > 9.f) vv = vv * (3.f / std::sqrt(s2));  // blow-up guard, above any free-fall speed here (3 m/s)
            S.v[p] = vv;
            S.x[p] += vv * P.dt;
            if (check_sleep) {
                V3 q = S.x[p];
                if (q.z < P.table_z - 0.1f) {  // fell off the table (ends up hidden below the floor)
                    S.alive[p] = 0; S.active[p] = 0; changed = true; continue;
                }
                if (s2 < P.v_sleep * P.v_sleep) S.still[p] += 16 * P.dt;
                else S.still[p] = 0;
                if (S.still[p] > P.t_sleep) {
                    bool near = false;
                    if (nm && vmax_scoop > 0.004f && q.x > mlo.x && q.x < mhi.x && q.y > mlo.y && q.y < mhi.y && q.z > mlo.z && q.z < mhi.z) near = true;
                    if (!near && !S.wakeflag[p]) {
                        S.find_supports(p);
                        S.onstatic[p] = 0;
                        for (int c = 0; c < S.nwc[p]; c++)
                            if (S.wc[(size_t)p * MAXWC + c].tri < 1000) S.onstatic[p] = 1;
                        if (S.onstatic[p] || S.nsup[p]) { S.sleepflag[p] = 1; S.pending = true; }
                    }
                }
            }
        }
        for (int q : towake) S.wake(q);
        if (changed) S.need_rebuild = true;
        while (frame < nframes && (step + 1) * P.dt >= frame * frame_dt - 1e-7f) dump(frame++);
    }
    while (frame < nframes) dump(frame++);
    for (int i = 0; i < n; i++) {
        pos[3 * i] = S.x[i].x; pos[3 * i + 1] = S.x[i].y; pos[3 * i + 2] = S.x[i].z;
        vel[3 * i] = S.v[i].x; vel[3 * i + 1] = S.v[i].y; vel[3 * i + 2] = S.v[i].z;
    }
    return 0;
}
}
