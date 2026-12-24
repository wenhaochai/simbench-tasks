// Small discrete-element (DEM) simulator of dry peas: spheres with spring-dashpot
// contacts, Coulomb friction with tangential history, rolling resistance, static
// polygon walls and one kinematically moving rigid shell (the scoop).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <immintrin.h>
#include <vector>

// 3-vector in an SSE register; the fourth lane is ignored by dot and cross
struct V3 {
  union {
    __m128 q;
    struct { float x, y, z, u; };
  };
  V3() : q(_mm_setzero_ps()) {}
  V3(__m128 v) : q(v) {}
  V3(float a, float b, float c) : q(_mm_setr_ps(a, b, c, 0.f)) {}
  V3 operator+(const V3 &o) const { return V3(_mm_add_ps(q, o.q)); }
  V3 operator-(const V3 &o) const { return V3(_mm_sub_ps(q, o.q)); }
  V3 operator*(float s) const { return V3(_mm_mul_ps(q, _mm_set1_ps(s))); }
  V3 &operator+=(const V3 &o) { q = _mm_add_ps(q, o.q); return *this; }
  V3 &operator-=(const V3 &o) { q = _mm_sub_ps(q, o.q); return *this; }
};
static inline float dot(const V3 &a, const V3 &b) {
  __m128 m = _mm_mul_ps(a.q, b.q);
  __m128 s = _mm_add_ss(m, _mm_movehdup_ps(m));
  return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehl_ps(m, m)));
}
static inline V3 cross(const V3 &a, const V3 &b) {
  __m128 ay = _mm_shuffle_ps(a.q, a.q, _MM_SHUFFLE(3, 0, 2, 1)), by = _mm_shuffle_ps(b.q, b.q, _MM_SHUFFLE(3, 0, 2, 1));
  __m128 c = _mm_sub_ps(_mm_mul_ps(a.q, by), _mm_mul_ps(ay, b.q));
  return V3(_mm_shuffle_ps(c, c, _MM_SHUFFLE(3, 0, 2, 1)));
}
static inline float norm(const V3 &a) { return std::sqrt(dot(a, a)); }

struct Poly {
  int nv;
  V3 v[4], n, lo, hi;
  V3 en[4];  // inward edge normals in the plane
  float mu, half;
};

// closest point of convex planar polygon to p; face=true when p projects inside
static inline V3 closest(const Poly &P, const V3 &p, bool &face) {
  float h = dot(p - P.v[0], P.n);
  V3 q = p - P.n * h;
  face = true;
  for (int i = 0; i < P.nv; i++)
    if (dot(q - P.v[i], P.en[i]) < 0) { face = false; break; }
  if (face) return q;
  V3 best;
  float bd = 1e30f;
  for (int i = 0; i < P.nv; i++) {
    V3 a = P.v[i], e = P.v[(i + 1) % P.nv] - a;
    float t = dot(p - a, e) / dot(e, e);
    t = std::min(1.f, std::max(0.f, t));
    V3 c = a + e * t;
    V3 d = p - c;
    float d2 = dot(d, d);
    if (d2 < bd) { bd = d2; best = c; }
  }
  return best;
}

static void make_poly(Poly &P, const float *v, int nv, float mu, float half) {
  P.nv = nv;
  for (int i = 0; i < nv; i++) P.v[i] = V3(v[3 * i], v[3 * i + 1], v[3 * i + 2]);
  V3 n = cross(P.v[1] - P.v[0], P.v[2] - P.v[0]);
  P.n = n * (1.f / norm(n));
  V3 c;
  for (int i = 0; i < nv; i++) c += P.v[i];
  c = c * (1.f / nv);
  for (int i = 0; i < nv; i++) {
    V3 e = P.v[(i + 1) % nv] - P.v[i];
    V3 m = cross(P.n, e);
    m = m * (1.f / norm(m));
    if (dot(c - P.v[i], m) < 0) m = m * -1.f;
    P.en[i] = m;
  }
  P.mu = mu;
  P.half = half;
  P.lo = P.hi = P.v[0];
  for (int i = 1; i < nv; i++) {
    P.lo.x = std::min(P.lo.x, P.v[i].x); P.hi.x = std::max(P.hi.x, P.v[i].x);
    P.lo.y = std::min(P.lo.y, P.v[i].y); P.hi.y = std::max(P.hi.y, P.v[i].y);
    P.lo.z = std::min(P.lo.z, P.v[i].z); P.hi.z = std::max(P.hi.z, P.v[i].z);
  }
}

struct WallC { int id; float side; V3 xi; int stamp; };
static const int NW = 6;
struct Nb { int j; V3 xi; };

struct State { V3 x, v, w; };  // x.u = radius, v.u = mass, w.u = awake: one cache line per neighbour

struct Sim {
  std::vector<State> st_;
  // parameters
  float dt, kn, kt, damp, mu_pp, mu_r, v_sleep, v_wake, sleep_time, skin, gz, rmax;
  int n;
  std::vector<V3> x, v, w, f, tq, xref;
  std::vector<float> r, m, inv_m, inv_i;
  std::vector<uint8_t> active;
  std::vector<int> quiet;
  std::vector<Poly> walls, scoop;
  std::vector<WallC> wc;  // n*NW
  // neighbour list
  std::vector<int> start, count, ostart, ocount;
  std::vector<Nb> nb, onb;
  bool rebuild, woken;
  float mmean;
  std::vector<uint8_t> listed;
  int off[9];
  // grid
  float cell;
  std::vector<int> cstart, cids, incell;
  long stepno;
  V3 slo, shi;  // scoop local bounding box
  float scoop_margin;
  int nplane;
  float plane[8][4];  // wake region around the scoop: n.p <= d, local frame
};

extern "C" {

void *dem_create(int n, const float *pos, const float *rad, const float *par) {
  Sim *S = new Sim();
  S->n = n;
  S->dt = par[0]; S->kn = par[1]; S->kt = par[1] * par[2];
  float e = par[3], rho = par[4];
  S->mu_pp = par[5]; S->mu_r = par[6]; S->v_sleep = par[7]; S->v_wake = par[8];
  S->sleep_time = par[9]; S->skin = par[10]; S->scoop_margin = par[11];
  float le = std::log(e);
  S->damp = -2.f * le / std::sqrt((float)(M_PI * M_PI) + le * le);
  S->x.resize(n); S->v.assign(n, V3()); S->w.assign(n, V3()); S->f.assign(n, V3()); S->tq.assign(n, V3());
  S->r.resize(n); S->m.resize(n); S->inv_m.resize(n); S->inv_i.resize(n);
  S->active.assign(n, 1); S->quiet.assign(n, 0);
  S->rmax = 0;
  for (int i = 0; i < n; i++) {
    S->x[i] = V3(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]);
    S->r[i] = rad[i];
    S->rmax = std::max(S->rmax, rad[i]);
    S->m[i] = rho * 4.f / 3.f * (float)M_PI * rad[i] * rad[i] * rad[i];
    S->inv_m[i] = 1.f / S->m[i];
    S->inv_i[i] = 1.f / (0.4f * S->m[i] * rad[i] * rad[i]);
  }
  S->xref = S->x;
  S->st_.resize(n);
  S->mmean = 0;
  for (int i = 0; i < n; i++) S->mmean += S->m[i] / n;
  S->woken = false;
  S->listed.assign(n, 0);
  S->wc.assign((size_t)n * NW, WallC{-1, 0, V3(), -10});
  S->start.assign(n, 0); S->count.assign(n, 0); S->ostart.assign(n, 0); S->ocount.assign(n, 0);
  S->rebuild = true;
  S->cell = 2 * S->rmax + S->skin;
  S->incell.assign(n, 0);
  S->cids.assign(n, 0);
  S->stepno = 0;
  S->nplane = 0;
  return S;
}

void dem_destroy(void *h) { delete (Sim *)h; }

// polygons: nv vertices each (packed 12 floats), mu and half thickness
void dem_add_walls(void *h, int np, const int *nv, const float *verts, const float *mu, const float *half, int moving) {
  Sim *S = (Sim *)h;
  for (int k = 0; k < np; k++) {
    Poly P;
    make_poly(P, verts + 12 * k, nv[k], mu[k], half[k]);
    (moving ? S->scoop : S->walls).push_back(P);
  }
  if (moving) {
    V3 lo(1e9f, 1e9f, 1e9f), hi(-1e9f, -1e9f, -1e9f);
    for (auto &P : S->scoop) {
      lo.x = std::min(lo.x, P.lo.x); lo.y = std::min(lo.y, P.lo.y); lo.z = std::min(lo.z, P.lo.z);
      hi.x = std::max(hi.x, P.hi.x); hi.y = std::max(hi.y, P.hi.y); hi.z = std::max(hi.z, P.hi.z);
    }
    S->slo = lo; S->shi = hi;
  }
}

// neighbours of i; every pair is stored in exactly one list
static void make_list(Sim *S, int i, bool late) {
  S->start[i] = (int)S->nb.size();
  const V3 xi = S->x[i];
  const float ri = S->r[i] + S->skin;
  for (int k = 0; k < 9; k++) {
    int c = S->incell[i] + S->off[k];
    for (int q = S->cstart[c], qe = S->cstart[c + 3]; q < qe; q++) {
      int j = S->cids[q];
      V3 d = xi - S->x[j];
      float rr = ri + S->r[j];
      if (dot(d, d) > rr * rr || j == i) continue;
      if (late ? S->listed[j] != 0 : (S->listed[j] && j < i)) continue;
      Nb e{j, V3()};
      if (!late) {
        bool found = false;
        for (int m = S->ostart[i], me = m + S->ocount[i]; m < me; m++)
          if (S->onb[m].j == j) { e.xi = S->onb[m].xi; found = true; break; }
        if (!found)
          for (int m = S->ostart[j], me = m + S->ocount[j]; m < me; m++)
            if (S->onb[m].j == i) { e.xi = S->onb[m].xi * -1.f; break; }
      }
      S->nb.push_back(e);
    }
  }
  S->count[i] = (int)S->nb.size() - S->start[i];
}

static void build(Sim *S) {
  int n = S->n;
  V3 lo = S->x[0], hi = S->x[0];
  for (int i = 1; i < n; i++) {
    const V3 &p = S->x[i];
    lo.x = std::min(lo.x, p.x); lo.y = std::min(lo.y, p.y); lo.z = std::min(lo.z, p.z);
    hi.x = std::max(hi.x, p.x); hi.y = std::max(hi.y, p.y); hi.z = std::max(hi.z, p.z);
  }
  lo.x = std::max(lo.x, -0.2f); lo.y = std::max(lo.y, -0.6f); lo.z = std::max(lo.z, -0.06f);
  hi.x = std::min(hi.x, 1.0f); hi.y = std::min(hi.y, 0.8f); hi.z = std::min(hi.z, 0.7f);
  const float ic = 1.f / S->cell;
  const int gx = (int)((hi.x - lo.x) * ic) + 3, gy = (int)((hi.y - lo.y) * ic) + 3, gz = (int)((hi.z - lo.z) * ic) + 3;
  S->cstart.assign((size_t)gx * gy * gz + 1, 0);
  for (int i = 0; i < n; i++) {
    int cx = std::max(1, std::min(gx - 2, (int)((S->x[i].x - lo.x) * ic) + 1));
    int cy = std::max(1, std::min(gy - 2, (int)((S->x[i].y - lo.y) * ic) + 1));
    int cz = std::max(1, std::min(gz - 2, (int)((S->x[i].z - lo.z) * ic) + 1));
    int c = (cz * gy + cy) * gx + cx;
    S->incell[i] = c;
    S->cstart[c]++;
  }
  int acc = 0;
  for (size_t c = 0; c < S->cstart.size(); c++) { acc += S->cstart[c]; S->cstart[c] = acc; }
  for (int i = n - 1; i >= 0; i--) S->cids[--S->cstart[S->incell[i]]] = i;
  S->onb.swap(S->nb);
  S->ostart.swap(S->start);
  S->ocount.swap(S->count);
  S->nb.clear();
  for (int k = 0, z = -1; z <= 1; z++)
    for (int y = -1; y <= 1; y++) S->off[k++] = (z * gy + y) * gx - 1;
  for (int i = 0; i < n; i++) S->listed[i] = S->active[i];
  for (int i = 0; i < n; i++) {
    S->start[i] = (int)S->nb.size();
    S->count[i] = 0;
    if (S->active[i]) make_list(S, i, false);
  }
  S->xref = S->x;
  S->rebuild = false;
}

static inline void wake(Sim *S, int i) {
  if (!S->active[i]) { S->active[i] = 1; S->quiet[i] = 0; S->woken = true; }
}

// contact of particle i with a wall point: n from wall to particle, overlap d, wall velocity vw
static inline void wall_force(Sim *S, int i, int id, const V3 &nrm, float ov, const V3 &vw, float mu, WallC &c) {
  float mi = S->m[i], ri = S->r[i];
  V3 vc = S->v[i] + cross(S->w[i], nrm * -ri) - vw;
  float vn = dot(vc, nrm);
  float gn = S->damp * std::sqrt(S->kn * mi);
  float fn = S->kn * ov - gn * vn;
  if (fn < 0) fn = 0;
  float fmax = 3.0f;
  if (fn > fmax) fn = fmax;
  V3 vt = vc - nrm * vn;
  c.xi += vt * S->dt;
  c.xi -= nrm * dot(c.xi, nrm);
  float gt = 0.5f * gn;
  V3 ft = c.xi * -S->kt - vt * gt;
  float ftm = norm(ft), lim = mu * fn;
  if (ftm > lim) {
    float s = ftm > 1e-12f ? lim / ftm : 0;
    ft = ft * s;
    c.xi = (ft + vt * gt) * (-1.f / S->kt);
  }
  V3 F = nrm * fn + ft;
  S->f[i] += F;
  S->tq[i] += cross(nrm * -ri, ft);
  float wm = norm(S->w[i]);
  if (wm > 1e-4f) {
    float M = std::min(S->mu_r * ri * fn, 0.2f * wm / (S->inv_i[i] * S->dt));
    S->tq[i] -= S->w[i] * (M / wm);
  }
}

static inline WallC *slot(Sim *S, int i, int id) {
  WallC *b = &S->wc[(size_t)i * NW];
  int st = (int)S->stepno;
  for (int k = 0; k < NW; k++)
    if (b[k].id == id && b[k].stamp >= st - 1) return &b[k];
  for (int k = 0; k < NW; k++)
    if (b[k].stamp < st - 1) { b[k].id = id; b[k].side = 0; b[k].xi = V3(); return &b[k]; }
  b[0].id = id; b[0].side = 0; b[0].xi = V3();
  return &b[0];
}

// A sleeping pea has to rest on something. Wakes every one that no longer has a pea, a wall or
// the scoop underneath, so that gravity acts on it again. Lowest first, so that a whole
// unsupported clump wakes at once. R, t: pose of the scoop.
static void check_support(Sim *S, const float *R, const float *t) {
  const float eps = 0.0008f;
  std::vector<std::pair<float, int>> asleep;
  for (int i = 0; i < S->n; i++)
    if (!S->active[i]) asleep.push_back({S->x[i].z, i});
  std::sort(asleep.begin(), asleep.end());
  std::vector<uint8_t> loose(S->n, 0);
  for (const auto &pr : asleep) {
    const int i = pr.second;
    const V3 p = S->x[i];
    const float ri = S->r[i];
    bool held = false;
    for (int k = 0; k < 9 && !held; k++) {
      const int c = S->incell[i] + S->off[k];
      for (int q = S->cstart[c], qe = S->cstart[c + 3]; q < qe && !held; q++) {
        const int j = S->cids[q];
        if (j == i || loose[j]) continue;
        const V3 d = p - S->x[j];
        const float rr = ri + S->r[j] + eps, d2 = dot(d, d);
        held = d2 < rr * rr && d.z > 0.3f * std::sqrt(d2);
      }
    }
    for (int q = 0, qn = (int)S->walls.size(); q < qn && !held; q++) {
      const Poly &P = S->walls[q];
      const float R_ = ri + P.half + eps;
      if (p.x < P.lo.x - R_ || p.x > P.hi.x + R_ || p.y < P.lo.y - R_ || p.y > P.hi.y + R_ || p.z < P.lo.z - R_ || p.z > P.hi.z + R_) continue;
      bool face;
      const V3 d = p - closest(P, p, face);
      const float dist = norm(d);
      held = dist < R_ && d.z > 0.2f * dist;
    }
    if (!held) {
      const V3 d(p.x - t[0], p.y - t[1], p.z - t[2]);
      const V3 pl(R[0] * d.x + R[3] * d.y + R[6] * d.z, R[1] * d.x + R[4] * d.y + R[7] * d.z, R[2] * d.x + R[5] * d.y + R[8] * d.z);
      for (int q = 0, qn = (int)S->scoop.size(); q < qn && !held; q++) {
        const Poly &P = S->scoop[q];
        const float R_ = ri + P.half + eps;
        bool face;
        const V3 e = pl - closest(P, pl, face);
        const float dist = norm(e);
        held = dist < R_ && R[6] * e.x + R[7] * e.y + R[8] * e.z > 0.2f * dist;
      }
    }
    if (!held) { loose[i] = 1; wake(S, i); }
  }
}

// pose knots: K x 12 floats (R row major, t). knot spacing = spk steps.
void dem_run(void *h, int nsteps, const float *knots, int spk) {
  Sim *S = (Sim *)h;
  const int n = S->n;
  const float dt = S->dt;
  for (int s = 0; s < nsteps; s++, S->stepno++) {
    int k = s / spk;
    float a = (s - k * spk + 1) / (float)spk;
    const float *K0 = knots + 12 * k, *K1 = knots + 12 * (k + 1);
    float R[9], t[3], dR[9], dtv[3];
    for (int q = 0; q < 9; q++) { R[q] = K0[q] + a * (K1[q] - K0[q]); dR[q] = (K1[q] - K0[q]) / (spk * dt); }
    for (int q = 0; q < 3; q++) { t[q] = K0[9 + q] + a * (K1[9 + q] - K0[9 + q]); dtv[q] = (K1[9 + q] - K0[9 + q]) / (spk * dt); }
    float speed = 0;
    for (int q = 0; q < 9; q++) speed += std::fabs(dR[q]) * 0.1f;
    for (int q = 0; q < 3; q++) speed += std::fabs(dtv[q]);
    bool moving = speed > 0.002f;

    if (!S->rebuild) {
      float lim = 0.25f * S->skin * S->skin;
      for (int i = 0; i < n; i++) {
        if (!S->active[i]) continue;
        V3 d = S->x[i] - S->xref[i];
        if (dot(d, d) > lim) { S->rebuild = true; break; }
      }
    }
    if (S->rebuild) { build(S); S->woken = false; }
    else if (S->woken) {
      for (int i = 0; i < n; i++)
        if (S->active[i] && !S->listed[i]) { make_list(S, i, true); S->listed[i] = 1; }
      S->woken = false;
    }

    for (int i = 0; i < n; i++) { S->f[i] = V3(0, 0, -9.81f * S->m[i]); S->tq[i] = V3(); }

    // particle - particle
    const float kn = S->kn, kt = S->kt, mu = S->mu_pp, vwake2 = S->v_wake * S->v_wake, mur = S->mu_r;
    State *st = S->st_.data();
    for (int i = 0; i < n; i++) {
      st[i].x = S->x[i]; st[i].x.u = S->r[i]; st[i].v = S->v[i]; st[i].v.u = S->m[i]; st[i].w = S->w[i]; st[i].w.u = S->active[i];
    }
    const float gn_ii = S->damp * std::sqrt(kn * S->mmean * 0.5f), gn_iw = S->damp * std::sqrt(kn * S->mmean);
    const float roll_c = 0.1f * 0.4f * S->mmean * S->rmax * S->rmax / dt;
    for (int i = 0; i < n; i++) {
      const int cnt = S->count[i];
      if (!cnt) continue;
      const State a_ = st[i];
      const bool ai = S->active[i] != 0;
      V3 fi, ti;
      const bool fast = dot(a_.v, a_.v) > vwake2;
      for (int q = S->start[i], qe = q + cnt; q < qe; q++) {
        Nb &e = S->nb[q];
        const int j = e.j;
        const State &b_ = st[j];
        if (!ai && b_.w.u == 0.f) continue;
        V3 d = a_.x - b_.x;
        float d2 = dot(d, d), rr = a_.x.u + b_.x.u;
        if (d2 >= rr * rr) { e.xi = V3(); continue; }
        float dist = std::sqrt(d2) + 1e-9f;
        V3 nrm = d * (1.f / dist);
        float ov = rr - dist;
        V3 vr = a_.v - b_.v - cross(a_.w * a_.x.u + b_.w * b_.x.u, nrm);
        float vn = dot(vr, nrm);
        float gn = (ai && b_.w.u != 0.f) ? gn_ii : gn_iw;
        float fn = std::min(3.0f, std::max(0.f, kn * ov - gn * vn));
        V3 vt = vr - nrm * vn;
        e.xi += vt * dt;
        e.xi -= nrm * dot(e.xi, nrm);
        float gt = 0.5f * gn;
        V3 ft = e.xi * -kt - vt * gt;
        float ft2 = dot(ft, ft), lim = mu * fn;
        if (ft2 > lim * lim) {
          ft = ft * (lim / std::sqrt(ft2));
          e.xi = (ft + vt * gt) * (-1.f / kt);
        }
        V3 F = nrm * fn + ft;
        fi += F;
        S->f[j] -= F;
        V3 nxft = cross(nrm, ft);
        ti -= nxft * a_.x.u;
        S->tq[j] -= nxft * b_.x.u;
        V3 wr = a_.w - b_.w;
        float wm2 = dot(wr, wr);
        if (wm2 > 1e-8f) {
          float wm = std::sqrt(wm2);
          float M = std::min(mur * fn * rr * 0.5f, roll_c * wm);
          V3 Mv = wr * (M / wm);
          ti -= Mv;
          S->tq[j] += Mv;
        }
        if (fast && b_.w.u == 0.f) wake(S, j);
        if (!ai && dot(b_.v, b_.v) > vwake2) wake(S, i);
      }
      S->f[i] += fi;
      S->tq[i] += ti;
    }

    // static walls
    for (int i = 0; i < n; i++) {
      if (!S->active[i]) continue;
      V3 p = S->x[i];
      float ri = S->r[i];
      for (int q = 0, qn = (int)S->walls.size(); q < qn; q++) {
        const Poly &P = S->walls[q];
        float R_ = ri + P.half;
        if (p.x < P.lo.x - R_ || p.x > P.hi.x + R_ || p.y < P.lo.y - R_ || p.y > P.hi.y + R_ || p.z < P.lo.z - R_ || p.z > P.hi.z + R_) continue;
        bool face;
        V3 c = closest(P, p, face);
        V3 d = p - c;
        float dist = norm(d);
        if (dist >= R_) continue;
        WallC *w = slot(S, i, q);
        if (w->side == 0) w->side = dot(p - P.v[0], P.n) >= 0 ? 1.f : -1.f;
        V3 nrm;
        float ov;
        if (face) { float hh = dot(p - P.v[0], P.n) * w->side; nrm = P.n * w->side; ov = R_ - hh; }
        else { nrm = dist > 1e-7f ? d * (1.f / dist) : P.n * w->side; ov = R_ - dist; }
        w->stamp = (int)S->stepno;
        wall_force(S, i, q, nrm, ov, V3(), P.mu, *w);
      }
    }

    // moving scoop
    const float mg = S->scoop_margin;
    for (int i = 0; i < n; i++) {
      V3 p = S->x[i];
      V3 d(p.x - t[0], p.y - t[1], p.z - t[2]);
      V3 pl(R[0] * d.x + R[3] * d.y + R[6] * d.z, R[1] * d.x + R[4] * d.y + R[7] * d.z, R[2] * d.x + R[5] * d.y + R[8] * d.z);
      const float wg = 0.045f;  // the wake region reaches further than contact does
      if (pl.x < S->slo.x - wg || pl.x > S->shi.x + wg || pl.y < S->slo.y - wg || pl.y > S->shi.y + wg || pl.z < S->slo.z - wg || pl.z > S->shi.z + wg) continue;
      if (moving) {
        bool in = true;
        for (int q = 0; q < S->nplane && in; q++)
          in = S->plane[q][0] * pl.x + S->plane[q][1] * pl.y + S->plane[q][2] * pl.z <= S->plane[q][3];
        if (in) { if (!S->active[i]) wake(S, i); S->quiet[i] = 0; }
      }
      if (!S->active[i]) continue;
      if (pl.x < S->slo.x - mg || pl.x > S->shi.x + mg || pl.y < S->slo.y - mg || pl.y > S->shi.y + mg || pl.z < S->slo.z - mg || pl.z > S->shi.z + mg) continue;
      float ri = S->r[i];
      for (int q = 0, qn = (int)S->scoop.size(); q < qn; q++) {
        const Poly &P = S->scoop[q];
        float R_ = ri + P.half;
        if (pl.x < P.lo.x - R_ || pl.x > P.hi.x + R_ || pl.y < P.lo.y - R_ || pl.y > P.hi.y + R_ || pl.z < P.lo.z - R_ || pl.z > P.hi.z + R_) continue;
        bool face;
        V3 c = closest(P, pl, face);
        V3 dd = pl - c;
        float dist = norm(dd);
        int id = 1000 + q;
        if (dist >= R_) continue;
        WallC *w = slot(S, i, id);
        if (w->side == 0) w->side = dot(pl - P.v[0], P.n) >= 0 ? 1.f : -1.f;
        V3 nl;
        float ov;
        if (face) { float hh = dot(pl - P.v[0], P.n) * w->side; nl = P.n * w->side; ov = R_ - hh; }
        else { nl = dist > 1e-7f ? dd * (1.f / dist) : P.n * w->side; ov = R_ - dist; }
        w->stamp = (int)S->stepno;
        V3 nrm(R[0] * nl.x + R[1] * nl.y + R[2] * nl.z, R[3] * nl.x + R[4] * nl.y + R[5] * nl.z, R[6] * nl.x + R[7] * nl.y + R[8] * nl.z);
        V3 vw(dR[0] * c.x + dR[1] * c.y + dR[2] * c.z + dtv[0], dR[3] * c.x + dR[4] * c.y + dR[5] * c.z + dtv[1],
              dR[6] * c.x + dR[7] * c.y + dR[8] * c.z + dtv[2]);
        wall_force(S, i, id, nrm, ov, vw, P.mu, *w);
      }
    }

    // integrate and sleep
    int sleep_steps = (int)(S->sleep_time / dt);
    const float vs2 = S->v_sleep * S->v_sleep;
    for (int i = 0; i < n; i++) {
      if (!S->active[i]) continue;
      V3 &v = S->v[i], &w = S->w[i];
      v += S->f[i] * (S->inv_m[i] * dt);
      w += S->tq[i] * (S->inv_i[i] * dt);
      float v2 = dot(v, v);
      if (v2 > 4.f) v = v * (2.f / std::sqrt(v2));
      S->x[i] += v * dt;
      if (S->x[i].z < -0.05f) { S->x[i].z = -0.05f; v = V3(); }
      float wr = dot(w, w) * S->r[i] * S->r[i];
      if (v2 < vs2 && wr < 4 * vs2) {
        if (++S->quiet[i] > sleep_steps) { S->active[i] = 0; v = V3(); w = V3(); }
      } else
        S->quiet[i] = 0;
    }
  }
  if (!S->rebuild && nsteps > 0) check_support(S, knots + 12 * (nsteps / spk), knots + 12 * (nsteps / spk) + 9);
}

void dem_get(void *h, float *pos, uint8_t *active) {
  Sim *S = (Sim *)h;
  for (int i = 0; i < S->n; i++) {
    pos[3 * i] = S->x[i].x; pos[3 * i + 1] = S->x[i].y; pos[3 * i + 2] = S->x[i].z;
    if (active) active[i] = S->active[i];
  }
}

void dem_set_region(void *h, int np, const float *planes) {
  Sim *S = (Sim *)h;
  S->nplane = np > 8 ? 8 : np;
  for (int i = 0; i < S->nplane; i++)
    for (int k = 0; k < 4; k++) S->plane[i][k] = planes[4 * i + k];
}

void dem_set_step(void *h, float dt, float v_sleep) {
  Sim *S = (Sim *)h;
  S->dt = dt;
  S->v_sleep = v_sleep;
}

void dem_set_damping(void *h, float e, float mu_pp, float mu_r, float v_sleep) {
  Sim *S = (Sim *)h;
  float le = std::log(e);
  S->damp = -2.f * le / std::sqrt((float)(M_PI * M_PI) + le * le);
  S->mu_pp = mu_pp; S->mu_r = mu_r; S->v_sleep = v_sleep;
}

}  // extern "C"
