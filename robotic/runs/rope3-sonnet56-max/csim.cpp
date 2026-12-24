// Rope + sliding bead simulator (XPBD) with kinematic gripper jaws, Coulomb friction and a table plane.
// Also: a small software rasteriser (robot mesh, rope/bead silhouettes) and a silhouette loss used for fitting.
// Build (profile-guided): g++ -O3 -ffast-math -march=x86-64-v2 -shared -fPIC -static-libgcc csim.cpp -o csim.so
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

struct V3 {
  double x = 0, y = 0, z = 0;
  V3() {}
  V3(double a, double b, double c) : x(a), y(b), z(c) {}
  V3 operator+(const V3& o) const { return V3(x + o.x, y + o.y, z + o.z); }
  V3 operator-(const V3& o) const { return V3(x - o.x, y - o.y, z - o.z); }
  V3 operator*(double s) const { return V3(x * s, y * s, z * s); }
  V3& operator+=(const V3& o) { x += o.x; y += o.y; z += o.z; return *this; }
  V3& operator-=(const V3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
};
static inline double dot(const V3& a, const V3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V3 cross(const V3& a, const V3& b) { return V3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
static inline double nrm(const V3& a) { return std::sqrt(dot(a, a)); }

// parameter indices (mirrored in engine.py)
enum {
  P_DT, P_BEND, P_MEM, P_IDAMP, P_ADAMP, P_MU_T, P_MU_G, P_MU_S, P_MASS, P_BEADM, P_BEADFR, P_ZT, P_TILTX, P_TILTY,
  P_JDA, P_JDO, P_JDL, P_JGAP, P_JW, P_BEADR, P_BEADH, P_ITERS, P_JAWK, P_PA, P_PO, P_BODYO, P_JAW /* 16 values */,
  P_KSTIFF = P_JAW + 16, P_MU_SIDE
};

// ---------------------------------------------------------------- jaw geometry
// A jaw is a convex quadrilateral in the (a,o) plane of the tool frame (a = along the fingers, o = opening axis),
// extruded along l with a half width that tapers from the tip to the base.
struct Jaw {
  double va[4], vo[4];  // counter-clockwise in (a,o)
  double na[4], no[4];  // outward edge normals
  double lc, hw_tip, hw_base, a_tip, a_base;
  int inner_edge;
  void finish() {
    double area = 0;
    for (int i = 0; i < 4; i++) { int j = (i + 1) % 4; area += va[i] * vo[j] - va[j] * vo[i]; }
    for (int i = 0; i < 4; i++) {
      int j = (i + 1) % 4;
      double ea = va[j] - va[i], eo = vo[j] - vo[i], L = std::hypot(ea, eo);
      double s = area > 0 ? 1.0 : -1.0;
      na[i] = s * eo / L;
      no[i] = -s * ea / L;
    }
  }
  // signed distance of point (a,o,l) and outward normal
  double sdf(double a, double o, double l, double& Na, double& No, double& Nl) const {
    double d[4], dmax = -1e9, best = -1e9;
    int imax = 0, ib = 0;
    for (int i = 0; i < 4; i++) {
      d[i] = na[i] * (a - va[i]) + no[i] * (o - vo[i]);
      if (d[i] > dmax) { dmax = d[i]; imax = i; }
      double biased = (i == inner_edge) ? d[i] * 0.6 : d[i];  // prefer pushing out through the gripping face
      if (biased > best) { best = biased; ib = i; }
    }
    double d2, n2a, n2o;
    if (dmax <= 0) {
      d2 = d[ib]; n2a = na[ib]; n2o = no[ib];
    } else {
      double bd = 1e18, qa = 0, qo = 0;
      for (int i = 0; i < 4; i++) {
        int j = (i + 1) % 4;
        double ea = va[j] - va[i], eo = vo[j] - vo[i];
        double t = ((a - va[i]) * ea + (o - vo[i]) * eo) / (ea * ea + eo * eo);
        t = t < 0 ? 0 : t > 1 ? 1 : t;
        double ca = va[i] + t * ea, co = vo[i] + t * eo;
        double dd = (a - ca) * (a - ca) + (o - co) * (o - co);
        if (dd < bd) { bd = dd; qa = ca; qo = co; }
      }
      d2 = std::sqrt(bd);
      if (d2 > 1e-9) { n2a = (a - qa) / d2; n2o = (o - qo) / d2; }
      else { n2a = na[imax]; n2o = no[imax]; }
    }
    double u = (a_tip - a) / (a_tip - a_base);
    u = u < 0 ? 0 : u > 1 ? 1 : u;
    double hw = hw_tip + (hw_base - hw_tip) * u;
    double dl = std::fabs(l - lc) - hw, sl = l >= lc ? 1.0 : -1.0;
    if (d2 <= 0 && dl <= 0) {
      if (d2 > dl) { Na = n2a; No = n2o; Nl = 0; return d2; }
      Na = 0; No = 0; Nl = sl; return dl;
    }
    double p2 = d2 > 0 ? d2 : 0, pl = dl > 0 ? dl : 0, D = std::hypot(p2, pl);
    if (D < 1e-12) { Na = n2a; No = n2o; Nl = 0; return 0; }
    Na = p2 * n2a / D; No = p2 * n2o / D; Nl = sl * pl / D;
    return D;
  }
};

struct Box {
  double lo[3], hi[3];
  double sdf(double a, double o, double l, double& Na, double& No, double& Nl) const {
    double p[3] = {a, o, l}, q[3], n[3] = {0, 0, 0};
    bool out = false;
    for (int k = 0; k < 3; k++) { q[k] = std::min(std::max(p[k], lo[k]), hi[k]); if (q[k] != p[k]) out = true; }
    double d;
    if (out) {
      d = std::sqrt((p[0] - q[0]) * (p[0] - q[0]) + (p[1] - q[1]) * (p[1] - q[1]) + (p[2] - q[2]) * (p[2] - q[2]));
      for (int k = 0; k < 3; k++) n[k] = (p[k] - q[k]) / d;
    } else {
      d = -1e9; int kk = 0; double s = 1;
      for (int k = 0; k < 3; k++) {
        double a1 = lo[k] - p[k], a2 = p[k] - hi[k];
        if (a1 > d) { d = a1; kk = k; s = -1; }
        if (a2 > d) { d = a2; kk = k; s = 1; }
      }
      n[kk] = s;
    }
    Na = n[0]; No = n[1]; Nl = n[2];
    return d;
  }
};

struct Pose {
  V3 h, a, o, l;
  double g;  // recorded gripper value: only moves the jaw
  double c, s;  // cos/sin of the moving jaw angle
};

static Pose pose_at(const double* ctrl, int nctrl, double ctrl_dt, double t, double jawk) {
  double u = t / ctrl_dt;
  if (u < 0) u = 0;
  if (u > nctrl - 1) u = nctrl - 1;
  int i = (int)u;
  if (i > nctrl - 2) i = nctrl - 2;
  if (i < 0) i = 0;
  double f = u - i;
  const double* A = ctrl + 13 * i;
  const double* B = ctrl + 13 * (nctrl > 1 ? i + 1 : i);
  auto L = [&](int k) { return A[k] + (B[k] - A[k]) * f; };
  Pose p;
  p.h = V3(L(0), L(1), L(2));
  p.a = V3(L(3), L(4), L(5));
  p.a = p.a * (1.0 / nrm(p.a));
  V3 o(L(6), L(7), L(8));
  o -= p.a * dot(o, p.a);
  p.o = o * (1.0 / nrm(o));
  p.l = cross(p.a, p.o);
  V3 lref(L(9), L(10), L(11));
  if (dot(p.l, lref) < 0) p.l = p.l * -1.0;
  p.g = L(12);
  double phi = jawk * p.g;
  p.c = std::cos(phi);
  p.s = std::sin(phi);
  return p;
}

struct World {
  const double* P;
  Jaw fixed, moving;
  Box body;
  double pa, po;
  void build() {
    double da = P[P_JDA], dn = P[P_JDO], gap = P[P_JGAP], w = P[P_JW];
    pa = P[P_PA]; po = P[P_PO];
    // cross sections from the calibration (model.py): fixed jaw on the negative o side, then the moving jaw at value 0
    for (int i = 0; i < 4; i++) {
      double fa = P[P_JAW + 2 * i], fo = P[P_JAW + 2 * i + 1], ma = P[P_JAW + 8 + 2 * i], mo = P[P_JAW + 8 + 2 * i + 1];
      bool ftip = fa > -0.02, mtip = ma > -0.02;
      fixed.va[i] = fa + (ftip ? da : 0); fixed.vo[i] = fo + dn;
      moving.va[i] = ma + (mtip ? da : 0); moving.vo[i] = mo + dn - (mtip ? gap : 0);
    }
    fixed.inner_edge = 1;   // edge tip_inner -> base_inner
    moving.inner_edge = 3;  // edge base_inner -> tip_inner
    for (Jaw* j : {&fixed, &moving}) {
      j->lc = P[P_JDL];
      j->hw_tip = 0.0035 * w;
      j->hw_base = 0.0095 * w;
      j->a_tip = std::max(j->va[0], j->va[1]);
      j->a_base = -0.046;
      j->finish();
    }
    body.lo[0] = -0.100; body.hi[0] = -0.046;
    body.lo[1] = -0.033 + P[P_BODYO]; body.hi[1] = 0.028 + P[P_BODYO];
    body.lo[2] = -0.020; body.hi[2] = 0.024;
  }
};

// position based Coulomb friction: x has just been pushed by `pen` along unit normal n
static inline void friction(V3& x, const V3& xprev, const V3& surf_disp, const V3& n, double pen, double mu) {
  V3 rel = x - xprev - surf_disp;
  V3 t = rel - n * dot(rel, n);
  double L = nrm(t);
  if (L < 1e-15) return;
  double lim = mu * pen;
  if (L <= lim) x -= t;
  else x -= t * (lim / L);
}

struct Contacts {
  const World& W;
  const Pose& cur;
  const Pose& prv;
  double mu, mu_side;  // friction of a rope clamped between both jaws, and against a single face
  // signed distance of a point from one jaw
  double jaw_distance(const V3& x, bool moving) const {
    V3 d = x - cur.h;
    double a = dot(d, cur.a), o = dot(d, cur.o), l = dot(d, cur.l), Na, No, Nl;
    if (!moving) return W.fixed.sdf(a, o, l, Na, No, Nl);
    return W.moving.sdf(W.pa + cur.c * (a - W.pa) + cur.s * (o - W.po), W.po - cur.s * (a - W.pa) + cur.c * (o - W.po), l, Na, No, Nl);
  }
  // collide sphere (x, r) against the gripper
  void gripper(V3& x, const V3& xprev, double r) const {
    V3 d = x - cur.h;
    if (dot(d, d) > 0.13 * 0.13) return;
    {  // box around the whole gripper, jaws open
      double a = dot(d, cur.a), o = dot(d, cur.o), l = dot(d, cur.l);
      if (a > 0.03 + r || a < -0.106 - r || std::fabs(o) > 0.06 + r || std::fabs(l) > 0.032 + r) return;
    }
    // clamped: within a millimetre of both jaws at once (the soft rope deforms round the edges and holds better)
    double m = mu;
    if (mu_side < mu && !(jaw_distance(x, false) - r < 0.001 && jaw_distance(x, true) - r < 0.001)) m = mu_side;
    for (int b = 0; b < 3; b++) {
      d = x - cur.h;
      double a = dot(d, cur.a), o = dot(d, cur.o), l = dot(d, cur.l);
      double Na, No, Nl, sd, a0 = a, o0 = o;
      if (b == 0) {
        if (a > W.fixed.a_tip + r || a < W.fixed.a_base - r) continue;
        sd = W.fixed.sdf(a, o, l, Na, No, Nl);
      } else if (b == 1) {
        a0 = W.pa + cur.c * (a - W.pa) + cur.s * (o - W.po);
        o0 = W.po - cur.s * (a - W.pa) + cur.c * (o - W.po);
        if (a0 > W.moving.a_tip + r || a0 < W.moving.a_base - r) continue;
        double n0a, n0o;
        sd = W.moving.sdf(a0, o0, l, n0a, n0o, Nl);
        Na = cur.c * n0a - cur.s * n0o;
        No = cur.s * n0a + cur.c * n0o;
      } else {
        if (a > W.body.hi[0] + r || a < W.body.lo[0] - r) continue;
        sd = W.body.sdf(a, o, l, Na, No, Nl);
      }
      double pen = r - sd;
      if (pen <= 0) continue;
      if (pen > 0.004) pen = 0.004;  // bounded push per pass
      V3 n = cur.a * Na + cur.o * No + cur.l * Nl;
      x += n * pen;
      // motion of the surface point under x during this substep
      d = x - cur.h;
      a = dot(d, cur.a); o = dot(d, cur.o); l = dot(d, cur.l);
      double ap = a, op = o;
      if (b == 1) {
        a0 = W.pa + cur.c * (a - W.pa) + cur.s * (o - W.po);
        o0 = W.po - cur.s * (a - W.pa) + cur.c * (o - W.po);
        ap = W.pa + prv.c * (a0 - W.pa) - prv.s * (o0 - W.po);
        op = W.po + prv.s * (a0 - W.pa) + prv.c * (o0 - W.po);
      }
      V3 before = prv.h + prv.a * ap + prv.o * op + prv.l * l;
      friction(x, xprev, x - before, n, pen, m);
    }
  }
};

// ---------------------------------------------------------------- simulation
extern "C" int simulate(const double* P, const double* ctrl, int nctrl, double ctrl_dt, int N, const double* x0,
                        const double* rad, const double* massw, const double* rest, double s0, double smin, double smax,
                        const double* bead0, const double* ftimes, int nframes, double* out_x, double* out_b) {
  World W;
  W.P = P;
  W.build();
  double dt = P[P_DT];
  std::vector<V3> x(N), v(N), xp(N);
  std::vector<double> w(N), d0(N, 0.0), m(N);
  double total = 0, msum = 0;
  for (int i = 0; i < N - 1; i++) total += rest[i];
  for (int i = 0; i < N; i++) msum += massw[i];
  for (int i = 0; i < N; i++) {
    x[i] = V3(x0[3 * i], x0[3 * i + 1], x0[3 * i + 2]);
    m[i] = P[P_MASS] * total * massw[i] / msum;
    w[i] = 1.0 / m[i];
  }
  for (int i = 1; i < N - 1; i++) d0[i] = P[P_MEM] * nrm(x[i] - (x[i - 1] + x[i + 1]) * 0.5);
  double h = total / (N - 1);
  V3 b(bead0[0], bead0[1], bead0[2]), vb, bp;
  double s = s0, wb = 1.0 / P[P_BEADM];
  double Rb = P[P_BEADR];
  // bending compliance from the bending stiffness B (N m^2): alpha = h^3 / (4 B)
  double at = (h * h * h / (4.0 * P[P_BEND])) / (dt * dt);
  // knots are stiffer in bending than the cord: compliance falls with the local thickness
  std::vector<double> atk(N, at);
  {
    double rmin = *std::min_element(rad, rad + N), rmax = *std::max_element(rad, rad + N);
    if (rmax > rmin)
      for (int i = 0; i < N; i++) atk[i] = at / (1.0 + (P[P_KSTIFF] - 1.0) * (rad[i] - rmin) / (rmax - rmin));
  }
  double mu_t = P[P_MU_T], mu_g = P[P_MU_G], mu_s = P[P_MU_S];
  int iters = (int)P[P_ITERS];
  int self_skip = (int)std::ceil(0.022 / h);
  double bead_excl = P[P_BEADH] / h + 2.0;

  std::vector<double> diag(N), off(N), rhs(N), lam(N);
  std::vector<V3> nn(N);
  auto ztab = [&](const V3& p) { return P[P_ZT] + P[P_TILTX] * p.x + P[P_TILTY] * (p.y + 0.27); };
  V3 nt(-P[P_TILTX], -P[P_TILTY], 1.0);
  nt = nt * (1.0 / nrm(nt));

  double T = ftimes[nframes - 1];
  long nsteps = (long)std::ceil(T / dt) + 1;
  int frame = 0;
  Pose prv = pose_at(ctrl, nctrl, ctrl_dt, 0.0, P[P_JAWK]);
  auto record = [&](int f) {
    for (int i = 0; i < N; i++) { out_x[3 * (f * N + i)] = x[i].x; out_x[3 * (f * N + i) + 1] = x[i].y; out_x[3 * (f * N + i) + 2] = x[i].z; }
    // bead centre and axis (rope tangent at the bead)
    int j = std::min(std::max((int)s, 0), N - 2);
    int j0 = std::max(j - 1, 0), j1 = std::min(j + 2, N - 1);
    V3 ax = x[j1] - x[j0];
    ax = ax * (1.0 / (nrm(ax) + 1e-12));
    double* q = out_b + 7 * f;
    q[0] = b.x; q[1] = b.y; q[2] = b.z; q[3] = ax.x; q[4] = ax.y; q[5] = ax.z; q[6] = s;
  };
  while (frame < nframes && ftimes[frame] <= 1e-9) record(frame++);
  int self_every = 4;
  for (long step = 1; step <= nsteps && frame < nframes; step++) {
    double t = step * dt;
    Pose cur = pose_at(ctrl, nctrl, ctrl_dt, t, P[P_JAWK]);
    // predict
    for (int i = 0; i < N; i++) { v[i].z -= 9.81 * dt; xp[i] = x[i]; x[i] += v[i] * dt; }
    vb.z -= 9.81 * dt; bp = b; b += vb * dt;

    // bending (towards a straight rod, or towards the initial curvature magnitude when MEM > 0)
    for (int k = 1; k < N - 1; k++) {
      int i = (step & 1) ? k : N - 1 - k;
      V3 C = x[i] - (x[i - 1] + x[i + 1]) * 0.5;
      if (d0[i] > 0) {
        double L = nrm(C);
        if (L > 1e-9) C = C * (1.0 - std::min(1.0, d0[i] / L));
      }
      double we = w[i] + 0.25 * (w[i - 1] + w[i + 1]);
      V3 dl = C * (-1.0 / (we + atk[i]));
      x[i] += dl * w[i];
      x[i - 1] -= dl * (0.5 * w[i - 1]);
      x[i + 1] -= dl * (0.5 * w[i + 1]);
    }

    // bead: keep it on the rope, free to slide between the two stoppers
    int bj;
    double bt;
    {
      int c = (int)s;
      double best = 1e18, sn = s;
      for (int j = std::max(c - 3, 0); j <= std::min(c + 3, N - 2); j++) {
        V3 e = x[j + 1] - x[j];
        double u = dot(b - x[j], e) / (dot(e, e) + 1e-18);
        u = u < 0 ? 0 : u > 1 ? 1 : u;
        V3 q = x[j] + e * u - b;
        double dd = dot(q, q);
        if (dd < best) { best = dd; sn = j + u; }
      }
      s = std::min(std::max(sn, smin), smax);
      bj = std::min(std::max((int)s, 0), N - 2);
      bt = s - bj;
      V3 q = x[bj] * (1 - bt) + x[bj + 1] * bt;
      V3 C = b - q;
      double wq = (1 - bt) * (1 - bt) * w[bj] + bt * bt * w[bj + 1];
      V3 dl = C * (-1.0 / (wb + wq));
      b += dl * wb;
      x[bj] -= dl * ((1 - bt) * w[bj]);
      x[bj + 1] -= dl * (bt * w[bj + 1]);
    }

    for (int it = 0; it < iters; it++) {
      // inextensibility: direct (tridiagonal) solve of the chain
      for (int i = 0; i < N - 1; i++) {
        V3 e = x[i + 1] - x[i];
        double L = nrm(e);
        nn[i] = e * (1.0 / (L + 1e-12));
        rhs[i] = -(L - rest[i]);
        diag[i] = w[i] + w[i + 1];
      }
      for (int i = 0; i < N - 2; i++) off[i] = -w[i + 1] * dot(nn[i], nn[i + 1]);
      for (int i = 1; i < N - 1; i++) {
        double f = off[i - 1] / diag[i - 1];
        diag[i] -= f * off[i - 1];
        rhs[i] -= f * rhs[i - 1];
      }
      lam[N - 2] = rhs[N - 2] / diag[N - 2];
      for (int i = N - 3; i >= 0; i--) lam[i] = (rhs[i] - off[i] * lam[i + 1]) / diag[i];
      for (int i = 0; i < N; i++) {
        V3 d;
        if (i > 0) d += nn[i - 1] * lam[i - 1];
        if (i < N - 1) d -= nn[i] * lam[i];
        x[i] += d * w[i];
      }

      // contacts: gripper, table
      Contacts ct{W, cur, prv, mu_g, P[P_MU_SIDE]};
      for (int i = 0; i < N; i++) {
        ct.gripper(x[i], xp[i], rad[i]);
        double pen = rad[i] - (x[i].z - ztab(x[i])) * nt.z;
        if (pen > 0) { x[i] += nt * pen; friction(x[i], xp[i], V3(), nt, pen, mu_t); }
      }
      ct.gripper(b, bp, Rb);
      {
        double pen = Rb - (b.z - ztab(b)) * nt.z;
        if (pen > 0) { b += nt * pen; friction(b, bp, V3(), nt, pen, mu_t); }
      }
    }

    // rope on rope, and rope on bead
    if (step % self_every == 0) {
      for (int i = 0; i < N; i++) {
        for (int j = i + self_skip; j < N; j++) {
          V3 d = x[j] - x[i];
          double R = rad[i] + rad[j], dd = dot(d, d);
          if (dd >= R * R || dd < 1e-14) continue;
          double D = std::sqrt(dd), pen = R - D;
          V3 n = d * (1.0 / D);
          V3 rel = (x[j] - xp[j]) - (x[i] - xp[i]);
          V3 tg = rel - n * dot(rel, n);
          double L = nrm(tg), lim = mu_s * pen;
          V3 f = L <= lim ? tg : tg * (lim / L);
          double wi = w[i] / (w[i] + w[j]), wj = 1 - wi;
          x[i] -= n * (pen * wi) - f * wi;
          x[j] += n * (pen * wj) - f * wj;
        }
        if (std::fabs(i - s) > bead_excl) {
          V3 d = x[i] - b;
          double R = rad[i] + Rb * 0.85, dd = dot(d, d);
          if (dd < R * R && dd > 1e-14) {
            double D = std::sqrt(dd), pen = R - D;
            V3 n = d * (1.0 / D);
            double wi = w[i] / (w[i] + wb);
            x[i] += n * (pen * wi);
            b -= n * (pen * (1 - wi));
          }
        }
      }
    }

    // velocities and damping
    double idt = 1.0 / dt, ad = std::max(0.0, 1.0 - P[P_ADAMP] * dt);
    for (int i = 0; i < N; i++) {
      v[i] = (x[i] - xp[i]) * (idt * ad);
      double sp = nrm(v[i]);
      if (sp > 3.0) v[i] = v[i] * (3.0 / sp);
    }
    vb = (b - bp) * (idt * ad);
    {
      double sp = nrm(vb);
      if (sp > 3.0) vb = vb * (3.0 / sp);
    }
    // internal (bending) damping
    double idamp = std::min(0.45, P[P_IDAMP] * dt);
    for (int i = 1; i < N - 1; i++) {
      V3 rel = v[i] - (v[i - 1] + v[i + 1]) * 0.5;
      V3 J = rel * (idamp / (w[i] + 0.25 * (w[i - 1] + w[i + 1])));
      v[i] -= J * w[i];
      v[i - 1] += J * (0.5 * w[i - 1]);
      v[i + 1] += J * (0.5 * w[i + 1]);
    }
    // friction of the bead sliding on the rope
    {
      V3 e = x[bj + 1] - x[bj];
      e = e * (1.0 / (nrm(e) + 1e-12));
      V3 vq = v[bj] * (1 - bt) + v[bj + 1] * bt;
      double vr = dot(vb - vq, e);
      double cut = std::min(std::fabs(vr), P[P_BEADFR] * 9.81 * dt);
      if (vr < 0) cut = -cut;
      double wq = (1 - bt) * (1 - bt) * w[bj] + bt * bt * w[bj + 1];
      V3 J = e * (cut / (wb + wq));
      vb -= J * wb;
      v[bj] += J * ((1 - bt) * w[bj]);
      v[bj + 1] += J * (bt * w[bj + 1]);
    }
    prv = cur;
    while (frame < nframes && ftimes[frame] <= t + 0.5 * dt) record(frame++);
    for (int i = 0; i < N; i += 7)
      if (!std::isfinite(x[i].x)) return 1;
  }
  while (frame < nframes) record(frame++);
  return 0;
}

// ---------------------------------------------------------------- rendering
// camera: R (9, world->camera), t (3), f, k1, k2, cx, cy
struct Cam {
  const double* c;
  inline V3 tc(const V3& p) const {
    return V3(c[0] * p.x + c[1] * p.y + c[2] * p.z + c[9], c[3] * p.x + c[4] * p.y + c[5] * p.z + c[10],
              c[6] * p.x + c[7] * p.y + c[8] * p.z + c[11]);
  }
  inline void px(const V3& q, double& u, double& v) const {
    double x = q.x / q.z, y = q.y / q.z, r2 = x * x + y * y;
    if (r2 > 1.6) r2 = 1.6;
    double d = 1 + c[13] * r2 + c[14] * r2 * r2;
    u = c[12] * x * d + c[15];
    v = c[12] * y * d + c[16];
  }
};

// rasterise triangles (world coordinates) with a z-buffer; if img != null shade with per-face colour
extern "C" void raster(const double* cam, const double* verts, const int* faces, int nf, const float* colors, int W, int H,
                       float* depth, uint8_t* img, const double* light) {
  Cam C{cam};
  for (int f = 0; f < nf; f++) {
    V3 p[3], q[3];
    double u[3], v[3];
    bool ok = true;
    for (int k = 0; k < 3; k++) {
      const double* s = verts + 3 * faces[3 * f + k];
      p[k] = V3(s[0], s[1], s[2]);
      q[k] = C.tc(p[k]);
      if (q[k].z < 0.03) { ok = false; break; }
      C.px(q[k], u[k], v[k]);
    }
    if (!ok) continue;
    double area = (u[1] - u[0]) * (v[2] - v[0]) - (u[2] - u[0]) * (v[1] - v[0]);
    if (std::fabs(area) < 1e-9) continue;
    int x0 = std::max(0, (int)std::floor(std::min({u[0], u[1], u[2]}))), x1 = std::min(W - 1, (int)std::ceil(std::max({u[0], u[1], u[2]})));
    int y0 = std::max(0, (int)std::floor(std::min({v[0], v[1], v[2]}))), y1 = std::min(H - 1, (int)std::ceil(std::max({v[0], v[1], v[2]})));
    if (x0 > x1 || y0 > y1) continue;
    double iz[3] = {1 / q[0].z, 1 / q[1].z, 1 / q[2].z};
    uint8_t col[3] = {0, 0, 0};
    if (img) {
      V3 n = cross(p[1] - p[0], p[2] - p[0]);
      n = n * (1.0 / (nrm(n) + 1e-15));
      // face normal towards the viewer
      V3 nc(cam[0] * n.x + cam[1] * n.y + cam[2] * n.z, cam[3] * n.x + cam[4] * n.y + cam[5] * n.z,
            cam[6] * n.x + cam[7] * n.y + cam[8] * n.z);
      if (dot(nc, q[0]) > 0) n = n * -1.0;
      double dif = std::max(0.0, n.x * light[0] + n.y * light[1] + n.z * light[2]);
      double amb = light[3] + 0.08 * n.z;
      for (int k = 0; k < 3; k++) col[k] = (uint8_t)std::min(255.0, colors[3 * f + k] * (amb + light[4] * dif));
    }
    double ia = 1.0 / area;
    for (int y = y0; y <= y1; y++)
      for (int x = x0; x <= x1; x++) {
        double w0 = ((u[1] - x) * (v[2] - y) - (u[2] - x) * (v[1] - y)) * ia;
        double w1 = ((u[2] - x) * (v[0] - y) - (u[0] - x) * (v[2] - y)) * ia;
        double w2 = 1 - w0 - w1;
        if (w0 < -1e-9 || w1 < -1e-9 || w2 < -1e-9) continue;
        float z = (float)(1.0 / (w0 * iz[0] + w1 * iz[1] + w2 * iz[2]));
        int id = y * W + x;
        if (z < depth[id]) {
          depth[id] = z;
          if (img) { img[3 * id] = col[0]; img[3 * id + 1] = col[1]; img[3 * id + 2] = col[2]; }
        }
      }
  }
}

static void convex_fill(const std::vector<std::pair<double, double>>& pts, int W, int H, float z, const float* rdepth, uint8_t* mask) {
  // monotone chain hull, then scanlines
  std::vector<std::pair<double, double>> p = pts, hull;
  std::sort(p.begin(), p.end());
  auto cr = [](const std::pair<double, double>& o, const std::pair<double, double>& a, const std::pair<double, double>& b) {
    return (a.first - o.first) * (b.second - o.second) - (a.second - o.second) * (b.first - o.first);
  };
  for (int pass = 0; pass < 2; pass++) {
    size_t base = hull.size();
    for (size_t i = 0; i < p.size(); i++) {
      const auto& q = pass ? p[p.size() - 1 - i] : p[i];
      while (hull.size() >= base + 2 && cr(hull[hull.size() - 2], hull.back(), q) <= 0) hull.pop_back();
      hull.push_back(q);
    }
    hull.pop_back();
  }
  if (hull.size() < 3) return;
  double ymin = 1e9, ymax = -1e9;
  for (auto& q : hull) { ymin = std::min(ymin, q.second); ymax = std::max(ymax, q.second); }
  for (int y = std::max(0, (int)std::ceil(ymin)); y <= std::min(H - 1, (int)std::floor(ymax)); y++) {
    double xl = 1e9, xr = -1e9;
    for (size_t i = 0; i < hull.size(); i++) {
      auto a = hull[i], b = hull[(i + 1) % hull.size()];
      if ((a.second - y) * (b.second - y) > 0) continue;
      if (std::fabs(a.second - b.second) < 1e-12) { xl = std::min({xl, a.first, b.first}); xr = std::max({xr, a.first, b.first}); continue; }
      double x = a.first + (y - a.second) * (b.first - a.first) / (b.second - a.second);
      xl = std::min(xl, x);
      xr = std::max(xr, x);
    }
    for (int x = std::max(0, (int)std::ceil(xl)); x <= std::min(W - 1, (int)std::floor(xr)); x++)
      if (!rdepth || z < rdepth[y * W + x]) mask[y * W + x] = 1;
  }
}

// visible silhouette of the rope (chain of tapered capsules) and the bead (hexagonal ring), occluded by rdepth
static void rope_mask_draw(const double* cam, const double* X, const double* rad, int N, const double* bead, double Rb,
                           double Hb, const float* rdepth, int W, int H, uint8_t* mask) {
  Cam C{cam};
  std::vector<double> u(N), v(N), z(N), r(N);
  for (int i = 0; i < N; i++) {
    V3 q = C.tc(V3(X[3 * i], X[3 * i + 1], X[3 * i + 2]));
    if (q.z < 0.03) q.z = 0.03;
    C.px(q, u[i], v[i]);
    z[i] = q.z;
    r[i] = cam[12] * rad[i] / q.z;
  }
  for (int i = 0; i < N - 1; i++) {
    double du = u[i + 1] - u[i], dv = v[i + 1] - v[i], L2 = du * du + dv * dv + 1e-12;
    double rm = std::max(r[i], r[i + 1]);
    int x0 = std::max(0, (int)std::floor(std::min(u[i], u[i + 1]) - rm)), x1 = std::min(W - 1, (int)std::ceil(std::max(u[i], u[i + 1]) + rm));
    int y0 = std::max(0, (int)std::floor(std::min(v[i], v[i + 1]) - rm)), y1 = std::min(H - 1, (int)std::ceil(std::max(v[i], v[i + 1]) + rm));
    for (int y = y0; y <= y1; y++)
      for (int x = x0; x <= x1; x++) {
        int id = y * W + x;
        if (mask[id]) continue;
        double t = ((x - u[i]) * du + (y - v[i]) * dv) / L2;
        t = t < 0 ? 0 : t > 1 ? 1 : t;
        double ex = x - u[i] - t * du, ey = y - v[i] - t * dv, rt = r[i] + t * (r[i + 1] - r[i]);
        if (ex * ex + ey * ey <= rt * rt) {
          if (!rdepth || z[i] + t * (z[i + 1] - z[i]) - rad[i] < rdepth[id]) mask[id] = 1;
        }
      }
  }
  if (Rb > 0) {
    V3 c(bead[0], bead[1], bead[2]), ax(bead[3], bead[4], bead[5]);
    ax = ax * (1.0 / (nrm(ax) + 1e-12));
    V3 ref = std::fabs(ax.z) < 0.9 ? V3(0, 0, 1) : V3(1, 0, 0);
    V3 e1 = cross(ax, ref);
    e1 = e1 * (1.0 / nrm(e1));
    V3 e2 = cross(ax, e1);
    std::vector<std::pair<double, double>> pts;
    for (int side = -1; side <= 1; side += 2)
      for (int k = 0; k < 8; k++) {
        double th = k * M_PI / 4 + M_PI / 8;
        V3 p = c + ax * (side * Hb) + e1 * (Rb * std::cos(th)) + e2 * (Rb * std::sin(th));
        V3 q = C.tc(p);
        if (q.z < 0.03) return;
        double a, b;
        C.px(q, a, b);
        pts.push_back({a, b});
      }
    convex_fill(pts, W, H, (float)(C.tc(c).z - Rb), rdepth, mask);
  }
}

extern "C" void rope_mask(const double* cam, const double* X, const double* rad, int N, const double* bead, double Rb,
                          double Hb, const float* rdepth, int W, int H, uint8_t* mask) {
  std::memset(mask, 0, (size_t)W * H);
  rope_mask_draw(cam, X, rad, N, bead, Rb, Hb, rdepth, W, H, mask);
}

// ---------------------------------------------------------------- fitting only (not used by sim.py)
// The error of score.py between two silhouettes, used to fit the parameters. dt_truth = distance of every pixel to
// the truth.
// minimum cost assignment of the n rows to distinct columns (n <= m), returns row of every column
static void hungarian(const std::vector<float>& C, int n, int m, std::vector<int>& p) {
  std::vector<double> u(n + 1, 0), v(m + 1, 0), minv(m + 1);
  std::vector<int> way(m + 1, 0);
  std::vector<char> used(m + 1);
  p.assign(m + 1, 0);
  for (int i = 1; i <= n; i++) {
    p[0] = i;
    int j0 = 0;
    std::fill(minv.begin(), minv.end(), 1e18);
    std::fill(used.begin(), used.end(), 0);
    do {
      used[j0] = 1;
      int i0 = p[j0], j1 = 0;
      double delta = 1e18;
      for (int j = 1; j <= m; j++)
        if (!used[j]) {
          double cur = C[(size_t)(i0 - 1) * m + j - 1] - u[i0] - v[j];
          if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
          if (minv[j] < delta) { delta = minv[j]; j1 = j; }
        }
      for (int j = 0; j <= m; j++)
        if (used[j]) { u[p[j]] += delta; v[j] -= delta; }
        else minv[j] -= delta;
      j0 = j1;
    } while (p[j0] != 0);
    do {
      int j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0);
  }
}

// the error measure of score.py (earth mover's distance of the unshared pixels) with K samples instead of 160
static double mask_loss_box(const uint8_t* pred, const uint8_t* truth, const float* dt_truth, int W, int H, int px0, int px1,
                            int py0, int py1, const int* tb) {
  const int K = 56;
  int x0 = W, x1 = -1, y0 = H, y1 = -1;
  long np = 0, nt = 0;
  int bx0 = std::min(px0, tb[0]), bx1 = std::max(px1, tb[1]), by0 = std::min(py0, tb[2]), by1 = std::max(py1, tb[3]);
  static std::vector<int> A, B;
  A.clear();
  B.clear();
  for (int y = by0; y <= by1; y++)
    for (int x = bx0; x <= bx1; x++) {
      int id = y * W + x;
      if (pred[id] | truth[id]) {
        np += pred[id] ? 1 : 0;
        nt += truth[id] ? 1 : 0;
        if (pred[id] && !truth[id]) A.push_back(id);
        if (truth[id] && !pred[id]) B.push_back(id);
        x0 = std::min(x0, x); x1 = std::max(x1, x); y0 = std::min(y0, y); y1 = std::max(y1, y);
      }
    }
  if (!nt) return -1;
  if (!np) return 100;
  long na = (long)A.size(), nb = (long)B.size(), n = std::max(na, nb);
  if (!n) return 0;
  int k = (int)std::min<long>(K, n);
  auto sample = [&](const std::vector<int>& q) {
    int m = (int)std::lround((double)k * (double)q.size() / (double)n);
    std::vector<int> out(m);
    for (int i = 0; i < m; i++) out[i] = q[m > 1 ? (size_t)std::lround((double)i * (q.size() - 1) / (m - 1)) : 0];
    return out;
  };
  std::vector<int> a = sample(A), b = sample(B);
  // chamfer distance to the prediction inside the bounding box (for unmatched truth pixels)
  int w = x1 - x0 + 1, h = y1 - y0 + 1, s = w + 2;
  static std::vector<float> d;
  if (a.size() < b.size()) {
    d.assign((size_t)(w + 2) * (h + 2), 1e6f);
    for (int y = 0; y < h; y++)
      for (int x = 0; x < w; x++)
        if (pred[(y + y0) * W + x + x0]) d[(y + 1) * s + x + 1] = 0;
    const float ca = 1.0f, cb = 1.4f;
    for (int y = 1; y <= h; y++)
      for (int x = 1; x <= w; x++) {
        float* p = &d[y * s + x];
        float m = p[0];
        m = std::min(m, p[-1] + ca); m = std::min(m, p[-s] + ca); m = std::min(m, p[-s - 1] + cb); m = std::min(m, p[-s + 1] + cb);
        p[0] = m;
      }
    for (int y = h; y >= 1; y--)
      for (int x = w; x >= 1; x--) {
        float* p = &d[y * s + x];
        float m = p[0];
        m = std::min(m, p[1] + ca); m = std::min(m, p[s] + ca); m = std::min(m, p[s + 1] + cb); m = std::min(m, p[s - 1] + cb);
        p[0] = m;
      }
  }
  bool swap = a.size() > b.size();
  const std::vector<int>& rows = swap ? b : a;
  const std::vector<int>& cols = swap ? a : b;
  int nr = (int)rows.size(), nc = (int)cols.size();
  double t = 0;
  std::vector<int> p;
  if (nr > 0) {
    static std::vector<float> C;
    C.resize((size_t)nr * nc);
    for (int i = 0; i < nr; i++) {
      int yi = rows[i] / W, xi = rows[i] % W;
      for (int j = 0; j < nc; j++) {
        float dy = (float)(cols[j] / W - yi), dx = (float)(cols[j] % W - xi);
        C[(size_t)i * nc + j] = std::sqrt(dx * dx + dy * dy);
      }
    }
    hungarian(C, nr, nc, p);
  } else {
    p.assign(nc + 1, 0);
  }
  for (int j = 1; j <= nc; j++) {
    if (p[j]) {
      int i = p[j] - 1;
      int yi = rows[i] / W, xi = rows[i] % W, yj = cols[j - 1] / W, xj = cols[j - 1] % W;
      t += std::hypot((double)(xi - xj), (double)(yi - yj));
    } else {
      int id = cols[j - 1];
      if (swap) t += dt_truth[id];  // unmatched predicted pixel: distance to the truth
      else t += d[(id / W - y0 + 1) * s + id % W - x0 + 1];  // unmatched truth pixel: distance to the prediction
    }
  }
  return std::min(100.0, t / k * (double)n / (double)std::max(np, nt));
}

// fitting helper: silhouette loss of every frame against the truth, scanning only bounding boxes
extern "C" void eval_frames(const double* cam, int F, const double* X, const double* rad, int N, const double* B, double Rb,
                            double Hb, const float* depth, const uint8_t* truth, const float* dt, const int* tbox, int W, int H,
                            double* out) {
  std::vector<uint8_t> mask((size_t)W * H, 0);
  size_t WH = (size_t)W * H;
  for (int k = 0; k < F; k++) {
    const double* Xk = X + 3 * (size_t)N * k;
    const double* bk = B + 7 * (size_t)k;
    Cam C{cam};
    // bounding box of everything that can be drawn
    double u0 = 1e9, u1 = -1e9, v0 = 1e9, v1 = -1e9;
    for (int i = 0; i <= N; i++) {
      const double* p = i < N ? Xk + 3 * i : bk;
      V3 q = C.tc(V3(p[0], p[1], p[2]));
      if (q.z < 0.03) q.z = 0.03;
      double u, v, r = cam[12] * (i < N ? rad[i] : 1.8 * Rb) / q.z + 2;
      C.px(q, u, v);
      u0 = std::min(u0, u - r); u1 = std::max(u1, u + r); v0 = std::min(v0, v - r); v1 = std::max(v1, v + r);
    }
    int x0 = (int)std::max(0.0, std::min((double)W - 1, std::floor(u0))), x1 = (int)std::max(0.0, std::min((double)W - 1, std::ceil(u1)));
    int y0 = (int)std::max(0.0, std::min((double)H - 1, std::floor(v0))), y1 = (int)std::max(0.0, std::min((double)H - 1, std::ceil(v1)));
    rope_mask_draw(cam, Xk, rad, N, bk, Rb, Hb, depth + WH * k, W, H, mask.data());
    out[k] = mask_loss_box(mask.data(), truth + WH * k, dt + WH * k, W, H, x0, x1, y0, y1, tbox + 4 * k);
    for (int y = y0; y <= y1; y++) std::memset(&mask[(size_t)y * W + x0], 0, x1 - x0 + 1);
  }
}

extern "C" double mask_loss(const uint8_t* pred, const uint8_t* truth, const float* dt_truth, int W, int H) {
  int tb[4] = {0, W - 1, 0, H - 1};
  return mask_loss_box(pred, truth, dt_truth, W, H, 0, W - 1, 0, H - 1, tb);
}
