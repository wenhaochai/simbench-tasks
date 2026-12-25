// Discrete element solver for rough grains. Units mm, s. Impulses in units of grain mass.
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstdio>
using namespace std;

struct V {
    float x, y, z;
    V operator+(V a) const {
        return {x+a.x, y+a.y, z+a.z};
    }
    V operator-(V a) const {
        return {x-a.x, y-a.y, z-a.z};
    }
    V operator*(float a) const {
        return {x*a, y*a, z*a};
    }
    float dot(V a) const {
        return x*a.x+y*a.y+z*a.z;
    }
    V cross(V a) const {
        return {y*a.z-z*a.y, z*a.x-x*a.z, x*a.y-y*a.x};
    }
    float sq() const {
        return dot(*this);
    }
};

struct Triangle {
    V a, b, c, n, s1, s2, s3;
    void init(V p, V q, V r) {
        a = p;
        b = q;
        c = r;
        V t = (b-a).cross(c-a);
        n = t*(1/sqrtf(t.sq()));
        s1 = n.cross(b-a);
        s2 = n.cross(c-b);
        s3 = n.cross(a-c);
    }
    static V delta(V p, V a, V b) {
        V q = p-a, u = b-a;
        return q-u*clamp(q.dot(u)/u.sq(), 0.f, 1.f);
    }

    // For a point near the sheet, return the vector from the nearest point on
    // the triangle. The direction implicitly selects the contacting side.
    V diff(V p, float radius) const {
        float d = (p-a).dot(n);
        if (fabsf(d) > radius) return n*d;
        if ((p-a).dot(s1) >= 0 && (p-b).dot(s2) >= 0 && (p-c).dot(s3) >= 0) return n*d;
        V u = delta(p, a, b), v = delta(p, b, c), w = delta(p, c, a);
        if (v.sq() < u.sq()) u = v;
        return w.sq() < u.sq() ? w:u;
    }
};

struct Tool {
    V pos, axis[3];
    V apply(V p) const {
        return pos+axis[0]*p.x+axis[1]*p.y+axis[2]*p.z;
    }
    V invert(V p) const {
        V a = p-pos;
        return {a.dot(axis[0]), a.dot(axis[1]), a.dot(axis[2])};
    }
};

struct Vessel {
    float x, y, hx, hy, floor, rim;
};

struct Params {
    float dt, mu, scoop, wall, bounce, depth, its, sleep, drag, yaw;
};

struct Cache {
    struct Pair {
        int j;
        V impulse;
    };
    Pair pairs[14];
    int size = 0;
    V get(int j) {
        for (int l = 0; l < size; l++) if (pairs[l].j == j) return pairs[l].impulse;
        return {};
    }
    void add(int j, V imp) {
        if (size < 14) pairs[size++] = {j, imp};
    }
};

// One constraint on particle i. The other body j can be another particle or
// the zero-velocity slot N for a fixed support. For a kinematic contact the
// support velocity is included in goal. inv is the effective mass.
struct Contact {
    int j, key;
    V n, goal, imp;
    float mu, inv;
};
static constexpr int H = 1<<19;

struct Solver {
    int N;
    Params par;
    float *rad;
    V* p;
    float invDt, skin, invCell;
    vector<V> vel;
    vector<Cache> cache;
    vector<int> start, rest, head, nxt, cells;
    vector<Contact> cons;
    vector<int> active;
    Vessel bin[2];
    float cs, sn;

    // The strides let us visit adjacent cells by adding offsets to one hash.
    // Bucket collisions are filtered by exact distance checks.
    int hash(V a) {
        return ((int) floorf(a.x*invCell)+113*(int) floorf(a.y*invCell)+12997*(int) floorf(a.z*invCell))&(H-1);
    }
    Solver(int n, V *P, float *R, Params Pm, Vessel *vs)
        : N(n), par(Pm), rad(R), p(P), vel(n+1), cache(n), start(n+1), rest(n), head(H, -1), nxt(n), cells(n) {
        invDt = 1/par.dt;
        skin = .45f;
        invCell = 1/(2 * *max_element(rad, rad+n)+skin+.01f);
        cs = cosf(par.yaw);
        sn = sinf(par.yaw);
        bin[0] = vs[0];
        bin[1] = vs[1];
        cons.reserve(n*6);
        for (int i = 0; i < N; i++) insert(i);
    }
    void insert(int i) {
        int k = hash(p[i]);
        cells[i] = k;
        nxt[i] = head[k];
        head[k] = i;
    }
    void update(int i) {
        int k = cells[i];
        if (hash(p[i]) == k) return;
        int* it = &head[k];
        while (*it != i) it = &nxt[*it];
        *it = nxt[i];
        insert(i);
    }
    void add(int i, int j, int key, V norm, float gap, float mu, V speed = {}) {
        // Bias velocity for overlap, or speculative contact if still separated
        float b = (gap > 0 ? -gap:min(1.2f, -gap*.27f))*invDt;
        V diff = vel[i]-(j == N ? speed:vel[j]);
        float closing = -norm.dot(diff);
        if (closing > 140 && gap < .15f) b = max(b, par.bounce*closing);
        V last = cache[i].get(key)*.93f;
        cons.push_back({j, key, norm, speed+norm*b, last, mu, j == N ? 1.f:.5f});
    }
    void fixed(int i, int id, V q, float d, float mu, V speed = {}) {
        if (q.sq() < (d+skin)*(d+skin) && q.sq() > 1.e-9f) {
            float a = sqrtf(q.sq());
            add(i, N, id, q*(1/a), a-d, mu, speed);
        }
    }

    // Negative contact keys distinguish fixed surfaces from particle indices.
    // The tray (-8) is rotated. The white box (-4) is axis aligned.
    void vessel(int i, const Vessel &a, int id) {
        V b = p[i]-V{a.x, a.y, a.floor};
        if (id == -8) {
            if (b.y< -95 || b.y > 95) return;
            b = V{b.x*cs+b.y*sn, b.y*cs-b.x*sn, b.z};
        }
        auto rotate = [&](V u) {
            return id == -8 ? V{cs*u.x-sn*u.y, sn*u.x+cs*u.y, u.z}:u;
        };
        float r = rad[i], d = r+skin, dx = a.hx-fabsf(b.x), dy = a.hy-fabsf(b.y), h = a.rim-a.floor;
        if (b.z > h+d || dx< -d-3 || dy< -d-3) return;
        if (b.z < d && dx > 0 && dy > 0 && b.z> -6) add(i, N, id, {0, 0, 1}, b.z-r, par.wall);
        if (b.z< -4) return;
        if (id == -8 && dx < 15 && dy < 15 && dx > -1 && dy > -1) {  // rounded inner corners
            float a = 12-dx, c = 12-dy;
            if (a > 0 && c > 0) {
                float dist = sqrtf(a*a+c*c);
                if (dist > 12-d && b.z <= h) add(i, N, -20, rotate({(b.x > 0 ? -a:a)/dist, (b.y > 0 ? -c:c)/dist, 0}), 12-dist-r, par.wall);
            }
        }
        float z = max(b.z-h, 0.f);
        if (dx < d && dy >= -1) fixed(i, id+1, rotate({(b.x > 0 ? -1:1)*(dx+1), 0, z}), r+1, par.wall);
        if (dy < d && dx >= -1) fixed(i, id+2, rotate({0, (b.y > 0 ? -1:1)*(dy+1), z}), r+1, par.wall);
    }
    void step(const Tool &tool, const Tool &next, Triangle *faces) {
        cons.clear();
        active.clear();
        for (int i = 0; i < N; i++) {
            bool asleep = rest[i] >= int(par.sleep);
            V x = p[i];
            float r = rad[i];
            int first = cons.size();
            // Only contacts with a kinematic triangle can impart tool velocity.
            if ((x-tool.pos).sq() < 180*180) {
                V a = tool.invert(x);
                float d = r+par.depth;
                if (a.x> -40 && a.x < 180 && fabsf(a.y) < 90 && a.z< -15 && a.z> -130) {
                    for (int k = 0; k < 4; k++) {
                        V u = faces[k].diff(a, d+skin);
                        float dist2 = u.sq();
                        if (dist2 < (d+skin)*(d+skin) && dist2 > 1e-9f) {
                            V near = a-u, pt = tool.apply(near);
                            fixed(i, -10-k, x-pt, d, par.scoop, (next.apply(near)-pt)*invDt);
                        }
                    }
                }
            }
            if (first != int(cons.size())) {
                asleep = false;
                rest[i] = 0;
            }
            // Only permit sleeping in the beds and on the table. Suspended material
            // must react immediately to changes in support from underneath.
            if (x.z > 55 || (x.y > 36 && x.z > 18)) {
                asleep = false;
                rest[i] = 0;
            }
            if (asleep) continue;
            active.push_back(i);
            start[active.size()-1] = first;
            if (x.z< -47+r+skin) add(i, N, -1, {0, 0, 1}, x.z+47-r, par.wall);
            vessel(i, bin[0], -4);
            vessel(i, bin[1], -8);

            // Query the 27 adjacent buckets. A sleeping neighbor supports load
            // like a wall until disturbed by an impact or compression.
            int c = cells[i];
            for (int dz = -12997; dz <= 12997; dz += 12997) for (int dy = -113; dy <= 113; dy += 113) {
                int l = c+dz+dy;
                for (int k = l-1; k <= l+1; k++) for (int j = head[k&(H-1)]; j != -1; j = nxt[j]) {
                    V q = x-p[j];
                    float d = r+rad[j], sq = q.sq();
                    if (sq >= (d+skin)*(d+skin) || j == i) continue;
                    bool still = rest[j] >= int(par.sleep);
                    if (!still && j < i) continue;
                    float distance = sqrtf(sq+1.e-12f);
                    if (still && (vel[i].sq() > 390 || distance < d-.095f)) rest[j] = 0;
                    add(i, still ? N:j, j, q*(1/distance), distance-d, par.mu);
                }
            }
        }
        start[active.size()] = cons.size();
        for (int i:active) {
            vel[i] = vel[i]*(1-par.drag*par.dt);
            vel[i].z -= 9810*par.dt;
        }
        // Warm-start contact impulses, then solve normal and dry friction constraints.
        int count = active.size();
        for (int a = 0; a < count; a++) {
            int i = active[a];
            V v = vel[i];
            for (int k = start[a]; k < start[a+1]; k++) {
                auto &c = cons[k];
                v = v+c.imp;
                if (c.j < N) vel[c.j] = vel[c.j]-c.imp;
            }
            vel[i] = v;
        }

        // Alternate sweep order. Project each accumulated impulse into the
        // Coulomb cone and apply only the difference to the two velocities.
        for (int it = 0; it < int(par.its); it++) {
            for (int m = 0; m < count; m++) {
                int a = (it&1) ? count-1-m:m;
                int i = active[a];
                V v = vel[i];
                for (int k = start[a]; k < start[a+1]; k++) {
                    auto &c = cons[k];
                    int j = c.j;
                    V u = c.imp+(c.goal-v+vel[j])*c.inv;
                    float fn = c.n.dot(u);
                    if (fn <= 0) u = {};
                    else {
                        V normal = c.n*fn, t = u-normal;
                        float cap = c.mu*fn;
                        if (t.sq() > cap*cap) u = normal+t*(cap/sqrtf(t.sq()));
                    }
                    V change = u-c.imp;
                    c.imp = u;
                    v = v+change;
                    if (j < N) vel[j] = vel[j]-change;
                }
                vel[i] = v;
            }
        }
        for (int a = 0; a < count; a++) {
            int i = active[a];

            // Save impulses for warm starting and advance by one substep.
            auto &history = cache[i];
            history.size = 0;
            for (int k = start[a]; k < start[a+1]; k++) {
                auto &c = cons[k];
                if (c.imp.sq() > 1e-5f) history.add(c.key, c.imp);
            }
            if (vel[i].sq() < 90) {
                if (++rest[i] >= int(par.sleep)) vel[i] = {};
            } else rest[i] = 0;
            p[i] = p[i]+vel[i]*par.dt;
            update(i);
        }
    }
};

extern "C" void simulate(int n, V *pos, float *rad, int frames, int steps, int settle,
                         const Tool* tool, V* scoop, Vessel* vs, Params* params, V* result) {
    Solver solver(n, pos, rad, *params, vs);
    Triangle sides[4];
    int order[5] = {0, 1, 3, 2, 0};
    for (int i = 0; i < 4; i++) sides[i].init(scoop[order[i]], scoop[order[i+1]], scoop[4]);

    // Hold the tool still during bed preparation. Thereafter sample the
    // simulation at video rate, using every intermediate pose for contact.
    for (int i = -settle; i <= (frames-1)*steps; i++) {
        if (i >= 0 && i%steps == 0) copy(pos, pos+n, result+(i/steps)*n);
        if (i < (frames-1)*steps) solver.step(tool[max(0, i)], tool[max(0, i+1)], sides);
    }
}
