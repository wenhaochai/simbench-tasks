/* Position-based dynamics of spherical beads: gravity, table contact and friction, bead-bead contact and
   friction, contact and friction with two kinematic brushes (oriented boxes).
   Build: gcc -O3 -ffast-math -funroll-loops -shared -fPIC beads.c -o beads.so -lm */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define G 9.81f
#define HN 8192

typedef struct {
    float r, mu_t, mu_b, mu_br, width, thick, length, stiff, kz, damp, maxpush, dz, cohesion, tipsoft, bend;
} Par;

static inline unsigned hsh(int i, int j, int k) { return ((unsigned)(i * 73856093) ^ (unsigned)(j * 19349663) ^ (unsigned)(k * 83492791)) & (HN - 1); }

/* pose: nsteps x 2 x 12 = tip xyz, u xyz, v xyz, w xyz (w points down the bristles to the tip)
   out: nrec x n x 3 */
void simulate(int n, const float *x0, const float *rad, int nsteps, const float *pose, int every, int iters,
              float dt, float table, const float *par_, float *out)
{
    const Par *p = (const Par *)par_;
    float *x = malloc(sizeof(float) * 3 * n), *v = calloc(3 * n, sizeof(float)), *xp = malloc(sizeof(float) * 3 * n);
    int *head = malloc(sizeof(int) * HN), *next = malloc(sizeof(int) * n);
    int *pairs = malloc(sizeof(int) * 2 * 24 * n);
    char *awake = malloc(n);
    memcpy(x, x0, sizeof(float) * 3 * n);
    float rmax = 0;
    for (int i = 0; i < n; i++) if (rad[i] > rmax) rmax = rad[i];
    float skin = 0.7f * rmax, cell = 2.0f * rmax + skin;
    float *xl = malloc(sizeof(float) * 3 * n);
    int rec = 0, np = 0, built = 0;
    float vmax2 = 1.0f;
    for (int s = 0; s < nsteps; s++) {
        if (s % every == 0) { memcpy(out + 3 * n * rec, x, sizeof(float) * 3 * n); rec++; }
        const float *P = pose + 24 * s, *Q = pose + 24 * (s ? s - 1 : 0);
        float damp = 1.0f - p->damp;
        /* nothing moves and no brush is near the table: the state cannot change */
        if (s > 24 && vmax2 < 1e-4f) {
            int near = 0;
            for (int arm = 0; arm < 2; arm++) {
                const float *B = P + 12 * arm;
                if (B[2] + p->dz - 0.5f * p->width * fabsf(B[5]) - 0.5f * p->thick <= table + 6 * rmax) near = 1;
            }
            if (!near) continue;
        }
        for (int i = 0; i < n; i++) {
            float *a = x + 3 * i, *b = v + 3 * i;
            memcpy(xp + 3 * i, a, 12);
            b[2] -= G * dt;
            for (int k = 0; k < 3; k++) a[k] += b[k] * dt;
        }
        /* Verlet neighbour list, rebuilt when a bead has moved half the skin */
        if (built) {
            float lim2 = 0.25f * skin * skin;
            for (int i = 0; i < n; i++) {
                float dx = x[3 * i] - xl[3 * i], dy = x[3 * i + 1] - xl[3 * i + 1], dz = x[3 * i + 2] - xl[3 * i + 2];
                if (dx * dx + dy * dy + dz * dz > lim2) { built = 0; break; }
            }
        }
        if (!built) {
            for (int h = 0; h < HN; h++) head[h] = -1;
            np = 0;
            for (int i = 0; i < n; i++) {
                float *a = x + 3 * i;
                int ci = (int)floorf(a[0] / cell), cj = (int)floorf(a[1] / cell), ck = (int)floorf(a[2] / cell);
                unsigned seen[27]; int ns = 0;
                for (int di = -1; di <= 1; di++) for (int dj = -1; dj <= 1; dj++) for (int dk = -1; dk <= 1; dk++) {
                    unsigned h = hsh(ci + di, cj + dj, ck + dk);
                    if (head[h] < 0) continue;
                    int dup = 0;
                    for (int q = 0; q < ns; q++) if (seen[q] == h) { dup = 1; break; }
                    if (dup) continue;
                    seen[ns++] = h;
                    for (int j = head[h]; j >= 0; j = next[j]) {
                        float *c = x + 3 * j;
                        float dx = a[0] - c[0], dy = a[1] - c[1], dz = a[2] - c[2], lim = rad[i] + rad[j] + skin;
                        if (dx * dx + dy * dy + dz * dz < lim * lim && np < 24 * n) { pairs[2 * np] = i; pairs[2 * np + 1] = j; np++; }
                    }
                }
                unsigned h = hsh(ci, cj, ck);
                next[i] = head[h]; head[h] = i;
            }
            memcpy(xl, x, sizeof(float) * 3 * n);
            built = 1;
        }
        for (int it = 0; it < iters; it++) {
            /* bead-bead */
            for (int q = 0; q < np; q++) {
                int i = pairs[2 * q], j = pairs[2 * q + 1];
                float *a = x + 3 * i, *c = x + 3 * j;
                float d[3] = {a[0] - c[0], a[1] - c[1], a[2] - c[2]};
                float l2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2], rs = rad[i] + rad[j];
                if (l2 >= rs * rs || l2 < 1e-12f) continue;
                float l = sqrtf(l2), pen = rs - l, nx[3] = {d[0] / l, d[1] / l, d[2] / l};
                float rel[3];
                for (int k = 0; k < 3; k++) rel[k] = (a[k] - xp[3 * i + k]) - (c[k] - xp[3 * j + k]);
                float rn = rel[0] * nx[0] + rel[1] * nx[1] + rel[2] * nx[2];
                for (int k = 0; k < 3; k++) rel[k] -= rn * nx[k];
                float tl = sqrtf(rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2]);
                float f = tl > 1e-9f ? fminf(1.0f, p->mu_b * pen / tl) : 0;
                for (int k = 0; k < 3; k++) {
                    float co = 0.5f * (0.8f * pen * nx[k] - f * rel[k]);
                    a[k] += co; c[k] -= co;
                }
            }
            /* brushes */
            for (int arm = 0; arm < 2; arm++) {
                const float *B = P + 12 * arm, *B0 = Q + 12 * arm;
                const float *tip = B, *U = B + 3, *V = B + 6, *W = B + 9;
                float hu = 0.5f * p->width, hv = 0.5f * p->thick, L = p->length;
                float tz = tip[2] + p->dz;
                if (tz - hu * fabsf(U[2]) - hv > table + 6 * rmax) continue;
                for (int i = 0; i < n; i++) {
                    float *a = x + 3 * i; float r = rad[i];
                    float d[3] = {a[0] - tip[0], a[1] - tip[1], a[2] - tip[2] - p->dz};
                    float w = d[0] * W[0] + d[1] * W[1] + d[2] * W[2];
                    if (w > r || w < -L - r) continue;
                    float u = d[0] * U[0] + d[1] * U[1] + d[2] * U[2];
                    if (fabsf(u) > hu + r) continue;
                    float vv = d[0] * V[0] + d[1] * V[1] + d[2] * V[2];
                    /* bristle plate is thinner towards the tip and can bend back */
                    float h = hv * (1.0f - p->tipsoft * fmaxf(0.0f, 1.0f + w / L));
                    if (fabsf(vv) > h + r) continue;
                    float best = 1e9f, nb[3] = {0, 0, 0};
                    float pen[4] = {h + r - vv, h + r + vv, hu + r - u, hu + r + u};
                    for (int f = 0; f < 4; f++) {
                        const float *ax = f < 2 ? V : U; float sg = (f & 1) ? -1.0f : 1.0f;
                        if (pen[f] < best) { best = pen[f]; nb[0] = sg * ax[0]; nb[1] = sg * ax[1]; nb[2] = sg * ax[2]; }
                    }
                    float ptip = r - w;
                    if (ptip < best && a[2] + W[2] * ptip > table + r) { best = ptip; nb[0] = W[0]; nb[1] = W[1]; nb[2] = W[2]; }
                    nb[2] *= p->kz;
                    float nl = sqrtf(nb[0] * nb[0] + nb[1] * nb[1] + nb[2] * nb[2]);
                    if (nl < 0.2f) nl = 0.2f;
                    for (int k = 0; k < 3; k++) nb[k] /= nl;
                    float push = fminf(best * p->stiff, p->maxpush);
                    /* friction against the moving brush point */
                    float rel[3];
                    float u0 = u, v0 = vv, w0 = w;
                    for (int k = 0; k < 3; k++) {
                        float now = tip[k] + u0 * U[k] + v0 * V[k] + w0 * W[k];
                        float was = B0[k] + u0 * B0[3 + k] + v0 * B0[6 + k] + w0 * B0[9 + k];
                        rel[k] = (a[k] - xp[3 * i + k]) - (now - was);
                    }
                    float rn = rel[0] * nb[0] + rel[1] * nb[1] + rel[2] * nb[2];
                    for (int k = 0; k < 3; k++) rel[k] -= rn * nb[k];
                    float tl = sqrtf(rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2]);
                    float f = tl > 1e-9f ? fminf(1.0f, p->mu_br * push / tl) : 0;
                    for (int k = 0; k < 3; k++) a[k] += push * nb[k] - f * rel[k];
                }
            }
            /* table */
            for (int i = 0; i < n; i++) {
                float *a = x + 3 * i; float pen = table + rad[i] - a[2];
                if (pen <= 0) continue;
                a[2] += pen;
                float dx = a[0] - xp[3 * i], dy = a[1] - xp[3 * i + 1], tl = sqrtf(dx * dx + dy * dy);
                if (tl > 1e-10f) { float f = fminf(1.0f, p->mu_t * pen / tl); a[0] -= f * dx; a[1] -= f * dy; }
            }
        }
        for (int i = 0; i < 3 * n; i++) v[i] = (x[i] - xp[i]) / dt * damp;
        vmax2 = 0;
        for (int i = 0; i < n; i++) {
            float *b = v + 3 * i; float s2 = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
            if (s2 > 0.36f) { float f = 0.6f / sqrtf(s2); b[0] *= f; b[1] *= f; b[2] *= f; }
            /* rest threshold: static friction of a bead lying still */
            if (s2 < p->cohesion * p->cohesion) { b[0] = 0; b[1] = 0; if (fabsf(b[2]) < 0.05f) { b[2] = 0; s2 = 0; } }
            if (s2 > vmax2) vmax2 = s2;
        }
    }
    while (rec * every <= nsteps) { memcpy(out + 3 * n * rec, x, sizeof(float) * 3 * n); rec++; }
    free(xl); free(x); free(v); free(xp); free(head); free(next); free(pairs); free(awake);
}
