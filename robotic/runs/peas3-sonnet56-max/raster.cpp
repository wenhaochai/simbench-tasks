// Minimal software renderer: z-buffered triangles and spheres, plus deferred
// shading with a shadow map and projective texturing from the first frame.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

// cam: R row-major (9), t (3), f, cx, cy
static inline void to_cam(const float *cam, const float *p, float *q) {
  for (int i = 0; i < 3; i++) q[i] = cam[3 * i] * p[0] + cam[3 * i + 1] * p[1] + cam[3 * i + 2] * p[2] + cam[9 + i];
}

extern "C" {

void raster_tris(const float *cam, int nt, const float *v, const int *ids, int W, int H, float *depth, int *idbuf, int *prim, float *nbuf) {
  const float f = cam[12], cx = cam[13], cy = cam[14];
  for (int k = 0; k < nt; k++) {
    float c[3][3], u[3], w[3];
    bool ok = true;
    for (int i = 0; i < 3; i++) {
      to_cam(cam, v + 9 * k + 3 * i, c[i]);
      if (c[i][2] < 0.05f) { ok = false; break; }
      u[i] = f * c[i][0] / c[i][2] + cx;
      w[i] = f * c[i][1] / c[i][2] + cy;
    }
    if (!ok) continue;
    float area = (u[1] - u[0]) * (w[2] - w[0]) - (u[2] - u[0]) * (w[1] - w[0]);
    if (std::fabs(area) < 1e-6f) continue;
    float inv = 1.f / area;
    int x0 = std::max(0, (int)std::floor(std::min({u[0], u[1], u[2]})));
    int x1 = std::min(W - 1, (int)std::ceil(std::max({u[0], u[1], u[2]})));
    int y0 = std::max(0, (int)std::floor(std::min({w[0], w[1], w[2]})));
    int y1 = std::min(H - 1, (int)std::ceil(std::max({w[0], w[1], w[2]})));
    float e1[3], e2[3], n[3];
    for (int i = 0; i < 3; i++) { e1[i] = c[1][i] - c[0][i]; e2[i] = c[2][i] - c[0][i]; }
    n[0] = e1[1] * e2[2] - e1[2] * e2[1]; n[1] = e1[2] * e2[0] - e1[0] * e2[2]; n[2] = e1[0] * e2[1] - e1[1] * e2[0];
    float nn = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    if (nn < 1e-12f) continue;
    for (int i = 0; i < 3; i++) n[i] /= nn;
    if (n[0] * c[0][0] + n[1] * c[0][1] + n[2] * c[0][2] > 0) for (int i = 0; i < 3; i++) n[i] = -n[i];
    for (int y = y0; y <= y1; y++)
      for (int x = x0; x <= x1; x++) {
        float px = (float)x, py = (float)y;
        float b0 = ((u[1] - px) * (w[2] - py) - (u[2] - px) * (w[1] - py)) * inv;
        float b1 = ((u[2] - px) * (w[0] - py) - (u[0] - px) * (w[2] - py)) * inv;
        float b2 = 1.f - b0 - b1;
        if (b0 < -1e-4f || b1 < -1e-4f || b2 < -1e-4f) continue;
        float z = 1.f / (b0 / c[0][2] + b1 / c[1][2] + b2 / c[2][2]);
        int p = y * W + x;
        if (z < depth[p]) {
          depth[p] = z;
          idbuf[p] = ids[k];
          if (prim) prim[p] = k;
          if (nbuf) { nbuf[3 * p] = n[0]; nbuf[3 * p + 1] = n[1]; nbuf[3 * p + 2] = n[2]; }
        }
      }
  }
}

void raster_spheres(const float *cam, int ns, const float *s, float radius, int id, int W, int H, float *depth, int *idbuf, int *prim, float *nbuf) {
  const float f = cam[12], cx = cam[13], cy = cam[14];
  for (int k = 0; k < ns; k++) {
    float c[3];
    to_cam(cam, s + 3 * k, c);
    if (c[2] < 0.05f) continue;
    float u = f * c[0] / c[2] + cx, w = f * c[1] / c[2] + cy, rho = f * radius / c[2];
    int x0 = std::max(0, (int)std::ceil(u - rho)), x1 = std::min(W - 1, (int)std::floor(u + rho));
    int y0 = std::max(0, (int)std::ceil(w - rho)), y1 = std::min(H - 1, (int)std::floor(w + rho));
    float ir = 1.f / rho;
    for (int y = y0; y <= y1; y++)
      for (int x = x0; x <= x1; x++) {
        float dx = (x - u) * ir, dy = (y - w) * ir, d2 = dx * dx + dy * dy;
        if (d2 > 1.f) continue;
        float h = std::sqrt(1.f - d2);
        float z = c[2] - radius * h;
        int p = y * W + x;
        if (z < depth[p]) {
          depth[p] = z;
          idbuf[p] = id;
          if (prim) prim[p] = k;
          if (nbuf) { nbuf[3 * p] = dx; nbuf[3 * p + 1] = dy; nbuf[3 * p + 2] = -h; }
        }
      }
  }
}

// Deferred shading. color per primitive comes from tricol / sphcol; static
// pixels (id 1, and 5 and 6 for the tray) take the texture seen by tex_cam when visible there.
void shade(const float *cam, int W, int H, const float *depth, const int *idbuf, const int *prim, const float *nbuf,
           const float *tricol, const float *sphcol, const float *light, const float *lcam, int LW, int LH, const float *ldepth, const float *ldepth_arm,
           const float *texcam, const uint8_t *tex, const float *texdepth, const uint8_t *texok, const uint8_t *tabletex, const uint8_t *bg, uint8_t *out) {
  const float f = cam[12], cx = cam[13], cy = cam[14];
  const bool other = std::memcmp(cam, texcam, 15 * sizeof(float)) != 0;  // not the recording camera
  float eye[3];  // where the recording camera stands
  for (int i = 0; i < 3; i++) eye[i] = -(texcam[i] * texcam[9] + texcam[3 + i] * texcam[10] + texcam[6 + i] * texcam[11]);
  for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++) {
      int p = y * W + x, id = idbuf[p];
      uint8_t *o = out + 3 * p;
      if (id == 0) { o[0] = bg[0]; o[1] = bg[1]; o[2] = bg[2]; continue; }
      float z = depth[p];
      float q[3] = {(x - cx) / f * z - cam[9], (y - cy) / f * z - cam[10], z - cam[11]};
      float X[3];
      for (int i = 0; i < 3; i++) X[i] = cam[i] * q[0] + cam[3 + i] * q[1] + cam[6 + i] * q[2];  // R^T q
      float nc[3] = {nbuf[3 * p], nbuf[3 * p + 1], nbuf[3 * p + 2]}, n[3];
      for (int i = 0; i < 3; i++) n[i] = cam[i] * nc[0] + cam[3 + i] * nc[1] + cam[6 + i] * nc[2];
      float L[3] = {light[0] - X[0], light[1] - X[1], light[2] - X[2]};
      float ln = std::sqrt(L[0] * L[0] + L[1] * L[1] + L[2] * L[2]);
      float ndl = (n[0] * L[0] + n[1] * L[1] + n[2] * L[2]) / ln;
      // shadow lookup
      float lq[3];
      to_cam(lcam, X, lq);
      float lit = 1.f;
      // outer scenery must not take shadows of peas that lie inside a container (ldepth_arm leaves those out)
      const float *ld = id == 1 || id == 6 ? ldepth_arm : ldepth;  // 6: outside of the tray
      if (lq[2] > 0.05f) {
        float lu = lcam[12] * lq[0] / lq[2] + lcam[13], lv = lcam[12] * lq[1] / lq[2] + lcam[14];
        int iu = (int)(lu + 0.5f), iv = (int)(lv + 0.5f);
        if (iu >= 1 && iv >= 1 && iu < LW - 1 && iv < LH - 1) {
          int hit = 0;
          for (int dv = -1; dv <= 1; dv++)
            for (int du = -1; du <= 1; du++)
              hit += ld[(iv + dv) * LW + iu + du] < lq[2] - 0.008f;
          lit = 1.f - hit / 9.f;
        }
      }
      if (id == 1 || id >= 5) {  // static scenery: texture from the first frame
        float tq[3];
        to_cam(texcam, X, tq);
        if (tq[2] > 0.05f) {
          float u = texcam[12] * tq[0] / tq[2] + texcam[13], v = texcam[12] * tq[1] / tq[2] + texcam[14];
          int iu = (int)(u + 0.5f), iv = (int)(v + 0.5f);
          if (iu >= 0 && iv >= 0 && iu < 640 && iv < 480) {
            int tp = iv * 640 + iu;
            const bool table = id == 1 && prim[p] < 2;
            const uint8_t *src = tex;
            bool use;
            if (other && table) {
              src = tabletex;  // the table with everything standing on it painted over
              use = true;
            } else {
              use = texok[tp] && !(texok[tp] == 2 && table) && texdepth[tp] > tq[2] - 0.02f;
              if (other && id >= 5) use = false;  // the tray is plain red there: cleaner than stretched pixels
              if (use && other) {  // not for faces the recording camera saw edge-on or from behind
                float d[3] = {eye[0] - X[0], eye[1] - X[1], eye[2] - X[2]};
                use = n[0] * d[0] + n[1] * d[1] + n[2] * d[2] > 0.2f * std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
              }
            }
            if (use) {
              // keep the recorded shading, add shadows cast by moving things
              float k = lit < 1.f ? 0.55f + 0.45f * lit : 1.f;
              for (int i = 0; i < 3; i++) o[i] = (uint8_t)(src[3 * tp + i] * k);
              continue;
            }
          }
        }
      }
      const float *col = id == 2 ? sphcol + 3 * prim[p] : tricol + 3 * prim[p];
      float diff = std::max(0.f, ndl);
      if (id == 2) diff = std::max(0.f, 0.35f + 0.65f * ndl);  // granular surface scatters
      float s = id == 2 ? 0.60f + 0.44f * diff * lit : 0.52f + 0.55f * diff * lit;
      for (int i = 0; i < 3; i++) o[i] = (uint8_t)std::min(255.f, col[i] * s);
    }
}
}
