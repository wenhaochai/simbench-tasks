#include <math.h>
#include <stdint.h>

// Each screen vertex stores (u, v, 1/depth). A negative texture coordinate
// selects a flat material. Color triples and the framebuffer are in BGR order.
void raster(int height, int width, float *depth, uint8_t *image, uint8_t *id,
            int count, const float *vertices, const float *uv,
            const uint8_t *color, const uint8_t *labels,
            const uint8_t *texture, int tex_height, int tex_width) {
    for (int face = 0; face < count; face++) {
        const float *p = vertices + 9 * face;
        const float *st = uv + 6 * face;
        float ax = p[3] - p[0], ay = p[4] - p[1];
        float bx = p[6] - p[0], by = p[7] - p[1];
        float det = ax * by - ay * bx;
        if (!isfinite(det) || fabsf(det) < 1e-7f || p[2] <= 0 || p[5] <= 0 || p[8] <= 0)
            continue;

        float xmin = fminf(p[0], fminf(p[3], p[6]));
        float xmax = fmaxf(p[0], fmaxf(p[3], p[6]));
        float ymin = fminf(p[1], fminf(p[4], p[7]));
        float ymax = fmaxf(p[1], fmaxf(p[4], p[7]));
        if (xmin > width - 1 || xmax < 0 || ymin > height - 1 || ymax < 0)
            continue;
        int x0 = fmaxf(0, ceilf(xmin)), x1 = fminf(width - 1, floorf(xmax));
        int y0 = fmaxf(0, ceilf(ymin)), y1 = fminf(height - 1, floorf(ymax));

        for (int y = y0; y <= y1; y++) {
            for (int x = x0; x <= x1; x++) {
                float dx = x - p[0], dy = y - p[1];
                float a = (dx * by - dy * bx) / det;
                float b = (ax * dy - ay * dx) / det;
                float c = 1 - a - b;
                if (a < -1e-5f || b < -1e-5f || c < -1e-5f)
                    continue;
                float inverse_depth = c * p[2] + a * p[5] + b * p[8];
                int pixel = y * width + x;
                if (inverse_depth <= depth[pixel])
                    continue;
                depth[pixel] = inverse_depth;
                id[pixel] = labels[face];
                if (st[0] < 0) {
                    for (int channel = 0; channel < 3; channel++)
                        image[pixel * 3 + channel] = color[face * 3 + channel];
                    continue;
                }
                float u = (c*p[2]*st[0] + a*p[5]*st[2] + b*p[8]*st[4]) / inverse_depth;
                float v = (c*p[2]*st[1] + a*p[5]*st[3] + b*p[8]*st[5]) / inverse_depth;
                u = fminf(tex_width - 1.001f, fmaxf(0, u));
                v = fminf(tex_height - 1.001f, fmaxf(0, v));
                int ix = (int)u, iy = (int)v;
                float fx = u - ix, fy = v - iy;
                const uint8_t *src = texture + 3 * (iy * tex_width + ix);
                for (int ch = 0; ch < 3; ch++) {
                    float top = src[ch]*(1-fx) + src[3+ch]*fx;
                    float bottom = src[3*tex_width+ch]*(1-fx) + src[3*tex_width+3+ch]*fx;
                    image[pixel*3+ch] = (top*(1-fy) + bottom*fy)*color[3*face+ch]/255.f;
                }
            }
        }
    }
}
