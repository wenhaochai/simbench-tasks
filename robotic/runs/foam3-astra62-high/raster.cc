#include <algorithm>
#include <cmath>
#include <cstdint>

// Scan-convert projected triangles. Depth and vertex attributes are
// perspective-correct. Both video views and the masks use this z-buffer.
extern "C" void raster(const float* points, const int* triangles, int count,
                       const float* color, int code, int width, int height,
                       float* depth, unsigned char* ids, unsigned char* image) {
    for (int i = 0; i < count; ++i) {
        const int* face = triangles + 3*i;
        const float* a = points + 3*face[0];
        const float* b = points + 3*face[1];
        const float* c = points + 3*face[2];
        if (a[2] < .015f || b[2] < .015f || c[2] < .015f) continue;
        float bx = b[0]-a[0], by = b[1]-a[1], cx = c[0]-a[0], cy = c[1]-a[1];
        float area = bx*cy - by*cx;
        if (std::fabs(area) < 1.e-7f) continue;
        int x0 = std::max(0, int(std::ceil(std::min({a[0], b[0], c[0]}))));
        int x1 = std::min(width-1, int(std::floor(std::max({a[0], b[0], c[0]}))));
        int y0 = std::max(0, int(std::ceil(std::min({a[1], b[1], c[1]}))));
        int y1 = std::min(height-1, int(std::floor(std::max({a[1], b[1], c[1]}))));
        if (x0 > x1 || y0 > y1) continue;
        float inv = 1.f/area, ub = cy*inv, uc = -by*inv, vb = -cx*inv, vc = bx*inv;
        float da = 1.f/a[2], db = 1.f/b[2], dc = 1.f/c[2];
        for (int y = y0; y <= y1; ++y) {
            float s = (x0-a[0])*ub + (y-a[1])*vb;
            float t = (x0-a[0])*uc + (y-a[1])*vc;
            for (int x = x0; x <= x1; ++x, s += ub, t += uc) {
                float h = 1-s-t;
                if (h < -.00001f || s < -.00001f || t < -.00001f) continue;
                int pixel = y*width + x;
                float z = 1.f/(h*da+s*db+t*dc);
                if (z >= depth[pixel]) continue;
                depth[pixel] = z;
                ids[pixel] = code;
                if (image) {
                    for (int k = 0; k < 3; ++k) {
                        float v = z*(h*da*color[3*face[0]+k] + s*db*color[3*face[1]+k] + t*dc*color[3*face[2]+k]);
                        image[3*pixel+k] = static_cast<uint8_t>(std::clamp(v, 0.f, 255.f));
                    }
                }
            }
        }
    }
}
