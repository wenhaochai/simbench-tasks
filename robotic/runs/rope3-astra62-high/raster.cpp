#include <algorithm>
#include <cmath>
#include <cstdint>

struct Point {
    float x, y, z;
};

extern "C" void raster(int width, int height, float* depth, uint8_t* labels,
                       uint8_t* image, const Point* points, const float* colors,
                       int face_count, const int* indices, int object_id) {
    for (int face = 0; face < face_count; ++face) {
        const int* tri = indices + 3 * face;
        Point a = points[tri[0]], b = points[tri[1]], c = points[tri[2]];
        if (std::min({a.z, b.z, c.z}) < .012f) continue;

        float x1 = b.x - a.x, y1 = b.y - a.y;
        float x2 = c.x - a.x, y2 = c.y - a.y;
        float determinant = x1 * y2 - x2 * y1;
        if (std::abs(determinant) < 1.e-7f) continue;

        int left = std::max(0, int(std::ceil(std::min({a.x, b.x, c.x}))));
        int right = std::min(width-1, int(std::floor(std::max({a.x, b.x, c.x}))));
        int top = std::max(0, int(std::ceil(std::min({a.y, b.y, c.y}))));
        int bottom = std::min(height-1, int(std::floor(std::max({a.y, b.y, c.y}))));
        float inv = 1.f / determinant, step_b = y2 * inv, step_c = -y1 * inv;
        float inv_a = 1.f/a.z, inv_b = 1.f/b.z, inv_c = 1.f/c.z;
        for (int y = top; y <= bottom; ++y) {
            float dy = y - a.y, dx = left - a.x;
            float wb = (dx*y2 - dy*x2)*inv, wc = (dy*x1 - dx*y1)*inv;
            for (int x = left; x <= right; ++x, wb += step_b, wc += step_c) {
                float wa = 1.f - wb - wc;
                if (wa < -.00001f || wb < -.00001f || wc < -.00001f) continue;
                int pixel = y*width + x;
                float z = 1.f / (wa*inv_a + wb*inv_b + wc*inv_c);
                if (z >= depth[pixel]) continue;
                depth[pixel] = z;
                labels[pixel] = object_id;
                if (image) {
                    for (int ch = 0; ch < 3; ++ch) {
                        float value = wa*inv_a*colors[3*tri[0]+ch]
                                    + wb*inv_b*colors[3*tri[1]+ch]
                                    + wc*inv_c*colors[3*tri[2]+ch];
                        image[3*pixel+ch] = std::clamp(int(z*value), 0, 255);
                    }
                }
            }
        }
    }
}
