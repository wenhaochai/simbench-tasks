#include <algorithm>
#include <cmath>
#include <cstdint>

// Each vertex carries screen coordinates and inverse depth. The depth buffer can
// be initialized to the tabletop. A material has BGR, object ID, texture mode,
// and an optional offset to a visibility mask in the same texture atlas.
extern "C" void raster_faces(int n, int w, int h, const float* vertices, const float* uv,
                       const int32_t* materials, const uint8_t* texture, int tw, int th,
                       uint8_t* image, float* depth, int16_t* labels, int color, int32_t* faces) {
    for (int i = 0; i < n; ++i) {
        const float* p = vertices + 9*i;
        const float* t = uv + 6*i;
        const int32_t* m = materials + 6*i;
        if (p[2] <= 0 || p[5] <= 0 || p[8] <= 0) continue;

        float x0 = p[0], y0 = p[1];
        float ax = p[3]-x0, ay = p[4]-y0, bx = p[6]-x0, by = p[7]-y0;
        float determinant = ax*by-ay*bx;
        if (std::abs(determinant) < .0001f) continue;
        int xmin = std::max(0, (int)std::ceil(std::min({x0, p[3], p[6]})));
        int xmax = std::min(w-1, (int)std::floor(std::max({x0, p[3], p[6]})));
        int ymin = std::max(0, (int)std::ceil(std::min({y0, p[4], p[7]})));
        int ymax = std::min(h-1, (int)std::floor(std::max({y0, p[4], p[7]})));

        for (int y = ymin; y <= ymax; ++y) {
            float v = ((xmin-x0)*by-(y-y0)*bx)/determinant;
            float u = (ax*(y-y0)-ay*(xmin-x0))/determinant;
            for (int x = xmin; x <= xmax; ++x, v += by/determinant, u -= ay/determinant) {
                if (u < -.00003f || v < -.00003f || u+v > 1.00003f) continue;
                float a = (1-u-v)*p[2], b = v*p[5], c = u*p[8];
                float z = a+b+c;
                int j = y*w+x;
                if (z < depth[j]) continue;
                depth[j] = z;
                labels[j] = m[3];
                if (faces) faces[j] = i;
                bool photograph = m[4] > 255;
                if (!color && (!m[5] || photograph)) continue;
                uint8_t* out = color ? image+3*j : image;
                if (!m[4]) {
                    for (int k = 0; k < 3; ++k) out[k] = m[k];
                    continue;
                }

                float tx = std::clamp((t[0]*a+t[2]*b+t[4]*c)/z, 0.f, tw-1.001f);
                float ty = std::clamp((t[1]*a+t[3]*b+t[5]*c)/z, 0.f, th-1.001f);
                int ix = (int)tx, iy = (int)ty;
                int lookup = iy*tw+ix+m[5];
                bool valid = lookup >= 0 && lookup < tw*th;
                if (m[4] == 1 && m[5] && (!valid || texture[3*lookup] < 128)) labels[j] = 0;
                if (!color) continue;

                const uint8_t* texel = texture + (iy*tw+ix)*3;
                float blend = photograph ? (m[4]-256)/255.f : 1.f;
                if (photograph) {
                    bool orange = m[2] > m[0]*2;
                    bool mismatch = orange ? texel[2] < texel[0]*1.35f
                                           : texel[2] > texel[0]*1.85f || (texel[0] > 118 && m[0] < 70);
                    if (!valid || texture[3*lookup] != m[3] || mismatch) blend = 0;
                }
                float fx = tx-ix, fy = ty-iy;
                for (int k = 0; k < 3; ++k) {
                    float top = texel[k]+fx*(texel[k+3]-texel[k]);
                    float bottom = texel[k+3*tw]+fx*(texel[k+3*tw+3]-texel[k+3*tw]);
                    float value = top+fy*(bottom-top);
                    value = photograph ? m[k]+blend*(value-m[k]) : value*m[k]/255.f;
                    out[k] = (uint8_t)std::clamp(value, 0.f, 255.f);
                }
            }
        }
    }
}

extern "C" void raster(int n, int w, int h, const float* vertices, const float* uv,
                       const int32_t* materials, const uint8_t* texture, int tw, int th,
                       uint8_t* image, float* depth, int16_t* labels, int color) {
    raster_faces(n, w, h, vertices, uv, materials, texture, tw, th, image, depth, labels, color, nullptr);
}

// Orthographic depth-only pass for soft area-light visibility.
extern "C" void shadow_depth(int n, int size, const float* positions, float* buffer) {
    for (int i = 0; i < n; ++i) {
        const float* p = positions + 9*i;
        float x0=p[0], y0=p[1], a=p[3]-x0, b=p[4]-y0, c=p[6]-x0, d=p[7]-y0;
        float det = a*d-b*c;
        if (std::abs(det) < .0001f) continue;
        int xlo=std::max(0, (int)std::ceil(std::min({x0,p[3],p[6]})));
        int xhi=std::min(size-1, (int)std::floor(std::max({x0,p[3],p[6]})));
        int ylo=std::max(0, (int)std::ceil(std::min({y0,p[4],p[7]})));
        int yhi=std::min(size-1, (int)std::floor(std::max({y0,p[4],p[7]})));
        for (int y=ylo; y<=yhi; ++y) {
            float u=((xlo-x0)*d-(y-y0)*c)/det, v=((y-y0)*a-(xlo-x0)*b)/det;
            for (int x=xlo; x<=xhi; ++x, u+=d/det, v-=b/det) {
                if (u<0 || v<0 || u+v>1) continue;
                float z=p[2]+u*(p[5]-p[2])+v*(p[8]-p[2]);
                buffer[y*size+x] = std::max(buffer[y*size+x], z);
            }
        }
    }
}
