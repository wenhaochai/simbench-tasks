// Small software rasterizer, with sphere impostors, shadow maps and a depth pass for labels.
#include <algorithm>
#include <vector>
#include <cmath>
#include <cstdint>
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
    V unit() const {
        return *this*(1/sqrtf(max(1.e-12f, sq())));
    }
};

struct Face {
    V p[3];
    V rgb;
    float mat;
};

struct Camera {
    V eye, ax, ay, az;
    float f, u, v, k;
    V local(V a) const {
        V d = a-eye;
        return {ax.dot(d), ay.dot(d), az.dot(d)};
    }
    V project(V q) const {
        float m = 1/q.z;
        float s = m*f*(1+k*(q.x*q.x+q.y*q.y)*m*m);
        return {q.x*s+u, q.y*s+v, q.z};
    }
};

struct Pixel {
    V color, n;
    int mat;
};

struct Image {
    int w, h;
    Camera cam;
    bool ortho, labels;
    vector<float> z;
    vector<unsigned char> ids;
    vector<Pixel> pixels;
    Image(int W, int H, Camera C, bool flat, bool mask):w(W), h(H), cam(C), ortho(flat), labels(mask), z(w*h, 1.e5f), ids(w*h, 0), pixels((flat || mask) ? 0:w*h) {
    }
    V uv(V p) const {
        return ortho ? V{p.x*cam.f+cam.u, p.y*cam.f+cam.v, p.z}:cam.project(p);
    }
    void raster(V a, V b, V c, const Pixel &px) {
        float x0 = a.x, y0 = a.y, ux = b.x-x0, uy = b.y-y0, vx = c.x-x0, vy = c.y-y0;
        int left = max(0, (int) ceilf(min({a.x, b.x, c.x}))), right = min(w-1, (int) floorf(max({a.x, b.x, c.x})));
        int top = max(0, (int) ceilf(min({a.y, b.y, c.y}))), bottom = min(h-1, (int) floorf(max({a.y, b.y, c.y})));
        if (right < left || bottom < top) return;
        float det = ux*vy-uy*vx;
        if (fabsf(det) < .0001f) return;
        float du = vy/det, dv = -uy/det;
        if (!ortho) {
            a.z = 1/a.z;
            b.z = 1/b.z;
            c.z = 1/c.z;
        }
        for (int y = top; y <= bottom; y++) {
            float u = ((left-x0)*vy-(y-y0)*vx)/det, v = (ux*(y-y0)-uy*(left-x0))/det;
            for (int x = left; x <= right; x++, u += du, v += dv) {
                if (u < -.00001f || v < -.00001f || u+v > 1.00001f) continue;
                int i = x+y*w;
                float d = a.z+(b.z-a.z)*u+(c.z-a.z)*v;
                if (!ortho) d = 1/d;
                if (z[i] > d) {
                    z[i] = d;
                    ids[i] = px.mat;
                    if (!pixels.empty()) pixels[i] = px;
                }
            }
        }
    }

    // Clip against the near plane, then draw a triangle fan.
    void triangle(const Face &a) {
        V n = (a.p[1]-a.p[0]).cross(a.p[2]-a.p[0]).unit();
        if (n.dot(cam.eye-a.p[0]) < 0) n = n*(-1);
        Pixel px = {a.rgb, n, int(a.mat)};
        V v[3], q[5];
        for (int i = 0; i < 3; i++) v[i] = cam.local(a.p[i]);
        int t = 0;
        for (int i = 0; i < 3; i++) {
            V p = v[i], r = v[(i+1)%3];
            if (p.z >= 20) q[t++] = uv(p);
            if ((r.z >= 20) != (p.z >= 20)) q[t++] = uv(p+(r-p)*((20-p.z)/(r.z-p.z)));
        }
        for (int i = 2; i < t; i++) raster(q[0], q[i-1], q[i], px);
    }

    // The projected sphere is locally elliptical off axis. Factor the projected
    // covariance to recover the tangent coordinates and surface normal per pixel.
    void sphere(V pos, float radius, V color) {
        V a = cam.local(pos);
        if (a.z < 10) return;
        V p = uv(a);
        float m = ortho ? cam.f:cam.f/p.z;
        float sx = ortho ? 0.f:a.x/a.z, sy = ortho ? 0.f:a.y/a.z;
        float xx = sqrtf(1+sx*sx), tilt = sx*sy/xx, yy = sqrtf(1+sy*sy-tilt*tilt);
        float rr = m*radius, rx = rr*xx, ry = rr*(yy+fabsf(tilt));
        int x0 = max(0, int(ceilf(p.x-rx))), x1 = min(w-1, int(floorf(p.x+rx)));
        int y0 = max(0, int(ceilf(p.y-ry))), y1 = min(h-1, int(floorf(p.y+ry)));
        if (x1 < x0 || y1 < y0) return;
        V right = (cam.ax-cam.az*sx)*(1/xx), down = (cam.ay-cam.az*sy-right*tilt)*(1/yy), toward = down.cross(right);
        for (int y = y0; y <= y1; y++) for (int x = x0; x <= x1; x++) {
            float u = (x-p.x)/rx, v = ((y-p.y)/rr-u*tilt)/yy, r2 = u*u+v*v;
            if (r2 > 1) continue;
            float b = sqrtf(1-r2);
            int i = y*w+x;
            float depth = p.z-radius*(b+u*sx+v*sy)/sqrtf(1+sx*sx+sy*sy);
            if (depth >= z[i]) continue;
            z[i] = depth;
            ids[i] = 1;
            if (!pixels.empty()) pixels[i] = {color, right*u+down*v+toward*b, 1};
        }
    }
    void draw(int count, Face* faces, int n, V* p, float* rad, V* colors) {
        for (int i = 0; i < count; i++) triangle(faces[i]);
        for (int i = 0; i < n; i++) sphere(p[i], rad[i], colors[i]);
    }
};

static float noise(int i) {
    unsigned a = (unsigned) i*2654435769u;
    a = (a^(a>>16))*1274126177u;
    return (a&65535)/65535.f-.5f;
}

static unsigned char sat(float f) {
    return (unsigned char) clamp(f+.5f, 0.f, 255.f);
}

static float sq(float a) {
    return a*a;
}

// Modes 0, 1 and 2 generate visible pea labels, reference view and side view.
// The label pass stops after the depth test. Color passes use a second depth
// buffer viewed from the light to compute cast shadows.
extern "C" void draw(int w, int h, Camera *camera, int count, Face* faces, int n, V* p, float *rad,
                     V* colors, unsigned char* out, int mode, unsigned char* photo) {
    Image a(w, h, *camera, false, mode == 0);
    a.draw(count, faces, n, p, rad, colors);
    if (!mode) {
        for (int i = 0; i < w*h; i++) out[i] = a.ids[i] == 1;
        return;
    }
    V light = V{-.29f, .23f, 1}.unit(), right = V{0, 1, -.23f}.unit(), up = right.cross(light);
    Camera lc = {V{285, 120, 0}+light*1100, right, up, light*(-1), 1.65f, 760, 760, 0};
    Image sh(1520, 1520, lc, true, false);
    sh.draw(count, faces, n, p, rad, colors);
    const auto &cam = a.cam;
    int base = max(1, w/640);
    int near[] = {1, -1, w, -w, 2+w, -2-w, 1-2*w, -1+2*w, 4, -4, w*4, -w*4};
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        int i = y*w+x, mat = a.ids[i];
        float d = a.z[i];
        V rgb;

        // Use the initial image for static background materials in the fixed view.
        bool plate = mode == 1 && (mat == 0 || mat >= 10);
        if (plate) rgb = {(float) photo[3*i+2], (float) photo[3*i+1], (float) photo[3*i]};
        else if (!mat) rgb = V{65, 72, 81}*(.70f+.32f*y/h);
        if (mat) {
            const Pixel &px = a.pixels[i];
            V normal = px.n;
            float U = (x-cam.u)/cam.f, W = (y-cam.v)/cam.f, corr = 1-cam.k*(U*U+W*W);
            V ray = cam.az+(cam.ax*U+cam.ay*W)*corr;
            V world = cam.eye+ray*d;
            V s = sh.uv(lc.local(world));
            int u = int(s.x+.5f), v = int(s.y+.5f);
            float ndl = normal.dot(light), lit = 1;
            if (u >= 3 && u < sh.w-3 && v >= 3 && v < sh.h-3) {
                float shade = 0;
                for (int k = -1; k <= 1; k++) for (int l = -1; l <= 1; l++) {
                    int j = (v+k)*sh.w+u+l;
                    float delta = s.z-sh.z[j];
                    if (delta > 1.45f && (!plate || (sh.ids[j] < 5 && (sh.ids[j] != 1 || mat == 11 || delta > 125 || (mat == 10 && delta < 20))))) shade += min(1.f, (delta-1.45f)*.36f);
                }
                lit = 1-shade/9;
            }
            if (plate) {
                rgb = rgb*(.48f+.52f*lit);
            }
            else {

                // Approximate ambient occlusion from a neighborhood of depth samples.
                float occlusion = 0;
                if (x >= 5*base && x < w-5*base && y >= 5*base && y < h-5*base) {
                    for (int j:near) {
                        float t = d-a.z[i+j*base];
                        if (t > 1 && t < 40) occlusion += min((t-1)*.36f, 1.f);
                    }
                }
                float ao = max(.52f, 1-.036f*occlusion);
                V hvec = (light-ray.unit()).unit();
                float spec = max(0.f, normal.dot(hvec));
                spec = sq(sq(sq(sq(spec))));
                float glint = lit*spec;
                float illum = (.50f+.085f*normal.z+.415f*lit*max(0.f, ndl))*ao;
                rgb = px.color;
                if (mat == 1) {  // split peas
                    // A flat face of the split grain interrupted by a narrow rim.
                    float bump = noise(i)*.14f;
                    float tiltX = sinf(rgb.x)*1.5f, tiltY = sinf(rgb.z*2.3f)*1.35f;
                    float face = normal.z+normal.y*tiltY+normal.x*tiltX;
                    float facet = (face > .70f) ? .91f+.21f*tiltY : .5f*max(0.f, ndl);
                    float scatter = 1.f-.019f*occlusion;
                    float shade = 1-lit;
                    rgb = rgb-V{0, 10, 15}*shade;
                    // Warm reflected light from the tray
                    float red = clamp((world.y-110.f)*.025f, 0.f, 1.f)*clamp((60-world.z)*.025f, 0.f, 1.f);
                    rgb = rgb+V{2, -10, -24}*red;
                    illum = (.428f+lit*(.19f+.25f*facet)+bump)*scatter;
                    rgb = rgb*illum+V{9, 8, 5}*glint;
                } else if (mat == 2) {  // black molded scoop
                    float sheen = 1-fabsf(ray.unit().dot(normal));
                    rgb = rgb*(illum*.83f)+V{50, 58, 65}*(lit*spec+sq(sheen)*.21f)+V{1, 1, 1}*(noise(i)*12);
                } else if (mat == 3) {  // bright metal
                    rgb = rgb*illum+V{158, 162, 175}*glint;
                } else if (mat == 10) {  // birch work surface
                    float t = world.y+.75f*sinf(world.x*.026f+world.y*.1f)+.5f*sinf(world.x*.008f);
                    float wood = 1+.013f*sinf(t*.26f+1.9f*sinf(t*.084f))+.01f*sinf(t*2.34f)+.03f*noise(int(t*2))+.034f*noise(i);
                    rgb = rgb*(illum*wood);
                } else {
                    if (mat == 12 && world.z < -340) rgb = V{65, 72, 81}*(.70f+.32f*y/h);
                    else rgb = rgb*illum+V{31, 29, 28}*glint;
                }
            }
        }
        out[3*i] = sat(rgb.z);
        out[3*i+1] = sat(rgb.y);
        out[3*i+2] = sat(rgb.x);
    }
}
