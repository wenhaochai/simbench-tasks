// Small software rasterizer for the two camera views
#include <cmath>
#include <algorithm>
#include <vector>
using namespace std;
struct Vec {
    float x, y, z;
    Vec operator+(Vec a) const{return {x+a.x, y+a.y, z+a.z};}
    Vec operator-(Vec a) const{return {x-a.x, y-a.y, z-a.z};}
    Vec operator*(float a) const{return {x*a, y*a, z*a};}
    float dot(Vec a) const{return x*a.x+y*a.y+z*a.z;}
    Vec unit() const{return *this*(1/sqrtf(dot(*this)+1e-12f));}
};
struct Mat {
    Vec a, b, c;
    Vec operator*(Vec x)const{return {a.dot(x), b.dot(x), c.dot(x)};}
};
struct View { Mat rot;Vec eye;float fx, fy, u, v; };
struct Transform { Mat rot;Vec shift; };
struct In { Vec pos, normal, color;float shine; };
struct Face { int a, b, c; };
struct Vertex { Vec p, col; };
const Vec key = {-.435f, .535f, .725f}, backlight = {.77f, -.52f, .367f}, edge = {.2f, -.83f, .521f};
inline float sat(float x) {return clamp(x, 0.f, 1.f);}
inline float sq(float x) {return x*x;}
inline float spec(Vec n, Vec h) {float a = sat(n.dot(h));float b = sq(sq(sq(a)));return sq(sq(b))+.22f*b;}
inline Vec light(Vec n, Vec col, float gloss, Vec eye) {
    if (gloss<0) return col;
    float d = 0.63f+.19f*n.z+.34f*sat(n.dot(key))+.24f*sat(n.dot(backlight))+.08f*sat(n.dot(eye));
    float s = gloss*(.89f*spec(n, (key+eye).unit())+.47f*spec(n, (edge+eye).unit())+.13f*sq(sq(1-sat(n.dot(eye)))));
    return col*d+Vec{.92f, .98f, 1.15f}*s;
}
struct Image {
    View cam;
    int W, H;
    float* depth;
    Vec* rgb;
    Vec project(Vec p)const{return {cam.u+p.x*cam.fx/p.z, cam.v+p.y*cam.fy/p.z, 1.f/p.z};}
    void triangle(Vertex A, Vertex B, Vertex C) {
        const float near = 3.f;
        if (A.p.z<near || B.p.z<near || C.p.z<near) {
            if (max({A.p.z, B.p.z, C.p.z})<near) return;
            Vertex vs[4] = {A, B, C, A}, q[4];
            int count = 0;
            for (int i = 0;i<3;i++) {
                bool a = vs[i].p.z>=near, b = vs[i+1].p.z>=near;
                if (a) q[count++] = vs[i];
                if (a!=b) {
                    float t = (near-vs[i].p.z)/(vs[i+1].p.z-vs[i].p.z);
                    Vertex v = {vs[i].p*(1-t)+vs[i+1].p*t, vs[i].col*(1-t)+vs[i+1].col*t};
                    v.p.z = near;
                    q[count++] = v;
                }
            }
            for (int i = 2; i<count; i++) {
                triangle(q[0], q[i-1], q[i]);
            }
            return;
        }
        Vec a = project(A.p), b = project(B.p), c = project(C.p);
        int x0 = max(0, (int)ceilf(min({a.x, b.x, c.x}))), x1 = min(W-1, (int)max({a.x, b.x, c.x}));
        int y0 = max(0, (int)ceilf(min({a.y, b.y, c.y}))), y1 = min(H-1, (int)max({a.y, b.y, c.y}));
        if (x0>x1 || y0>y1) return;
        float det = (b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
        if (fabsf(det)<1e-6f) return;
        float db = (c.y-a.y)/det, dc = (a.y-b.y)/det;
        for (int y = y0;y<=y1;y++) {
            float u = (a.x-c.x)/det*(y-a.y), v = (b.x-a.x)/det*(y-a.y);
            int j = y*W+x0;
            for (int x = x0;x<=x1;x++, j++) {
                float f = u+db*(x-a.x), g = v+dc*(x-a.x), h = 1-f-g;
                if (min({f, g, h})<-.00002f) continue;
                float z = h*a.z+f*b.z+g*c.z;
                if (z>depth[j]) {depth[j] = z;rgb[j] = A.col*h+B.col*f+C.col*g;}
            }
        }
    }
    void sphere(Vec center, float r, float tint) {
        Vec v = cam.rot*(center-cam.eye);
        if (v.z<=r) return;
        Vec p = project(v);
        float rx = cam.fx*r/v.z, ry = cam.fy*r/v.z;
        // Projection of a ball, including the off-axis ellipticity
        float ax = v.x/v.z, ay = v.y/v.z, inv = 1/(1+sq(ax)+sq(ay));
        int x0 = max(0, int(p.x-rx*1.5f)), x1 = min(W-1, int(p.x+rx*1.5f));
        int y0 = max(0, int(p.y-ry*1.5f)), y1 = min(H-1, int(p.y+ry*1.5f));
        for (int y = y0;y<=y1;y++)for (int x = x0;x<=x1;x++) {
            float dx = (x-p.x)/rx, dy = (y-p.y)/ry;
            float td = (ax*dx+ay*dy)*inv, l = sq(dx)+sq(dy)-sq(td)/inv;
            if (l>1) continue;
            float nz = sqrtf(max(0.f, 1-l)), t = td+nz*sqrtf(inv);
            int j = y*W+x;
            float z = 1/(v.z-r*t);
            if (z<=depth[j]) continue;
            depth[j] = z;
            Vec n = cam.rot.a*(dx-ax*t)+cam.rot.b*(dy-ay*t)-cam.rot.c*t;
            float lum = .65f+.17f*n.z+.30f*nz+.21f*n.dot(key);
            float glint = 132*sq(sq(sq(sq(sat(-n.x*.43f+n.y*.38f+n.z*.817f)))));
            rgb[j] = Vec{221, 0, 31}*(tint*lum)+Vec{1, .7f, .85f}*glint;
        }
    }
};
extern "C" void draw(View* cam, int W, int H, float* depth, Vec* rgb, int parts, int* counts, Transform *trans, In* verts, int nf, Face* faces, int nb, float *beads) {
    Image im = {*cam, W, H, depth, rgb};
    vector<Vertex> v;
    int total = 0;for (int i = 0;i<parts;i++)total+=counts[i];v.reserve(total);
    for (int i = 0;i<parts;i++) {
        Transform m = trans[i];
        for (int j = 0;j<counts[i];j++, verts++) {
            Vec p = m.rot*verts->pos+m.shift-cam->eye;
            Vec n = m.rot*verts->normal;
            Vec color = light(n, verts->color, verts->shine, p.unit()*(-1));
            // Nearby beads reflect a little red onto the ferrule and bristles.
            if (nb && verts->shine>0 && verts->color.x>160 && p.z+cam->eye.z<150) {
                Vec a = p+cam->eye;
                float flux = 0, falloff = 784+sq(a.z);
                for (int k = 0;k<nb;k+=5) {
                    float dist = sq(a.x-beads[k*5])+sq(a.y-beads[k*5+1])+falloff;
                    flux+=sq(falloff/dist);
                }
                float t = min(1.f, flux*108/falloff);
                color.y*=1-t*.23f;
                color.z*=1-t*.15f;
            }
            v.push_back({cam->rot*p, color});
        }
    }
    for (int i = 0;i<nf;i++) {Face f = faces[i];im.triangle(v[f.a], v[f.b], v[f.c]);}
    for (int i = 0;i<nb;i++, beads+=5) im.sphere({beads[0], beads[1], beads[2]}, beads[3], beads[4]);
}
// Short-range ambient occlusion. Opposed depth samples cancel a local plane's slope.
extern "C" void ambient(int w, int h, int scale, float *depth, Vec *rgb) {
    for (int y = 1;y<h-1;y++)for (int x = 1;x<w-1;x++) {
        int j = y*w+x;
        float z = depth[j];
        if (z==0) continue;
        float shade = 0;
        for (int k = 1;k<=3;k++) {
            int r = k==1?scale:(k==2?scale*3:scale*7);
            if (min(min(x, y), min(w-1-x, h-1-y))<r) continue;
            int d = (r*7+5)/10;
            float s = k==1?.003f:k==2?.009f:.021f;
            float a = z*s;
            for (int offset : {r, r*w, d*(w+1), d*(w-1)}) {
                float f = depth[j-offset]-z, b = depth[j+offset]-z;
                if (f+b>a*.3f && f>-6*a && b>-6*a) {
                    float weight = sat(1.2f-max(f, b)/(a*20));
                    shade+=sat((f+b)/(a*2)-.15f)*weight;
                }
            }
        }
        rgb[j] = rgb[j]*max(.61f, 1-shade*.038f);
    }
}
