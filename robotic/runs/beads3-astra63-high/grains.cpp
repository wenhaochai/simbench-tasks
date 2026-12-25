// Depth averaged discrete element model. Lengths in mm, time in seconds, unit mass.
#include <cmath>
#include <vector>
#include <algorithm>
using namespace std;
struct V {
    float x, y;
    V operator+(V a)const{return {x+a.x, y+a.y};}
    V operator-(V a)const{return {x-a.x, y-a.y};}
    V operator*(float s)const{return {s*x, s*y};}
    float dot(V a)const{return x*a.x+y*a.y;}
    float norm2()const{return dot(*this);}
};
struct Bead {V x, v, f;float r, mu;int next;};
struct Edge { V a; float za; V b; float zb; };
struct Settings {
    float stiffness, damping, rough, friction, drag;
    float bradius, bk, bdamp, bmu, depth, height;
};
extern "C" void solve(int N, int frames, int steps, Settings *params, float *init, Edge *tools, V *out) {
    Settings c = *params;
    vector<Bead> p(N);
    float grid = 0;
    for (int i = 0;i<N;i++) {
        p[i] = {{init[0], init[1]}, {}, {}, init[2], init[3], -1};
        grid = max(grid, 2*init[2]);
        init+=4;
        out[i] = p[i].x;
    }
    const int W = 256;
    vector<int> head(W*W, -1), occupied(N);
    const float dt = .1f/steps;
    bool resting = true;
    for (int frame = 1;frame<frames;frame++) {
        // Explicit contact forces and semi-implicit Euler substeps.
        for (int iter = 0;iter<steps;iter++) {
            bool active = false;
            // Compliant capsule contact, with depth-dependent load and Coulomb-limited shear.
            for (int arm = 0;arm<2;arm++) {
                Edge e = tools[arm], next = tools[arm+2];
                if (min(e.za, e.zb)>c.height+grid) continue;
                V axis = e.b-e.a;
                float invL2 = 1/max(0.01f, axis.norm2());
                float bound = sqrtf(axis.norm2())*.5f+grid+c.bradius;
                V mid = (e.a+e.b)*.5f;
                for (auto &b:p) {
                    if ((b.x-mid).norm2()>bound*bound) continue;
                    float u = clamp((b.x-e.a).dot(axis)*invL2, 0.f, 1.f);
                    V d = b.x-e.a-axis*u;
                    float R = b.r+c.bradius;
                    if (d.norm2()>=R*R) continue;
                    float z = e.za+u*(e.zb-e.za);
                    float contact = clamp((c.height+2*b.r-z)/c.depth, 0.f, 1.f);
                    if (contact<=0) continue;
                    active = true;
                    float l = sqrtf(d.norm2()+1e-9f);
                    V n = d*(1/l);
                    V v = ((next.a-e.a)*(1-u)+(next.b-e.b)*u)*(1/dt)-b.v;
                    float vn = v.dot(n);
                    V slide = v-n*vn;
                    float force = max(0.f, c.bk*(R-l)+c.bdamp*vn);
                    b.f = b.f+(n*force+slide*min(c.bdamp, c.bmu*force/sqrtf(slide.norm2()+.01f)))*contact;
                }
            }
            tools+=2;
            if (!active && resting) continue;
            // Linked cell list. Each pair contributes equal and opposite forces once.
            for (int i = 0;i<N;i++) {
                auto &a = p[i];
                int k = clamp(int(a.x.x/grid+96), 1, W-2)+W*clamp(int(a.x.y/grid+128), 1, W-2);
                occupied[i] = k;
                a.next = head[k];
                head[k] = i;
                for (int row = k-W;row<=k+W;row+=W) {
                    for (int h = row-1;h<=row+1;h++) {
                        int j = h==k?a.next:head[h];
                        for (;j!=-1;j = p[j].next) {
                            auto &b = p[j];
                            V d = a.x-b.x;
                            float R = a.r+b.r;
                            if (d.norm2()>=R*R) continue;
                            float l = sqrtf(d.norm2()+1e-9f);
                            V n = d*(1/l), v = b.v-a.v;
                            float vn = v.dot(n);
                            V slip = v-n*vn;
                            float force = max(0.f, c.stiffness*(R-l)+c.damping*vn);
                            V f = n*force+slip*min(c.rough, c.rough*.01f*force/sqrtf(slip.norm2()+.01f));
                            a.f = a.f+f;
                            b.f = b.f-f;
                        }
                    }
                }
            }
            // Coulomb friction against the table can cancel at most mu*g*dt of velocity.
            resting = true;
            for (int i = 0;i<N;i++) {
                head[occupied[i]] = -1;
                auto &b = p[i];
                V v = b.v+b.f*dt;
                b.f = {};
                float stop = dt*c.friction*b.mu;
                if (v.norm2()<=stop*stop) {b.v = {};continue;}
                resting = false;
                b.v = v*((1-stop/sqrtf(v.norm2()))/(1+dt*c.drag));
                b.x = b.x+b.v*dt;
            }
        }
        for (int i = 0;i<N;i++) out[frame*N+i] = p[i].x;
    }
}
// Relax the initial packing, before integrating the dynamics.
extern "C" void place(int N, float *seed) {
    vector<pair<int, int>> close;
    for (int i = 0;i<N;i++)for (int j = 0;j<i;j++) {
        float *a = seed+i*4, *b = seed+j*4;
        V d = {a[0]-b[0], a[1]-b[1]};
        float R = 2*(a[2]+b[2]);
        if (d.norm2()<=R*R) close.emplace_back(i, j);
    }
    for (int k = 0;k<52;k++) {
        bool done = true;
        for (auto [i, j]:close) {
            float *a = seed+i*4, *b = seed+j*4;
            V d = {a[0]-b[0], a[1]-b[1]};
            float R = a[2]+b[2]+.005f;
            if (d.norm2()<R*R) {
                V t = d*(.51f*(R/sqrtf(d.norm2()+1.e-10f)-1));
                a[0]+=t.x;
                a[1]+=t.y;
                b[0]-=t.x;
                b[1]-=t.y;
                done = false;
            }
        }
        if (done) break;
    }
}
// Project a compact optical kernel per grain onto the camera chroma lattice.
// Integrated kernel weight scales with apparent bead area.
extern "C" void splat(int n, int frames, float* P, V* pos, float* init, float blur, float aperture, unsigned char* out) {
    vector<float> density(112*112);
    for (int j = 0;j<frames;j++, out+=112*112) {
        fill(density.begin(), density.end(), 0.f);
        for (int i = 0;i<n;i++, pos++) {
            float X = pos->x, Y = pos->y, Z = init[4*i+2];
            float w = 1/(P[8]*X+P[9]*Y+P[10]*Z+P[11]);
            float u = (P[0]*X+P[1]*Y+P[2]*Z+P[3])*w, v = (P[4]*X+P[5]*Y+P[6]*Z+P[7])*w;
            float r = Z*w*1.16f;
            float a = r*142.f, b = r*188.f;
            float ra = 2*sqrtf(a*a+blur*blur), rb = 2*sqrtf(b*b+blur*blur);
            float intensity = (a*b)/(ra*rb)*3;
            for (int y = max(0, int((v-rb)*.5f)); y<=min(111, int((v+rb)*.5f));y++) {
                float fr = (2*y+.5f-v)/rb;
                for (int x = max(0, int((u-ra)*.5f)); x<=min(111, int((u+ra)*.5f));x++) {
                    float dx = (2*x+.5f-u)/ra;
                    float s = max(0.f, 1-dx*dx-fr*fr);
                    density[y*112+x]+=intensity*s*s;
                }
            }
        }
        for (int i = 0;i<112*112;i++) out[i] = density[i]>aperture;
    }
}
