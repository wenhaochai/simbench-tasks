#include <vector>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <cstdint>
#include <array>
#include <map>
using std::vector;
struct V {
    float x, y, z;
    V operator+(V b)const {
        return {x+b.x, y+b.y, z+b.z};
    }
    V operator-(V b)const {
        return {x-b.x, y-b.y, z-b.z};
    }
    V operator*(float s)const {
        return {x*s, y*s, z*s};
    }
    void operator+=(V b) {
        x+=b.x;
        y+=b.y;
        z+=b.z;
    }
    void operator-=(V b) {
        x-=b.x;
        y-=b.y;
        z-=b.z;
    }
};
static float dot(V a, V b) {
    return a.x*b.x+a.y*b.y+a.z*b.z;
}
static V cross(V a, V b) {
    return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
}
static float len(V a) {
    return sqrtf(dot(a, a));
}
static float clamp(float a, float lo, float hi) {
    return std::max(lo, std::min(hi, a));
}
struct Triangle {
    V a, b, c, n, ab, ac, lo, hi, va, vb, vc;
    float g00, g01, g11, inv;
    Triangle(V A, V B, V C, V va={}, V vb={}, V vc={}):a(A), b(B), c(C), va(va), vb(vb), vc(vc) {
        ab=b-a;
        ac=c-a;
        n=cross(ab, ac);
        n=n*(1/std::max(len(n), 1e-10f));
        g00=dot(ab, ab);
        g01=dot(ab, ac);
        g11=dot(ac, ac);
        inv=1/(g00*g11-g01*g01);
        lo={std::min({a.x, b.x, c.x}), std::min({a.y, b.y, c.y}), std::min({a.z, b.z, c.z})};
        hi={std::max({a.x, b.x, c.x}), std::max({a.y, b.y, c.y}), std::max({a.z, b.z, c.z})};
    }
    bool hit(V p, float r, V& normal, float& depth, V& velocity)const {
        if (p.x<lo.x-r||p.x>hi.x+r||p.y<lo.y-r||p.y>hi.y+r||p.z<lo.z-r||p.z>hi.z+r)return false;
        V ap=p-a;
        float dist=dot(ap, n);
        if (fabsf(dist)>=r)return false;
        float d1=dot(ap, ab), d2=dot(ap, ac), u=(g11*d1-g01*d2)*inv, v=(g00*d2-g01*d1)*inv;
        if (u>=0 && v>=0 && u+v<=1) {
            normal=n*(dist>0?1.f:-1.f);
            depth=r-fabsf(dist);
        }
        else {
            float s=clamp(d1/g00, 0, 1), t=clamp(d2/g11, 0, 1), h=clamp((d2-d1-g01+g00)/(g00+g11-2*g01), 0, 1);
            V sep=ap-ab*s, sp2=ap-ac*t, sp3=ap-(ab*(1-h)+ac*h);
            u=s;
            v=0;
            if (dot(sp2, sp2)<dot(sep, sep)) {
                sep=sp2;
                u=0;
                v=t;
            }
            if (dot(sp3, sp3)<dot(sep, sep)) {
                sep=sp3;
                u=1-h;
                v=h;
            }
            float dd=dot(sep, sep);
            if (dd>=r*r)return false;
            float d=sqrtf(std::max(dd, 1e-14f));
            normal=sep*(1/d);
            depth=r-d;
        }
        velocity=va+(vb-va)*u+(vc-va)*v;
        return true;
    }
};
struct Vessel {
    float cx, cy, fx, fy, hx, hy, top, bottom, inset, corner;
    template<class Make> void collide(V p, V v, float r, float dt, int key, float mu, float bounce, Make &make) const {
        float z=clamp(p.z, bottom, top), dz=p.z-z;
        if (p.z>top+r+.001f || p.z<bottom-2*r)return;
        float dx=p.x-cx, dy=p.y-cy, x=dx*fx+dy*fy, y=-dx*fy+dy*fx;
        float shrink=inset*(top-z)/(top-bottom), u=fabsf(x)-(hx-shrink-corner), w=fabsf(y)-(hy-shrink-corner);
        float reach=r+.001f;
        if (u>corner+reach || w>corner+reach)return;
        float ox=std::max(u, 0.f), oy=std::max(w, 0.f), l=sqrtf(ox*ox+oy*oy);
        float side=l+std::min(std::max(u, w), 0.f)-corner;
        if (side<0 && p.z>bottom-1.7f*r && p.z-r+std::min(-.00055f, v.z*dt)<bottom) {
            make(key, {0, 0, 1}, {}, bottom+r-p.z, mu, bounce);
        }
        if (fabsf(side)>reach)return;
        float nx=l>1e-8f?ox/l:(u>w?1.f:0.f), ny=l>1e-8f?oy/l:(u>w?0.f:1.f);
        float slope=-inset/(top-bottom)*(nx+ny);
        nx=copysignf(nx, x);
        ny=copysignf(ny, y);
        V n={fx*nx-fy*ny, fy*nx+fx*ny, slope};
        float dist;
        if (dz==0) {
            float inv=1/len(n);
            n=n*(side>0?inv:-inv);
            dist=fabsf(side)*inv;
        }
        else {
            n={n.x*side, n.y*side, dz};
            dist=len(n);
            n=n*(1/std::max(dist, 1e-8f));
        }
        if (dist<reach)make(key-1, n, {}, reach-dist, mu, bounce);
    }
};
// Small rigid boxes for the tool bracket and finger assembly.  A contact
// velocity is evaluated at the closest material point on the moving box.
struct RigidBox {
    V center, half, axis[3], daxis[3], velocity;
    float bound;
    RigidBox(const V* frame, const V* next, V local, V size, float dt):half(size) {
        for (int k=0;k<3;k++) {
            axis[k]=frame[1+k];
            daxis[k]=(next[1+k]-axis[k])*(1/dt);
        }
        center=frame[0]+axis[0]*local.x+axis[1]*local.y+axis[2]*local.z;
        velocity=(next[0]-frame[0])*(1/dt)+daxis[0]*local.x+daxis[1]*local.y+daxis[2]*local.z;
        bound=len(size);
    }
    bool hit(V p, float r, V &n, float &depth, V &surface) const {
        V delta=p-center;
        float lim=bound+r;
        if (dot(delta, delta)>lim*lim)return false;
        V q={dot(delta, axis[0]), dot(delta, axis[1]), dot(delta, axis[2])};
        V c={clamp(q.x, -half.x, half.x), clamp(q.y, -half.y, half.y), clamp(q.z, -half.z, half.z)};
        V diff=q-c;
        float dd=dot(diff, diff);
        if (dd>=r*r)return false;
        if (dd>1e-12f) {
            float d=sqrtf(dd);
            n=(axis[0]*diff.x+axis[1]*diff.y+axis[2]*diff.z)*(1/d);
            depth=r-d;
        }
        else {
            float a=half.x-fabsf(q.x), b=half.y-fabsf(q.y), z=half.z-fabsf(q.z);
            if (a<b && a<z) {
                n=axis[0]*copysignf(1.f, q.x);
                c.x=copysignf(half.x, q.x);
                depth=r+a;
            }
            else if (b<z) {
                n=axis[1]*copysignf(1.f, q.y);
                c.y=copysignf(half.y, q.y);
                depth=r+b;
            }
            else {
                n=axis[2]*copysignf(1.f, q.z);
                c.z=copysignf(half.z, q.z);
                depth=r+z;
            }
        }
        surface=velocity+daxis[0]*c.x+daxis[1]*c.y+daxis[2]*c.z;
        return true;
    }
};
struct Pair {
    int i, j;
};
struct Memory {
    int key=-100, stamp=-3;
    V impulse{};
};
struct Constraint {
    int i, j;
    V n, other, tangent;
    float weight, mu, bias, normal;
    Memory* cache;
};
extern "C" void simulate(int N, int F, V *start, float*rad, V* scoop, Vessel*bowls, int /*number of vessels*/, int sub, int*offset, float *times, float table, float *material, V*out) {
    vector<V> p(start, start+N), v(N), ref(N);
    vector<float> mass(N);
    float maxr=0;
    for (int i=0;i<N;i++) {
        mass[i]=rad[i]*rad[i]*rad[i];
        maxr=std::max(maxr, rad[i]);
    }
    vector<Pair> pairs;
    vector<int> next(N), head, used;
    const float skin=maxr*.8f, cell=2*maxr+skin;
    int age=100, tick=0;
    bool rebuild=true;
    constexpr int slots=24;
    vector<Memory> previous(N*slots);
    vector<Constraint> constraints;
    auto cache=[&](int i, int key)->Memory* {
        Memory *row=&previous[i*slots], *empty=nullptr;
        for (int s=0;s<slots;s++) {
            if (row[s].key==key) {
                if (row[s].stamp<tick-1)row[s].impulse={};
                row[s].stamp=tick;
                return row+s;
            }
            if (!empty && row[s].stamp<tick-1)empty=row+s;
        }
        if (empty) {
            empty->stamp=tick;
            empty->key=key;
            empty->impulse={};
        }
        return empty;
    };
    // Sleeping is restricted to connected, supported islands in equilibrium.
    // Approaching rigid surfaces and incoming grains wake the whole island.
    vector<int> island(N, -1), parent(N), size(N), supported(N), onTool(N);
    vector<V> checkpoint=p;
    vector<float> quiet(N), peak(N), energy(N), delay(N);
    vector<char>wake(N);
    auto root=[&](int a) {
        while (parent[a]!=a) {
            parent[a]=parent[parent[a]];
            a=parent[a];
        }
        return a;
    };
    bool hasSleep=false;
    float interval=0;
    auto build=[&]() {
        pairs.clear();
        V lo=p[0], hi=lo;
        for (auto a:p) {
            lo.x=std::min(lo.x, a.x);
            lo.y=std::min(lo.y, a.y);
            lo.z=std::min(lo.z, a.z);
            hi.x=std::max(hi.x, a.x);
            hi.y=std::max(hi.y, a.y);
            hi.z=std::max(hi.z, a.z);
        }
        int nx=int((hi.x-lo.x)/cell)+4, ny=int((hi.y-lo.y)/cell)+4, nz=int((hi.z-lo.z)/cell)+4;
        // Unusual trajectories can scatter a few grains far outside the bench.
        // Use sparse buckets in that case, with exactly the same radius test.
        if (int64_t(nx)*ny*nz>2400000) {
            using Cell=std::array<int, 3>;
            std::map<Cell, vector<int>> buckets;
            auto key=[&](V position) {
                return Cell{int(floorf(position.x/cell)), int(floorf(position.y/cell)), int(floorf(position.z/cell))};
            };
            for (int i=0;i<N;i++)buckets[key(p[i])].push_back(i);
            for (int i=0;i<N;i++) {
                auto k=key(p[i]);
                for (int dz=-1;dz<=1;dz++)for (int dy=-1;dy<=1;dy++)for (int dx=-1;dx<=1;dx++) {
                    auto it=buckets.find({k[0]+dx, k[1]+dy, k[2]+dz});
                    if (it==buckets.end())continue;
                    for (auto j:it->second)if (j>i) {
                        V diff=p[i]-p[j];
                        float reach=rad[i]+rad[j]+skin;
                        if (dot(diff, diff)<reach*reach)pairs.push_back({i, j});
                    }
                }
            }
            ref=p;
            age=0;
            rebuild=false;
            return;
        }
        head.assign(nx*ny*nz, -1);
        used.clear();
        for (int i=0;i<N;i++) {
            V d=(p[i]-lo)*(1/cell);
            int k=1+int(d.x)+nx*(1+int(d.y)+ny*(1+int(d.z)));
            next[i]=head[k];
            if (next[i]<0)used.push_back(k);
            head[k]=i;
        }
        int stride=nx*ny;
        int offsets[]={0, 1, nx-1, nx, nx+1, stride-nx-1, stride-nx, stride-nx+1, stride-1, stride, stride+1, stride+nx-1, stride+nx, stride+nx+1};
        for (auto k:used)for (auto off:offsets) {
            if (head[k+off]<0)continue;
            for (int i=head[k];i>=0;i=next[i])for (int j=off?head[k+off]:next[i];j>=0;j=next[j]) {
                V d=p[i]-p[j];
                float limit=rad[i]+rad[j]+skin;
                if (dot(d, d)<limit*limit)pairs.push_back({std::min(i, j), std::max(i, j)});
            }
        }
        ref=p;
        age=0;
        rebuild=false;
    };
    // The leading interval settles the randomized initial bed at pose zero.
    for (int f=-1;f<F-1;f++) {
        int steps=f<0?120:offset[f+1]-offset[f];
        float dt=f<0?.1f/sub:(times[f+1]-times[f])/steps;
        if (dt<=0)dt=.1f/sub;
        for (int s=0;s<steps;s++) {
            if (rebuild||age>=60)build();
            age++;
            const V *corners=scoop+(f<0?0:9*(offset[f]+s)), *nextcorners=f<0?corners:corners+9;
            V dv[5];
            for (int j=0;j<5;j++)dv[j]=(nextcorners[j]-corners[j])*(1/dt);
            Triangle dummy(corners[0], corners[1], corners[4]);
            Triangle moving[4]={dummy, dummy, dummy, dummy};
            int faces[4][3]={{0, 1, 4}, {0, 2, 4}, {1, 3, 4}, {2, 3, 4}};
            for (int j=0;j<4;j++) {
                int a=faces[j][0], b=faces[j][1], c=faces[j][2];
                moving[j]=Triangle(corners[a], corners[b], corners[c], dv[a], dv[b], dv[c]);
            }
            RigidBox hand[]={RigidBox(corners+5, nextcorners+5, {-.065f, .003f, -.031f}, {.047f, .010f, .0065f}, dt),
            RigidBox(corners+5, nextcorners+5, {-.104f, 0, .001f}, {.032f, .047f, .020f}, dt)};
            if (hasSleep) {
                bool waking=false;
                for (const Pair& c:pairs) {
                    int ai=island[c.i], aj=island[c.j];
                    if (ai==aj || (ai>=0 && aj>=0))continue;
                    float contact=rad[c.i]+rad[c.j]+.0006f;
                    V d=p[c.i]-p[c.j];
                    if (dot(d, d)<contact*contact) {
                        wake[std::max(ai, aj)]=1;
                        waking=true;
                    }
                }
                for (int i=0;i<N;i++)if (island[i]>=0 && !wake[island[i]]) {
                    for (auto &tri:moving) {
                        V n, vel;
                        float depth;
                        if (tri.hit(p[i], rad[i]+.002f, n, depth, vel)) {
                            wake[island[i]]=1;
                            waking=true;
                            break;
                        }
                    }
                    for (auto &box:hand) {
                        V n, vel;
                        float depth;
                        if (box.hit(p[i], rad[i]+.001f, n, depth, vel)) {
                            wake[island[i]]=1;
                            waking=true;
                            break;
                        }
                    }
                }
                if (waking) {
                    hasSleep=false;
                    for (int i=0;i<N;i++)if (island[i]>=0) {
                        if (wake[island[i]]) {
                            island[i]=-1;
                            quiet[i]=0;
                            checkpoint[i]=p[i];
                        } else hasSleep=true;
                    }
                    std::fill(wake.begin(), wake.end(), 0);
                }
            }
            constraints.clear();
            tick++;
            float beta=.36f/dt;
            auto add=[&](int i, int j, int key, V n, V ov, float bias, float mu) {
                auto mem=cache(i, key);
                V prev=mem?mem->impulse*.83f:V{};
                float normal=std::max(0.f, dot(prev, n));
                V tangent=prev-n*dot(prev, n);
                float mag=dot(tangent, tangent), cap=mu*normal;
                if (mag>cap*cap)tangent=tangent*(cap/sqrtf(mag));
                float weight=j<0?1.f:mass[j]/(mass[i]+mass[j]);
                constraints.push_back({i, j, n, ov, tangent, weight, mu, bias, normal, mem});
            };
            for (int i=0;i<N;i++) {
                if (island[i]>=0)continue;
                v[i].z-=9.81f*dt;
                float r=rad[i];
                auto make=[&](int key, V n, V vel, float d, float mu, float rest) {
                    float vn=dot(v[i]-vel, n);
                    add(i, -1, key, n, vel, (d<0 && vn*dt>d)?d/dt:std::max(beta*(d-.00005f), vn<-.16f?-rest*vn:0.f), mu);
                };
                if (p[i].z-r<table+.00055f)make(-1, {0, 0, 1}, {}, table+r-p[i].z, .35f, .22f);
                bowls[0].collide(p[i], v[i], r, dt, -2, .32f, .10f, make);
                bowls[1].collide(p[i], v[i], r, dt, -4, material[2], material[3], make);
                for (auto &tri:moving) {
                    V n, vel;
                    float depth;
                    if (tri.hit(p[i], r+.0007f, n, depth, vel))make(-6-int(&tri-moving), n, vel, depth, material[1], .03f);
                }
                for (auto &box:hand) {
                    V n, vel;
                    float depth;
                    if (box.hit(p[i], r, n, depth, vel))make(-10-int(&box-hand), n, vel, depth, .38f, .08f);
                }
            }
            for (auto pair:pairs) {
                int i=pair.i, j=pair.j;
                if (island[i]>=0 || island[j]>=0)continue;
                V diff=p[i]-p[j];
                float ds=dot(diff, diff), diam=rad[i]+rad[j];
                if (ds>=(diam+.0005f)*(diam+.0005f))continue;
                float dist=sqrtf(std::max(ds, 1e-14f));
                V normal=diff*(1/dist);
                float vn=dot(v[i]-v[j], normal);
                add(i, j, j, normal, {}, (dist>diam && vn*dt>diam-dist)?(diam-dist)/dt:std::max(beta*(diam-dist-.00006f), vn<-.2f?-.10f*vn:0.f), material[0]);
            }
            auto apply=[&](Constraint& c, V impulse) {
                v[c.i]+=impulse*c.weight;
                if (c.j>=0)v[c.j]-=impulse*(1-c.weight);
            };
            // Warm-start persistent contacts before projected Gauss-Seidel sweeps.
            for (auto &c:constraints)apply(c, c.n*c.normal+c.tangent);
            // Project the normal impulse onto compression and the tangential
            // impulse onto the Coulomb friction disk. Both bodies receive
            // equal and opposite momentum changes.
            auto solve=[&](Constraint &c) {
                V rel=v[c.i]-(c.j<0?c.other:v[c.j]);
                float un=dot(rel, c.n);
                float normal=std::max(0.f, c.normal+c.bias-un);
                V tang=c.tangent-(rel-c.n*un);
                float mag=dot(tang, tang), cap=normal*c.mu;
                if (mag>cap*cap)tang=tang*(cap/sqrtf(mag));
                apply(c, c.n*(normal-c.normal)+tang-c.tangent);
                c.normal=normal;
                c.tangent=tang;
            };
            for (int iter=0;iter<4;iter++) {
                if ((iter+s)%2)for (auto it=constraints.rbegin();it!=constraints.rend();++it)solve(*it);
                else for (auto &c:constraints)solve(c);
            }
            for (auto &c:constraints)if (c.cache)c.cache->impulse=c.n*c.normal+c.tangent;
            for (int i=0;i<N;i++) {
                p[i]+=v[i]*dt;
                V d=p[i]-ref[i];
                if (dot(d, d)>.249f*skin*skin)rebuild=true;
            }
            interval+=dt;
            if (interval>=.12f) {
                for (int i=0;i<N;i++) {
                    parent[i]=i;
                    size[i]=1;
                    supported[i]=0;
                    onTool[i]=0;
                    peak[i]=0;
                    energy[i]=0;
                    delay[i]=1e9f;
                }
                for (const auto &c:constraints)if (c.j>=0) {
                    int i=root(c.i), j=root(c.j);
                    if (i!=j) {
                        if (size[i]<size[j])std::swap(i, j);
                        parent[j]=i;
                        size[i]+=size[j];
                    }
                }
                for (const auto &c:constraints)if (c.j<0 && c.cache) {
                    int i=root(c.i);
                    if (c.cache->key<=-6)onTool[i]=1;
                    else if (c.n.z>.3f && c.normal>0)supported[i]=1;
                }
                for (int i=0;i<N;i++)if (island[i]<0) {
                    int g=root(i);
                    V d=(p[i]-checkpoint[i])*(1/interval);
                    float u=dot(d, d);
                    peak[g]=std::max(peak[g], u);
                    energy[g]+=u;
                    delay[g]=std::min(delay[g], quiet[i]);
                }
                for (int i=0;i<N;i++)if (island[i]<0) {
                    int g=root(i);
                    bool rest=supported[g]&&!onTool[g]&&peak[g]<.022f*.022f&&energy[g]<.0033f*.0033f*size[g];
                    quiet[i]=rest?delay[g]+interval:0;
                    if (quiet[i]>.60f) {
                        island[i]=g;
                        v[i]={};
                        hasSleep=true;
                    }
                }
                checkpoint=p;
                interval=0;
            }
        }
        std::memcpy(out+std::max(0, f+1)*N, p.data(), N*sizeof(V));
    }
}
