#include <cmath>
#include <algorithm>
#include <vector>

#include <cstdint>
#include <unordered_map>

struct V {
    double x,y,z;
    V operator+(V b)const {
        return {x+b.x,y+b.y,z+b.z};
    }
    V operator-(V b)const {
        return {x-b.x,y-b.y,z-b.z};
    }
    V operator*(double k)const {
        return {x*k,y*k,z*k};
    }
    V& operator+=(V b) {
        x+=b.x;
        y+=b.y;
        z+=b.z;
        return *this;
    }
    double dot(V b)const {
        return x*b.x+y*b.y+z*b.z;
    }
    double len2()const {
        return dot(*this);
    }
    V cross(V b)const {
        return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};
    }
};
struct Link {
    int i,j;
    double length,stiff;
};
struct Finger {
    V origin,axes[3];
    double lo,hi;
    int sign;
    V local(V p) const {
        V d=p-origin;
        return {d.dot(axes[0]),d.dot(axes[1]),d.dot(axes[2])};
    }
    V dir(V p) const {
        return axes[0]*p.x+axes[1]*p.y+axes[2]*p.z;
    }
};
static inline void friction(V& p,V dp,V n,double normal,double mu) {
    V slip=dp-n*dp.dot(n);
    double d2=slip.len2(),limit=mu*normal;
    if(d2>1e-18)p+=slip*(-std::min(1.,limit/std::sqrt(d2)));
}
// Project the unilateral contact with a chamfered finger pad. Accumulate
// tangential impulses only up to the local Coulomb cone at this contact.
struct Contact {
    V n, motion;
    double gap,mu,soft,impulse;
};
// Convex outline of the rubber-faced finger in the tool's x/z plane.
static const double toe[][2]={{-.070,.020},{-.052,.024},{.016,-.004},{.021,-.014},{.016,-.022},{-.019,-.053},{-.045,-.052},{-.070,-.040}};
struct Outline {
    static constexpr int count=8;
    V n[count];
    double offset[count];
    Outline() {
        for(int i=0;i<count;i++) {
            auto a=toe[i],b=toe[(i+1)%count];
            V v={a[1]-b[1],0,b[0]-a[0]};
            n[i]=v*(1/std::sqrt(v.len2()));
            offset[i]=n[i].x*a[0]+n[i].z*a[1];
        }
    }
};
static const Outline outline;
// A through-opening passes between the elastomer ribs. Its dimensions are
// measured in the same local frame as the outer outline.
struct Aperture {
    V n[Outline::count];
    double offset[Outline::count];
    Aperture() {
        V center={};
        for(const auto& q:toe)center+=V{q[0],0,q[1]}*(1./Outline::count);
        for(int i=0;i<Outline::count;i++) {
            V raw={outline.n[i].x/.60,0,outline.n[i].z/.53};
            n[i]=raw*(1./std::sqrt(raw.len2()));
            V pt={center.x+.60*(toe[i][0]-center.x),0,center.z+.53*(toe[i][1]-center.z)};
            offset[i]=n[i].dot(pt);
        }
    }
    double clearance(V v,int& face)const {
        double d=-1.;
        for(int j=0;j<Outline::count;j++) {
            double h=n[j].dot(v)-offset[j];
            if(h>d) {
                face=j;
                d=h;
            }
        }
        return -d;
    }
};
static const Aperture aperture;
static bool fingerContact(V p,V previous,const Finger& f,const Finger& old,double radius,double mu,double table,Contact& out) {
    V v=f.local(p);
    double y=v.y*f.sign;
    if(y<f.lo-radius-.006||y>f.hi+radius+.006||v.x<-.083||v.x>.034||v.z<-.066||v.z>.037)return false;
    constexpr int nf=2+Outline::count;
    double d[nf]={f.lo-y,y-f.hi};
    V normals[nf]={{0.,double(-f.sign),0.},{0.,double(f.sign),0.}};
    int nearest=d[0]>d[1]?0:1;
    for(int j=2;j<nf;j++) {
        normals[j]=outline.n[j-2];
        d[j]=normals[j].dot(v)-outline.offset[j-2];
        if(d[j]>radius+.006)return false;
        if(d[j]>d[nearest])nearest=j;
    }
    if(d[nearest]<radius) {
        V u=old.local(previous);
        double y0=u.y*f.sign,entry=-1.,perimeter=-1.;
        for(int j=0;j<nf;j++) {
            double before=j==0?old.lo-y0:(j==1?y0-old.hi:normals[j].dot(u)-outline.offset[j-2]);
            if(j>=2)perimeter=std::max(perimeter,d[j]);
            if(before>=radius-1e-7 && d[j]<before) {
                double t=(before-radius)/(before-d[j]);
                if(t>entry) {
                    entry=t;
                    nearest=j;
                }
            }
        }
        if(entry<0 && y0<old.lo+.002 && y>f.lo && perimeter<0)nearest=0;
    }
    int apertureFace=0;
    double innerGap=aperture.clearance(v,apertureFace);
    if(innerGap>radius+.006)return false;
    // Entering a thin wall from the bore must resolve back toward the bore.
    int previousFace=0;
    double previousInner=aperture.clearance(old.local(previous),previousFace);
    if(innerGap>d[nearest] || (innerGap<radius && previousInner>=radius && d[nearest]<radius)) {
        nearest=2;
        d[nearest]=innerGap;
        normals[nearest]=aperture.n[apertureFace]*(-1);
    }
    V oldv=v;
    oldv.y+=(old.lo-f.lo)*f.sign;
    V motion=p-(old.origin+old.dir(oldv));
    if(table-p.z>d[nearest]) {
        motion.z=0;
        out={{0,0,-1},motion,table-p.z-radius,.52,.045,0};
    }
    else out={f.dir(normals[nearest]),motion,d[nearest]-radius,nearest==0?mu:.32,.009,0};
    return true;
}
static void resolve(V& p,V prev,Contact* c,int n) {
    V correction={};
    // Initialize the coupled solve with its most strongly compressed pair.
    // Opposing pads can have a large normal load at nearly zero net force.
    double bestGain = 0;
    int pairA = -1, pairB = -1;
    double impulseA = 0, impulseB = 0;
    for (int i = 0; i < n; i++) for (int j = 0; j < i; j++) {
        double g = c[i].n.dot(c[j].n);
        if (g > -.8) continue;
        double a = 1 + c[i].soft, b = 1 + c[j].soft, det = a*b - g*g;
        double x = (g*c[j].gap - b*c[i].gap) / det;
        double y = (g*c[i].gap - a*c[j].gap) / det;
        double gain = -(x*c[i].gap + y*c[j].gap);
        if (x > 0 && y > 0 && gain > bestGain) {
            bestGain = gain;
            pairA = i; pairB = j;
            impulseA = x; impulseB = y;
        }
    }
    if (pairA >= 0) {
        c[pairA].impulse = impulseA;
        c[pairB].impulse = impulseB;
        correction = c[pairA].n*impulseA + c[pairB].n*impulseB;
    }
    V tangential[3]={};
    for(int k=0;k<(n==1?1:12);k++)for(int j=0;j<n;j++) {
        Contact& a=c[j];
        double residual=a.gap+a.n.dot(correction)+a.soft*a.impulse;
        double inc=std::max(-a.impulse,-residual/(1+a.soft));
        a.impulse+=inc;
        correction+=a.n*inc;
        // Balance the tangential reactions of all contacting bodies. In a
        // squeeze, the weaker friction contact can slide against the table.
        V slip=p-prev-a.motion+correction;
        slip=slip-a.n*slip.dot(a.n);
        V reaction=tangential[j]-slip;
        double limit=a.impulse*a.mu;
        if(reaction.len2()>limit*limit)reaction=reaction*(limit/std::sqrt(reaction.len2()));
        correction+=reaction-tangential[j];
        tangential[j]=reaction;
    }
    p+=correction;
}
static bool padImpulse(V& p,V prev,const Finger* f,const Finger* old,double radius,double table,double halfThickness,double mu,double tableMu) {
    Contact c[3];
    int count=0;
    for(int h=0;h<2;h++)if(fingerContact(p,prev,f[h],old[h],radius,mu,table,c[count]))count++;
    if(!count)return false;
    double gap=p.z-table-halfThickness;
    if(gap<.006)c[count++]={{0,0,1},{0,0,0},gap,tableMu,.0001,0};
    resolve(p,prev,c,count);
    return true;
}
struct Pair {
    int i,j,k,l;
    double b,c;
    V norm;
    double distance;
};

static uint64_t key(int x,int y,int z) {
    return (uint64_t(x+200000)&0xfffff)<<40 | (uint64_t(y+200000)&0xfffff)<<20 | (uint64_t(z+200000)&0xfffff);
}
// Vertex/face collision candidates. A spatial hash indexes the deformed cloth,
// so material points separated in the rest sheet can touch on either side.
static void candidates(const std::vector<V>& p,const std::vector<V>& prev,int H,int W,double thick,std::vector<Pair>& pairs) {
    pairs.clear();
    const int N=p.size();
    // A vertex in a fold usually meets one or two fabric patches. Keep the
    // individual tractions on neighboring facets. In a densely compressed
    // bundle, bound the manifold and replace redundant supporting planes.
    struct Manifold { int count=0; int slots[6]; };
    std::vector<Manifold> manifolds(N);
    auto offer = [&](const Pair& contact) {
        Manifold& m = manifolds[contact.i];
        if (m.count < 6) {
            m.slots[m.count++] = (int)pairs.size();
            pairs.push_back(contact);
            return;
        }
        int slot = m.slots[0];
        double priority = -1e20;
        for (int j = 0; j < m.count; j++) {
            const Pair& prior = pairs[m.slots[j]];
            double redundant = (prior.norm.dot(contact.norm) > .75 ? 1. : 0.);
            double score = redundant + prior.distance;
            if (score > priority) { priority = score; slot = m.slots[j]; }
        }
        if (contact.distance < pairs[slot].distance) pairs[slot] = contact;
    };
    double cell=.023;
    std::unordered_map<uint64_t,int> heads;
    heads.reserve(N);
    std::vector<int> next(N);
    for(int i=0;i<N;i++) {
        auto q=p[i];
        uint64_t k=key(floor(q.x/cell),floor(q.y/cell),floor(q.z/cell));
        auto it=heads.emplace(k,-1).first;
        next[i]=it->second;
        it->second=i;
    }
    for(int r=0;r<H-1;r++)for(int col=0;col<W-1;col++) {
        int a=r*W+col;
        for(int t=0;t<2;t++) {
            int j=t?a+W+1:a,k=a+1,l=a+W;
            V o=p[j],v=p[k]-o,w=p[l]-o,n=v.cross(w);
            double norm2=n.len2();
            if(norm2<1e-14)continue;
            n=n*(1/std::sqrt(norm2));
            double vv=v.len2(),ww=w.len2(),vw=v.dot(w);
            double pad=thick+.005;
            int xmin=floor((std::min({o.x,p[k].x,p[l].x})-pad)/cell),xmax=floor((std::max({o.x,p[k].x,p[l].x})+pad)/cell);
            int ymin=floor((std::min({o.y,p[k].y,p[l].y})-pad)/cell),ymax=floor((std::max({o.y,p[k].y,p[l].y})+pad)/cell);
            int zmin=floor((std::min({o.z,p[k].z,p[l].z})-pad)/cell),zmax=floor((std::max({o.z,p[k].z,p[l].z})+pad)/cell);
            for(int x=xmin;x<=xmax;x++)for(int y=ymin;y<=ymax;y++)for(int z=zmin;z<=zmax;z++) {
                auto it=heads.find(key(x,y,z));
                if(it==heads.end())continue;
                for(int i=it->second;i>=0;i=next[i]) {
                    if(std::abs(i/W-r)<=2&&std::abs(i%W-col)<=2)continue;
                    V d=p[i]-o;
                    double h=n.dot(d);
                    if(std::abs(h)>pad)continue;
                    double u=v.dot(d),s=w.dot(d);
                    double b=(u*ww-s*vw)/norm2,c=(s*vv-u*vw)/norm2;
                    if(b<-.03||c<-.03||b+c>1.03)continue;
                    V before=prev[i]-(prev[j]*(1-b-c)+prev[k]*b+prev[l]*c);
                    V lastNormal=(prev[k]-prev[j]).cross(prev[l]-prev[j]);
                    double side=lastNormal.dot(before);
                    double sign = side < 0 ? -1. : 1.;
                    offer({i,j,k,l,b,c,n*sign,h*sign});
                }
            }
        }
    }
}
struct Bounds {
    V lo,hi;
};
static bool overlaps(const Bounds& a, const Bounds& b) {
    return a.hi.x>=b.lo.x && a.lo.x<=b.hi.x && a.hi.y>=b.lo.y && a.lo.y<=b.hi.y && a.hi.z>=b.lo.z && a.lo.z<=b.hi.z;
}
struct Hull {
    int body,link,first,count;
    V center,half;
};
struct Plane {
    V n;
    double offset;
};
struct Transform {
    V origin, axis[3];
    V local(V p) const {
        V d=p-origin;
        return {axis[0].dot(d),axis[1].dot(d),axis[2].dot(d)};
    }
    V direction(V v) const {
        return axis[0]*v.x+axis[1]*v.y+axis[2]*v.z;
    }
    V world(V v)const {
        return origin+direction(v);
    }
    Bounds bounds(const Hull& shape)const {
        V c=world(shape.center);
        V a=axis[0]*shape.half.x,b=axis[1]*shape.half.y,d=axis[2]*shape.half.z;
        V h={std::abs(a.x)+std::abs(b.x)+std::abs(d.x)+.010,std::abs(a.y)+std::abs(b.y)+std::abs(d.y)+.010,std::abs(a.z)+std::abs(b.z)+std::abs(d.z)+.010};
        return {c-h,c+h};
    }
};
struct HullPoint {
    int index;
    const Hull* hull;
    const Transform *pose,*old;
};
static void bodyContacts(const std::vector<V>& p,const Bounds& cloth,const std::vector<Hull>& hulls,const Transform* poses,int tick,std::vector<HullPoint>& result) {
    result.clear();
    for(const Hull& h:hulls) {
        const Transform* pose=poses+14*tick+7*h.body+h.link;
        Bounds b=pose->bounds(h);
        if(!overlaps(cloth,b))continue;
        for(int i=0;i<(int)p.size();i++) {
            V x=p[i];
            if(x.x>=b.lo.x && x.x<=b.hi.x && x.y>=b.lo.y && x.y<=b.hi.y && x.z>=b.lo.z && x.z<=b.hi.z)result.push_back({i,&h,pose,pose-14});
        }
    }
}
static void solveBody(V& p,V prev,const HullPoint& pair,const Plane* planes,double radius,double table,double mu) {
    const Hull& hull=*pair.hull;
    V local=pair.pose->local(p);
    const Plane* closest=nullptr;
    double distance=-1e9;
    for(int i=0;i<hull.count;i++) {
        const Plane& plane=planes[hull.first+i];
        double d=local.dot(plane.n)+plane.offset;
        if(d>=radius)return;
        if(d>distance) {
            distance=d;
            closest=&plane;
        }
    }
    V normal=pair.pose->direction(closest->n),motion=p-pair.old->world(local);
    if(table-p.z>distance) {
        distance=table-p.z;
        normal={0,0,-1};
        motion.z=0;
    }
    Contact contact[2]={{normal,motion,distance-radius,.37,.018,0}};
    int count=1;
    double floorGap=p.z-table-radius;
    if(floorGap<.006)contact[count++]={{0,0,1},{0,0,0},floorGap,mu,.0001,0};
    resolve(p,prev,contact,count);
}

static_assert(sizeof(V) == 3*sizeof(double));
static_assert(sizeof(Transform) == 12*sizeof(double));
static_assert(sizeof(Plane) == 4*sizeof(double));

extern "C" void simulate(int H,int W,int frames,int steps,const double* initial,const double* poses,const double* config,double* output,const double* transforms,int numHulls,const double* shapeData,const double* planeData) {
    const Transform* bodyPoses=reinterpret_cast<const Transform*>(transforms);
    std::vector<Hull> hulls;
    std::vector<HullPoint> bodyPairs;
    for(int i=0;i<numHulls;i++) {
        const double* d=shapeData+10*i;
        hulls.push_back({int(d[0]),int(d[1]),int(d[2]),int(d[3]),{d[4],d[5],d[6]},{d[7],d[8],d[9]}});
    }
    const Plane* planes=reinterpret_cast<const Plane*>(planeData);
    int N=H*W;
    const V* start=(const V*)initial;
    std::vector<V> p(start,start+N),prev(p),v(N);
    std::vector<Link> links;
    const double table=config[0],muTable=config[1],muJaw=config[2],radius=config[3],thick=config[4],bend=config[5];
    int iters=int(config[6]);
    double step=0;
    auto link=[&](int i,int j,double s) {
        links.push_back({i,j,std::sqrt((start[j]-start[i]).len2()),s});
    };
    // The doubled fabric at the stitched hem has a larger contact thickness.
    std::vector<double> localRadius(N),halfThickness(N);
    for(int r=0;r<H;r++)for(int c=0;c<W;c++) {
        int i=r*W+c;
        int border=std::min({r,H-1-r,c,W-1-c});
        double hem=border==0?1.0:(border==1?.65:0.0);
        localRadius[i]=radius+.0015*hem;
        halfThickness[i]=.5*thick+.0013*hem;
        if(r+1<H)link(i,i+W,.96);
        if(c+1<W)link(i,i+1,.96);
        if(r+1<H&&c+1<W) {
            link(i,i+W+1,.65);
            link(i+1,i+W,.65);
        }
        if(c+2<W)link(i,i+2,bend);
        if(r+2<H)link(i,i+2*W,bend);
        if(c+3<W)link(i,i+3,bend*.20);
        if(r+3<H)link(i,i+3*W,bend*.20);
    }
    auto fingers=[&](int tick,Finger* f) {
        for(int b=0;b<2;b++) {
            const double* a=poses+(tick*2+b)*13;
            for(int k=0;k<2;k++) {
                Finger& g=f[b*2+k];
                g.origin=*(V*)a;
                for(int j=0;j<3;j++)g.axes[j]=*(V*)(a+3+j*3);
                g.lo=a[12]*.049;
                g.hi=g.lo+.012;
                g.sign=k?1:-1;
            }
        }
    };
    std::vector<Pair> pairs;
    std::vector<int> active[2];
    Finger f[4],old[4];
    fingers(0,old);
    std::copy(p.begin(),p.end(),(V*)output);
    for(int t=1;t<=(frames-1)*steps;t++) {
        fingers(t,f);
        prev=p;
        bool elevated=false;
        Bounds extent={{1e9,1e9,1e9},{-1e9,-1e9,-1e9}};
        step=config[7+(t-1)/steps]/steps;
        for(int i=0;i<N;i++) {
            v[i].z-=9.81*step;
            p[i]+=v[i]*step;
            elevated|=p[i].z>table+thick*1.05;
            V q=p[i];
            extent.lo={std::min(extent.lo.x,q.x),std::min(extent.lo.y,q.y),std::min(extent.lo.z,q.z)};
            extent.hi={std::max(extent.hi.x,q.x),std::max(extent.hi.y,q.y),std::max(extent.hi.z,q.z)};
        }
        bodyContacts(p,extent,hulls,bodyPoses,t,bodyPairs);
        if(elevated || !pairs.empty())candidates(p,prev,H,W,thick,pairs);
        for(int b=0;b<2;b++) {
            active[b].clear();
            for(int i=0;i<N;i++)if((p[i]-f[2*b].origin).len2()<.0144)active[b].push_back(i);
        }
        for(int it=0;it<iters;it++) {
            bool reverse=(t+it)%2;
            int first=reverse?links.size()-1:0,inc=reverse?-1:1;
            for(int a=first;a>=0&&a<(int)links.size();a+=inc) {
                const Link& e=links[a];
                V dx=p[e.j]-p[e.i];
                double l=sqrt(dx.len2()+1e-20),k=.5*e.stiff*(l-e.length)/l;
                p[e.i]+=dx*k;
                p[e.j]+=dx*(-k);
            }
            for(const Pair& s:pairs) {
                double a=1-s.b-s.c;
                V rel=p[s.i]-p[s.j]*a-p[s.k]*s.b-p[s.l]*s.c;
                double gap=s.norm.dot(rel);
                // The colliding material has finite thickness. An anchor that
                // leaves this patch's contact band no longer transfers load.
                if (gap >= thick || rel.len2() > (thick+.005)*(thick+.005)) continue;
                double inv=1./(1+a*a+s.b*s.b+s.c*s.c);
                double dn=std::min(1.5*thick,thick-gap)*inv;
                V dp=s.norm*dn;
                V change=rel-(prev[s.i]-prev[s.j]*a-prev[s.k]*s.b-prev[s.l]*s.c);
                V slip=change-s.norm*change.dot(s.norm);
                double len=sqrt(slip.len2()+1e-20);
                dp+=slip*(-std::min(inv,dn*.64/len));
                p[s.i]+=dp;
                p[s.j]+=dp*(-a);
                p[s.k]+=dp*(-s.b);
                p[s.l]+=dp*(-s.c);
            }
            for(const HullPoint& hp:bodyPairs)solveBody(p[hp.index],prev[hp.index],hp,planes,halfThickness[hp.index],table,muTable);
            for(int b=0;b<2;b++)for(int i:active[b]) {
                const Finger* g=f+2*b;
                const Finger* o=old+2*b;
                padImpulse(p[i],prev[i],g,o,localRadius[i],table,halfThickness[i],muJaw,muTable);
            }
            for(int i=0;i<N;i++) {
                double depth=table+halfThickness[i]-p[i].z;
                if(depth>0) {
                    p[i].z+=depth;
                    friction(p[i],p[i]-prev[i],{0,0,1},depth,muTable);
                }
            }
        }
        for(int i=0;i<N;i++)v[i]=(p[i]-prev[i])*(std::exp(-step*.85)/step);
        std::copy(f,f+4,old);
        if(t%steps==0)std::copy(p.begin(),p.end(),(V*)output+(t/steps)*N);
    }
}
