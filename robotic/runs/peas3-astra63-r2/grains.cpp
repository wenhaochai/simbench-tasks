// Frictional granular dynamics. Units: mm, seconds. Equal inertial masses.
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <vector>
#include <cstdio>
#include <cstring>
#include <utility>
using namespace std;

struct V {
    float x,y,z;
    V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
    V operator*(float s)const{return {x*s,y*s,z*s};}
    V& operator+=(V b){return *this=*this+b;}
    V& operator-=(V b){return *this=*this-b;}
    float dot(V b)const{return x*b.x+y*b.y+z*b.z;}
    float sq()const{return dot(*this);}
    V cross(V b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    V unit()const{return *this*(1.f/sqrtf(max(1.e-18f,sq())));}
};
struct Pose {
    V p,x,y,z;
    V world(V q)const{return x*q.x+y*q.y+z*q.z;}
    V local(V q)const{V v=q-p;return {x.dot(v),y.dot(v),z.dot(v)};}
};
struct Bin {
    float x,y,cs,sn,rx,ry,base,top,flare,corner,thick;
};
struct Tri {
    V p[3],e[3],edgeN[3],n;float ide[3];
    Tri(V a,V b,V c){
        p[0]=a;p[1]=b;p[2]=c;
        n=(b-a).cross(c-a).unit();
        for(int i=0;i<3;i++){e[i]=p[(i+1)%3]-p[i];edgeN[i]=n.cross(e[i]);ide[i]=1.f/e[i].sq();}
    }
    V separation(V q,float band)const{
        float d=n.dot(q-p[0]); if(fabsf(d)>band) return n*d;
        V best={0,0,10000};bool outside=false;
        for(int i=0;i<3;i++){
            V u=q-p[i];
            if(edgeN[i].dot(u)<0){
                outside=true;
                V a=u-e[i]*clamp(u.dot(e[i])*ide[i],0.f,1.f);
                if(a.sq()<best.sq())best=a;
            }
        }
        return outside?best:n*d;
    }
};
struct Grain { V p; float r; };
struct Contact {
    int i,j; // j=-1: prescribed boundary
    V n,wallv;
    float goal,mu;
    V impulse;
    int key;
};
struct Old {int key;V imp;};
struct Params {
    float dt,gravity,wallmu,binmu,mu,traymu,rest,restfloor,thickness,beta,warm,table;
    int iters;
};

struct World {
    Params P;
    int N;
    Bin bins[2];
    vector<Tri> panels;
    vector<Grain> g;
    vector<V> v;
    vector<Contact> ct;
    vector<Old> old;
    vector<int> start,head,next,cell;
    vector<int> active,quiet;
    vector<char> supported;
    int tick=0;
    V lo,hi; float invcell,maxrad,margin;
    int stride,layer,sz;
    static constexpr int SLEEP=38;
    World(Params p, Bin* b, int count, Grain* a, V* tri, int nt):P(p),N(count),g(a,a+N),v(N),start(N+1),next(N),cell(N),quiet(N) {
        bins[0]=b[0];bins[1]=b[1];
        for(int k=0;k<nt;k++)panels.emplace_back(tri[3*k],tri[3*k+1],tri[3*k+2]);
        lo=hi=tri[0];
        for(int k=1;k<3*nt;k++){
            V u=tri[k];lo={min(lo.x,u.x),min(lo.y,u.y),min(lo.z,u.z)};hi={max(hi.x,u.x),max(hi.y,u.y),max(hi.z,u.z)};
        }
        ct.reserve(N*6);old.reserve(N*6);active.reserve(N);
        maxrad=0;for(auto &u:g)maxrad=max(maxrad,u.r);
        margin=0.16f;
        invcell=1.f/(maxrad*2+margin+.01f);
        stride=int(960*invcell)+6;layer=stride*stride;sz=layer*(int(620*invcell)+6);
        head.assign(sz,-1);
    }
    void contact(int i,int j,V n,float d,V vel,float mu,float bounce,int key){
        // Baumgarte separation for overlap; speculative constraints for tiny gaps.
        float vn=(v[i]-(j<0?vel:v[j])).dot(n);
        float goal = min(550.f, -d*(d<0 ? P.beta : 1.f)/P.dt);
        if(vn < -155.f)goal=max(goal,-vn*bounce);
        ct.push_back({i,j,n,vel,goal,mu,{0,0,0},key});
    }
    void container(int i,const Bin& b,int id){
        auto &a=g[i]; V p=a.p; float r=a.r;
        if(p.z>b.top+r+margin)return;
        float dx=p.x-b.x, dy=p.y-b.y;
        float x=dx*b.cs+dy*b.sn,y=dy*b.cs-dx*b.sn;
        float X=fabsf(x),Y=fabsf(y);
        if(X>b.rx+18 || Y>b.ry+18)return;
        float u=X-b.rx+b.corner, w=Y-b.ry+b.corner;
        float d=max(u,w);V normal;
        if(u>0&&w>0){ d=sqrtf(u*u+w*w);normal={copysignf(u/d,x),copysignf(w/d,y),0}; }
        else normal=u>w?V{copysignf(1.f,x),0,0}:V{0,copysignf(1.f,y),0};
        d-=b.corner;
        float mu=id?P.traymu:P.binmu;
        int key=-10-5*id;
        if(d<0&&p.z<b.base+r+margin&&p.z>b.base-2*r)contact(i,-1,{0,0,1},p.z-b.base-r,{},mu,P.restfloor,key);
        if(d < -r-margin-1)return;
        // distance to a tapered shell, capped by the rounded lip
        float slope=b.flare/(b.top-b.base);
        float mid=d-b.thick*.5f;
        float h=clamp((p.z-b.base+slope*mid)/(1.f+slope*slope),0.f,b.top-b.base);
        float radial=mid-slope*h,vertical=p.z-b.base-h;
        float rad=r+.5f*b.thick;
        if(radial*radial+vertical*vertical<(rad+margin)*(rad+margin)){
            float l=sqrtf(max(1.e-12f,radial*radial+vertical*vertical));
            V n={(normal.x*b.cs-normal.y*b.sn)*radial/l,(normal.y*b.cs+normal.x*b.sn)*radial/l,vertical/l};
            contact(i,-1,n,l-rad,{},mu,P.rest,key-1);
        }
    }
    void scoop(int i, const Pose& h,const Pose& h2){
        auto &a=g[i]; V q=h.local(a.p);float band=a.r+P.thickness*.5f;
        float m=band+margin+.25f;
        if(q.x<lo.x-m||q.x>hi.x+m||q.y<lo.y-m||q.y>hi.y+m||q.z<lo.z-m||q.z>hi.z+m)return;
        for(int k=0;k<(int)panels.size();k++){
            V d=panels[k].separation(q,m);
            if(d.sq()<(band+margin)*(band+margin)){
                float l=sqrtf(max(d.sq(),1.e-12f));V n=h.world(d)*(1.f/l);
                V c=q-d;
                V vel=(h2.p-h.p+h2.world(c)-h.world(c))*(1.f/P.dt);
                contact(i,-1,n,l-band,vel,P.wallmu,P.rest,-100-k);
                quiet[i]=0;
            }
        }
    }
    void grid(){
        for(int i=0;i<N;i++){
            V p=g[i].p;
            int x=int((p.x+120)*invcell)+2,y=int((p.y+300)*invcell)+2,z=int((p.z+100)*invcell)+2;
            if(x<1||x>=stride-1||y<1||y>=stride-1||z<1||z>=sz/layer-1){cell[i]=-1;continue;}
            int h=x+stride*y+layer*z;
            cell[i]=h;next[i]=head[h];head[h]=i;
        }
    }
    void pairs(int i){
        auto a=g[i]; int c=cell[i];if(c<0)return;
        for(int z=c-layer;z<=c+layer;z+=layer)
        for(int y=z-stride;y<=z+stride;y+=stride)
        for(int h=y-1;h<=y+1;h++)
        for(int j=head[h];j!=-1;j=next[j]){
            if(j>=i && quiet[j]<SLEEP)continue;
            V d=a.p-g[j].p;float rad=a.r+g[j].r;
            if(d.sq()<(rad+margin)*(rad+margin)){
                float l=sqrtf(max(1.e-12f,d.sq()));V n=d*(1.f/l);
                if(quiet[j]>=SLEEP){
                    if(l<rad-.22f || v[i].dot(n)<-32.f || (v[i].sq()>3600 && l<rad)){
                        quiet[j]=0;active.push_back(j);
                    }else{
                        contact(i,-1,n,l-rad,{},P.mu,P.rest,j);continue;
                    }
                }
                contact(i,j,n,l-rad,{},P.mu,P.rest,j);
            }
        }
    }
    inline void solve(Contact &c){
        V &a=v[c.i]; bool two=c.j>=0;V b=two?v[c.j]:c.wallv;
        V change=b-a; float m=two?.5f:1.f;
        V test=c.impulse+(change+c.n*c.goal)*m;
        float press=max(0.f,test.dot(c.n));
        V f={};
        if(press>0){
            V axis=c.n*press;V tan=test-axis;float limit=c.mu*press;
            if(tan.sq()>limit*limit)tan=tan*(limit/sqrtf(tan.sq()));
            f=axis+tan;
        }
        V diff=f-c.impulse;c.impulse=f;
        a+=diff;if(two)v[c.j]-=diff;
    }
    bool restsOnGrain(int i)const{
        auto a=g[i];int c=cell[i];if(c<0)return false;
        for(int z=c-layer;z<=c;z+=layer)
        for(int y=z-stride;y<=z+stride;y+=stride)
        for(int h=y-1;h<=y+1;h++)
        for(int j=head[h];j!=-1;j=next[j]){
            if(a.p.z<=g[j].p.z+.1f)continue;
            float rad=a.r+g[j].r+margin;
            if((a.p-g[j].p).sq()<rad*rad)return true;
        }
        return false;
    }
    void step(const Pose &h,const Pose &h2){
        grid();active.clear();ct.clear();tick=(tick+1)%16;
        V wh=h.world((hi+lo)*.5f)+h.p;float bound=0.5f*sqrtf((hi-lo).sq())+maxrad+5;
        // Recheck the support of sleeping grains, staggered across timesteps. This
        // also wakes them when their support is removed, not just on an impact.
        for(int i=tick;i<N;i+=16)if(quiet[i]>=SLEEP){
            auto a=g[i];float z=a.p.z-a.r;
            if(z<=P.table+margin || fabsf(z-bins[0].base)<margin || fabsf(z-bins[1].base)<margin)continue;
            if(!restsOnGrain(i))quiet[i]=0;
        }
        // Wake a resting grain on actual tool contact, or by impulse from a neighbor.
        for(int i=0;i<N;i++){
            if(quiet[i]>=SLEEP){
                if((g[i].p-wh).sq()>bound*bound)continue;
                scoop(i,h,h2);if(quiet[i]>=SLEEP)continue;
                while(!ct.empty()&&ct.back().i==i)ct.pop_back();
            }
            active.push_back(i);
        }
        vector<int> &indices=active;
        for(int l=0;l<(int)indices.size();l++){
            int i=indices[l];auto &a=g[i];
            v[i].z-=P.dt*P.gravity;
            int ix=ct.size();
            container(i,bins[0],0);container(i,bins[1],1);
            if(a.p.z<P.table+a.r+margin&&fabsf(a.p.y-140)<490 && a.p.x>30 && a.p.x<640)
                contact(i,-1,{0,0,1},a.p.z-P.table-a.r,{},P.binmu,P.restfloor,-2);
            if((a.p-wh).sq()<bound*bound)scoop(i,h,h2);
            pairs(i);
            // Persistent contact impulses, indexed by particle and neighbor.
            for(int k=ix;k<(int)ct.size();k++){
                auto &c=ct[k];
                for(int a=start[i];a<start[i+1];a++)if(old[a].key==c.key){
                    c.impulse=old[a].imp*P.warm;break;
                }
            }
        }
        for(int i=0;i<N;i++)if(cell[i]>=0)head[cell[i]]=-1;
        for(auto &c:ct){v[c.i]+=c.impulse;if(c.j>=0)v[c.j]-=c.impulse;}
        for(int l=0;l<P.iters;l++){
            if(l&1){for(int k=int(ct.size())-1;k>=0;k--)solve(ct[k]);}
            else for(auto &c:ct)solve(c);
        }
        fill(start.begin(),start.end(),0);
        for(auto &c:ct)start[c.i+1]++;
        for(int i=1;i<=N;i++)start[i]+=start[i-1];
        old.resize(ct.size());
        for(auto &c:ct)old[--start[c.i+1]]={c.key,c.impulse};
        for(int i=0;i<N;i++)start[i]=start[i+1];
        start[N]=ct.size();
        // Sleep only under support connected to the stationary world. Propagate the
        // support flag from contacts with a bin/table and already stationary grains.
        supported.assign(N,0);
        for(auto &c:ct)if(c.j<0 && c.key>-100 && c.impulse.z>.01f)supported[c.i]=1;
        for(int pass=0;pass<3;pass++)for(auto &c:ct)if(c.j>=0){
            if(c.impulse.z>.01f && supported[c.j])supported[c.i]=1;
            if(c.impulse.z<-.01f && supported[c.i])supported[c.j]=1;
        }
        for(int i:active){
            V a=v[i];g[i].p+=a*P.dt;
            if(a.sq()<100.f && supported[i]){if(++quiet[i]>=SLEEP)v[i]={};}else quiet[i]=0;
        }
    }
};
extern "C" void simulate(Params *params, Bin *bins, int count, Grain* init, int nt, V *tri,
                         int frames, int substeps, int settle, Pose *poses, V *out){
    World w(*params,bins,count,init,tri,nt);
    for(int s=0;s<settle;s++)w.step(poses[0],poses[0]);
    for(int f=0;f<frames;f++){
        if(f>0)for(int s=(f-1)*substeps;s<f*substeps;s++)w.step(poses[s],poses[s+1]);
        for(int i=0;i<count;i++)*out++=w.g[i].p;
    }
}
