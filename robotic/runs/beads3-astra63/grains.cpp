// Tabletop discrete element model. Units: mm, second, one bead mass.
// In-plane dynamics: weight balanced by the table. Compliant normal contacts,
// dissipative collisions, slip friction and static/kinetic floor friction.
#include <cmath>
#include <algorithm>
#include <vector>
using namespace std;

struct V {
    double x, y;
    V operator+(V a) const {return {x+a.x,y+a.y};}
    V operator-(V a) const {return {x-a.x,y-a.y};}
    V operator*(double s) const {return {x*s,y*s};}
    double dot(V a) const {return x*a.x + y*a.y;}
};
struct Grain {V p, v, f; double radius; int next;};
struct End {V p; double z;};
struct Brush {End a,b;};
struct Tool {
    V p,q,dp,dq; double z,dz,inv_l2,rad,reach,load;
    void set(const Brush& b0, const Brush& b1, double t, double rate, const double* cfg){
        V va=b1.a.p-b0.a.p, vb=b1.b.p-b0.b.p;
        p=b0.a.p+va*t; q=b0.b.p+vb*t-p;
        z=b0.a.z+(b1.a.z-b0.a.z)*t;
        dz=b0.b.z+(b1.b.z-b0.b.z)*t-z;
        inv_l2=1./max(q.dot(q),1.e-6);
        dp=va*rate; dq=(vb-va)*rate;
        rad=cfg[0]; reach=cfg[1]; load=cfg[2];
    }
    bool low() const {return min(z,z+dz)<reach+8.;}
};
static inline double sq(double a){return a*a;}

extern "C" void dynamics(int n, int frames, int steps, const double* times, const double* start,
                         const Brush* pose, const double* c, V* history){
    const double k=c[0], damping=c[1], shear=c[2], mu=c[3];
    const double friction=c[4]*9810., viscosity=c[5], stat=c[6];
    const double kb=c[7], db=c[8], bt=c[9], bm=c[10], ramp=c[11];
    vector<Grain> g(n);
    double h=0;
    for(int i=0;i<n;i++){
        g[i]={{start[i*3],start[i*3+1]}, {0,0}, {0,0}, start[i*3+2], -1};
        h=max(h,2*g[i].radius); history[i]=g[i].p;
    }
    // Grid broad phase for grain-grain contacts
    const int N=int(1450./h)+6;
    const double s=1./h;
    vector<int> grid(N*N,-1);
    // Relax tiny overlaps in the sampled first-frame packing at rest,
    // with no tools on the table, before recording time zero.
    int moving=1;
    for(int f=0;f<frames;f++){
        const double dt=(f==0)?.3:max(1.e-6,times[f]-times[f-1]);
        const int sub=max(steps,int(ceil(dt*steps*9.99)));
        const double step=dt/sub;
        for(int it=0;it<sub;it++){
            Tool tools[2]; bool present=false;
            for(int a=0;f>0 && a<2;a++){
                tools[a].set(pose[2*(f-1)+a],pose[2*f+a],(it+.5)/sub,1./dt,c+12+a*3);
                present=present||tools[a].low();
            }
            if(!moving && !present)continue;
            fill(grid.begin(),grid.end(),-1);
            for(int i=0;i<n;i++){
                Grain &a=g[i]; a.f={0.,0.};
                int x=clamp(int((a.p.x+725.)*s),1,N-2);
                int y=clamp(int((a.p.y+430.)*s),1,N-2);
                int cell=x+y*N;
                for(int j=cell-N;j<=cell+N;j+=N)for(int b0=j-1;b0<=j+1;b0++){
                    for(int l=grid[b0];l>=0;l=g[l].next){
                        Grain &b=g[l]; V sep=a.p-b.p;
                        double r=a.radius+b.radius,d2=sep.dot(sep);
                        if(d2>=r*r||d2<1e-18)continue;
                        double d=sqrt(d2); V normal=sep*(1./d), tangent={-normal.y,normal.x};
                        V dv=b.v-a.v;
                        double fn=max(0.,(r-d)*k+damping*dv.dot(normal));
                        double ft=clamp(shear*dv.dot(tangent),-mu*fn,mu*fn);
                        V force=normal*fn+tangent*ft;
                        a.f=a.f+force; b.f=b.f-force;
                    }
                }
                a.next=grid[cell]; grid[cell]=i;
            }
            // Thin footprint of a flat brush. Local compliance rises as the
            // fibre ends first enter the bead layer and load against the table.
            if(present)for(auto &t : tools){
                if(!t.low())continue;
                const double pad=t.rad+h;
                const double x0=t.p.x+min(0.,t.q.x)-pad, x1=t.p.x+max(0.,t.q.x)+pad;
                const double y0=t.p.y+min(0.,t.q.y)-pad, y1=t.p.y+max(0.,t.q.y)+pad;
                for(auto &a:g){
                    if(a.p.x<x0||a.p.x>x1||a.p.y<y0||a.p.y>y1)continue;
                    V sep=a.p-t.p; double u=clamp(sep.dot(t.q)*t.inv_l2,0.,1.);
                    double overlap=t.reach+2*a.radius-t.z-t.dz*u;
                    if(overlap<=0.)continue;
                    sep=sep-t.q*u;double d2=sep.dot(sep),r=t.rad+a.radius;
                    if(d2>=r*r||d2<1e-18)continue;
                    double d=sqrt(d2);V normal=sep*(1./d),tangent={-normal.y,normal.x};
                    V dv=t.dp+t.dq*u-a.v;
                    double compression=clamp(overlap/ramp,0.,1.);
                    // Local force increases smoothly as more of the bristle
                    // bundle makes contact. A shallow pass can leak grains.
                    compression*=compression;
                    double fn=max(0.,(r-d)*kb+db*dv.dot(normal))*compression*t.load;
                    double ft=clamp(bt*dv.dot(tangent),-bm*fn,bm*fn);
                    a.f=a.f+normal*fn+tangent*ft;
                }
            }
            // Symplectic Euler with implicit stick/slip floor friction
            moving=0;
            for(auto &a:g){
                if(a.v.x==0 && a.v.y==0 && a.f.dot(a.f)<=sq(friction*stat)) continue;
                V trial=a.v+a.f*step;
                double speed2=trial.dot(trial);
                if(speed2<=sq(friction*step))a.v={0.,0.};
                else{
                    a.v=trial*((1.-friction*step/sqrt(speed2))/(1.+step*viscosity));
                    a.p=a.p+a.v*step; moving++;
                }
            }
        }
        for(int i=0;i<n;i++)history[f*n+i]=g[i].p;
    }
}
