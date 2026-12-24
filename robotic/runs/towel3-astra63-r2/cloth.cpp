// Particle cloth with a small-step, position-based impulse solver.
// Units mm and seconds. All the particles have the same inverse mass (1).
#include <cmath>
#include <algorithm>
#include <vector>
#include <cstdint>

using std::vector;
using std::abs;
using std::min;
using std::max;

struct V {
    double x,y,z;
    V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
    V operator*(double k)const{return {x*k,y*k,z*k};}
    V operator/(double k)const{return *this*(1/k);}
    V& operator+=(V b){*this=*this+b;return *this;}
    V& operator-=(V b){*this=*this-b;return *this;}
    double dot(V b)const{return x*b.x+y*b.y+z*b.z;}
    double norm2()const{return dot(*this);}
    double norm()const{return sqrt(norm2());}
};
struct Box {
    V c,u,v,w,h;
    V local(V p)const{V d=p-c;return {u.dot(d),v.dot(d),w.dot(d)};}
    V world(V p)const{return c+u*p.x+v*p.y+w*p.z;}
    Box interp(const Box& b,double t)const{
        V a=u*(1-t)+b.u*t; a=a/max(1.e-12,a.norm());
        return {c*(1-t)+b.c*t,a,{-a.y,a.x,0},w,h};
    }
};
struct Edge {int i,j;double L,k;};
struct Bend {int i,d;double a,b,k;};
struct Pair {int i,j;double L;};
struct Contact {int i,b;V point;};

// Project tangential displacement onto the Coulomb disk, whose radius is mu
// times the normal impulse (impulses below are multiplied by dt/mass).
inline V friction(V t,double radius){
    double l=t.norm2();
    if(l<=radius*radius)return t;
    return t*(radius/sqrt(l));
}

struct Cloth {
    int nx,ny,n,steps,iters;
    double r,mu,mu_pad,mu_self,diameter,k_pad,air,damping,bend,shear,stretch,mu_sole;
    vector<V> x,p,vel,vd;
    vector<Edge> edges;
    vector<Bend> bends;
    vector<Pair> pairs;
    vector<Contact> hits;
    vector<int> heads,links;
    Box last[4],boxes[4];
    double dt;
    Cloth(int wid,int ht,const V* initial,const double* param):nx(wid),ny(ht),n(wid*ht),
        steps(param[0]),iters(param[1]),r(param[2]),mu(param[3]),mu_pad(param[4]),
        mu_self(param[5]),diameter(param[6]),k_pad(param[7]),air(param[8]),damping(param[9]),
        bend(param[10]),shear(param[11]),stretch(param[12]),mu_sole(param[13]),
        x(initial,initial+n),p(n),vel(n),vd(n),heads(16384,-1),links(n) {
        dt=.1/steps;
        for(int i=0;i<n;++i){
            int a=i%nx,b=i/nx;
            auto edge=[&](int di,double k){edges.push_back({i,i+di,(x[i+di]-x[i]).norm(),k});};
            if(a<nx-1)edge(1,stretch);
            if(b<ny-1)edge(nx,stretch);
            if(a<nx-1 && b<ny-1)edge(nx+1,shear);
            if(a>0 && b<ny-1)edge(nx-1,shear);
            // Discrete curvature energy: change in the unit tangents of a yarn.
            auto curve=[&](int d){
                double u=(x[i]-x[i-d]).norm(),v=(x[i+d]-x[i]).norm();
                double a=2*v/(u+v),b=2*u/(u+v);
                double compliance=pow(.0005*(u+v),4)/(bend*dt*dt);
                bends.push_back({i,d,a,b,1/(4+a*a+b*b+compliance)});
            };
            if(a>0&&a<nx-1)curve(1);
            if(b>0&&b<ny-1)curve(nx);
        }
    }

    // Locality grid: skip topological neighbours in the same patch.
    static unsigned bucket(int x,int y,int z){return ((unsigned)x*73856093u ^ (unsigned)y*19349663u ^ (unsigned)z*83492791u)&16383;}
    void broadphase(){
        pairs.clear();hits.clear();
        std::fill(heads.begin(),heads.end(),-1);
        double shell=diameter+3.;
        for(int i=0;i<n;++i){
            V q=p[i];
            for(int b=0;b<4;++b){
                if((q-boxes[b].c).norm2()>45*45)continue;
                V l=boxes[b].local(q),h=boxes[b].h;
                if(abs(l.x)<h.x+r+5 && abs(l.y)<h.y+r+5 && abs(l.z)<h.z+r+5)
                    hits.push_back({i,b,boxes[b].world(last[b].local(x[i]))});
            }
            int u=floor(q.x/shell),v=floor(q.y/shell),w=floor(q.z/shell);
            for(int a=u-1;a<=u+1;++a)for(int b=v-1;b<=v+1;++b)for(int c=w-1;c<=w+1;++c){
                for(int j=heads[bucket(a,b,c)];j!=-1;j=links[j]){
                    if((p[j]-q).norm2()>=shell*shell)continue;
                    if(abs(i%nx-j%nx)<=2 && abs(i/nx-j/nx)<=2)continue;
                    pairs.push_back({i,j,diameter});
                }
            }
            int h=bucket(u,v,w);links[i]=heads[h]; heads[h]=i;
        }
    }
    void internal(int iter){
        bool rev=iter%2;
        for(int l=0,lend=edges.size();l<lend;++l){
            const auto& e=edges[rev?lend-1-l:l];
            V d=p[e.i]-p[e.j];
            double length=sqrt(d.norm2()+1.e-16);
            V j=d*(.5*e.k*(e.L/length-1));
            p[e.i]+=j;p[e.j]-=j;
        }
    }
    void curvature(){
        for(auto e:bends){
            V &l=p[e.i-e.d],&m=p[e.i],&h=p[e.i+e.d];
            V j=((l-m)*e.a+(h-m)*e.b)*e.k;
            l-=j*e.a;m+=j*2;h-=j*e.b;
        }
    }
    void self_contact(){
        for(auto c:pairs){
            V &a=p[c.i],&b=p[c.j];V d=a-b;
            double l2=d.norm2();if(l2>=c.L*c.L || l2<1.e-16)continue;
            double L=sqrt(l2),jn=(c.L-L)*.39;
            V normal=d/L;
            V rel=d-(x[c.i]-x[c.j]);
            V j=normal*jn-friction((rel-normal*normal.dot(rel))*.5,mu_self*jn);
            a+=j;b-=j;
        }
    }
    void table(){
        for(int i=0;i<n;++i){
            if(p[i].z>=r)continue;
            double jn=r-p[i].z;
            V v=p[i]-x[i];v.z=0;
            p[i]-=friction(v,mu*jn);
            p[i].z+=jn;
        }
    }
    void fingers(){
        struct Face { V normal,slip; double overlap; };
        for(int l=0,count=hits.size();l<count;){
            int i=hits[l].i;
            V q=p[i],J={};
            Face contacts[4]; int nc=0;
            for(;l<count && hits[l].i==i;++l){
                const auto& hit=hits[l]; const auto& pad=boxes[hit.b];
                V s=pad.local(q),rel=q-hit.point;
                double side=abs(s.x)-pad.h.x, end=abs(s.z)-pad.h.z;
                double d=abs(s.y)-pad.h.y;
                if(side>=r || end>=r || d>=r)continue;
                // Contact quadrature on the inner rubber face. The sample
                // represents a small, compressible patch, not a point.
                double sign=(hit.b&1)?-1:1;
                double face=sign*s.y-pad.h.y;
                if(face>-r && face<r && end<0 && side<0){
                    V n=pad.v*sign;
                    double area=min(1.,-side/2.)*min(1.,-end/2.);
                    contacts[nc++]={n,rel-n*rel.dot(n),(r-face)*area};
                }
                // Contact with the smooth housing and sole. Allow the soft
                // pile to give way under a finger pressing against the table.
                double dz=end+.8*r;
                double dist=max(dz,max(d,side));
                if(dist>=r)continue;
                V n;
                if(dist==dz)n=pad.w*copysign(1.,s.z);
                else if(dist==d)n=pad.v*copysign(1.,s.y);
                else n=pad.u*copysign(1.,s.x);
                double impulse=(dist==dz?.19:.035)*(r-dist);
                J+=n*impulse-friction((rel-n*rel.dot(n)),mu_sole*impulse);
            }
            // Confined compression. Loose yarn loops give way easily with a
            // free surface, stiffen when both sides are loaded. Use projected
            // opposing overlap as the confined part. Solve the pressures in
            // parallel to balance opposite normals. Coulomb friction at each
            // contact, recomputing slip and normal force at every iteration.
            V P=J;
            for(int j=0;j<nc;j++){
                Face f=contacts[j]; double opposing=0;
                for(int k=0;k<nc;k++)opposing=max(opposing,-contacts[k].normal.dot(f.normal)*contacts[k].overlap);
                double confined=min(1.,min(f.overlap,opposing)/(r*.40));
                double jn=(.002+k_pad*confined)*f.overlap;
                V vt=f.slip+(P-f.normal*P.dot(f.normal));
                J+=f.normal*jn-friction(vt*(1./nc),mu_pad*jn);
            }
            p[i]+=J;
        }
    }
    void advance(int step,const Box* path){
        double a=(step+1.)/steps;
        for(int b=0;b<4;++b){last[b]=boxes[b];boxes[b]=path[b].interp(path[4+b],a);}
        for(int i=0;i<n;++i){
            vel[i].z-=9810*dt;
            p[i]=x[i]+vel[i]*(dt*(1-air*dt));
        }
        broadphase();
        curvature();
        for(int k=0;k<iters;k++){
            internal(k+step);
            self_contact();
            fingers();
            table();
        }
        for(int i=0;i<n;i++)vel[i]=(p[i]-x[i])/dt;
        // Dissipation within the weave.
        for(int i=0;i<n;i++){
            V s={};
            if(i%nx)s+=vel[i-1]-vel[i];
            if(i%nx+1<nx)s+=vel[i+1]-vel[i];
            if(i>=nx)s+=vel[i-nx]-vel[i];
            if(i+nx<n)s+=vel[i+nx]-vel[i];
            vd[i]=vel[i]+s*damping;
        }
        vel.swap(vd); x.swap(p);
    }
};

extern "C" void simulate(int nx,int ny,int nt,const V* init,const Box* path,const double* cfg,V* out){
    Cloth cloth(nx,ny,init,cfg);
    for(int j=0;j<4;j++)cloth.boxes[j]=path[j];
    // Sleeping on the table, prior to the first possible contact.
    bool sleeping=true;
    for(int f=0;f<nt;f++){
        if(f>0){
            for(int i=0;i<8;i++){
                const Box& b=path[4*(f-1)+i];
                if(b.c.z-b.h.z<2*cloth.r+2)sleeping=false;
            }
            if(!sleeping)for(int j=0;j<cloth.steps;++j)cloth.advance(j,path+(f-1)*4);
            else for(int j=0;j<4;j++)cloth.boxes[j]=path[4*f+j];
        }
        std::copy(cloth.x.begin(),cloth.x.end(),out+f*nx*ny);
    }
}
