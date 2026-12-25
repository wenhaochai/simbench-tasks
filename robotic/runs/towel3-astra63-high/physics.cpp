// Equal mass XPBD sheet, in mm and seconds. All multipliers and compliances
// below absorb the fixed mass and dt^2 factors. vel stores v*dt. out starts
// with the fitted rest mesh. robot holds four kinematic boxes per camera frame.
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstdint>
using std::min; using std::max; using std::vector;
struct V {
    float x,y,z;
    V operator+(V a) const{return {x+a.x,y+a.y,z+a.z};}
    V operator-(V a) const{return {x-a.x,y-a.y,z-a.z};}
    V operator*(float s) const{return {x*s,y*s,z*s};}
    void operator+=(V a){*this=*this+a;}
    void operator-=(V a){*this=*this-a;}
    float dot(V a) const{return x*a.x+y*a.y+z*a.z;}
    float norm2() const{return dot(*this);}
    float len() const{return std::sqrt(norm2());}
    V unit() const{return (*this)*(1.f/max(1.e-9f,len()));}
    V clamp(float r) const {return norm2()>r*r? unit()*r:*this;}
};
struct Box {
    V p,x,y,z,b;
    V to(V a) const {a-=p;return {x.dot(a),y.dot(a),z.dot(a)};}
    V from(V a) const {return p+x*a.x+y*a.y+z*a.z;}
    // signed distance to rounded box and its outward normal
    float sdf(V a,V& n) const {
        const float r=3.5;
        V d={fabsf(a.x)-b.x+r,fabsf(a.y)-b.y+r,fabsf(a.z)-b.z+r};
        float m=max(max(d.x,d.y),d.z);
        if(m>0){
            V t={copysignf(max(d.x,0.f),a.x),copysignf(max(d.y,0.f),a.y),copysignf(max(d.z,0.f),a.z)};
            m=t.len(); n=(x*t.x+y*t.y+z*t.z)*(1.f/m);
        }else n=m==d.x?x*copysignf(1,a.x):m==d.y?y*copysignf(1,a.y):z*copysignf(1,a.z);
        return m-r;
    }
};
Box interp(Box a,Box b,float t){
    auto l=[&](V u,V v){return u+(v-u)*t;};
    return {l(a.p,b.p),l(a.x,b.x).unit(),l(a.y,b.y).unit(),l(a.z,b.z).unit(),a.b};
}
struct Link{int i,j;float rest,alpha,lambda;};
struct Collision{int i,j;V n;float dist,lambda;V tangent;};
struct Pad{int i;V n;float d;V ref;float mu,lambda;V tangent;};
struct Table{float lambda;V tangent;};

// Project the accumulated tangential multiplier onto the Coulomb disk.
// dp is relative displacement divided by the sum of inverse masses.
// When there is no normal pressure the disk shrinks to a point.
inline V friction(V dp,V n,V& sum,float r){
    V next=(sum-(dp-n*dp.dot(n))).clamp(r);
    V dl=next-sum;
    sum=next;
    return dl;
}

extern "C" void simulate(int frames,int nx,int ny, V *out,const Box *robot,float *config){
    const int sub=int(config[0]),iters=int(config[1]);
    float dt=.1f/sub,g=9810.f*dt*dt;
    float height=config[2],diam=config[3],stretch=config[4],shear=config[5],bend=config[6],drag=expf(-dt*config[7]);
    float mu=config[8],selfmu=config[9],rubber=config[10],radius=config[11],soft=config[12];
    int N=nx*ny;
    vector<V> p(out,out+N),prev=p,vel(N);
    vector<Link> links;
    vector<Collision> cols;
    vector<Pad> pads;
    vector<Table> floor(N);

    // Warp, weft and both diagonals use the initial geometry as rest lengths.
    for(int y=0;y<ny;y++)for(int x=0;x<nx;x++){
        int i=y*nx+x;
        auto link=[&](int j,float a){links.push_back({i,j,(p[i]-p[j]).len(),a,0});};
        if(x+1<nx)link(i+1,stretch);
        if(y+1<ny){link(i+nx,stretch);
            if(x+1<nx)link(i+nx+1,shear);
            if(x>0)link(i+nx-1,shear);
        }
    }
    // Spatial hash for short range repulsion
    constexpr int size=65536;
    vector<int> head(size,-1),next(N),keys(N);
    const float search=diam*1.35f,inv=1/search;
    Box last[4];std::copy(robot,robot+4,last);
    for(int frame=1;frame<frames;frame++){
        for(int step=1;step<=sub;step++){
            // Free motion and gravity. Reset all contacts every step.
            pads.clear();
            cols.clear();
            for(int i=0;i<N;i++){
                prev[i]=p[i];
                p[i]+=vel[i]*drag;
                p[i].z-=g;
                floor[i]={};
            }

            // Linearize signed distances near each pad at the predicted position.
            // The extra 4 mm only pads the broad phase. Only penetrating
            // iterates can generate a positive normal multiplier.
            for(int a=0;a<4;a++){
                Box box=interp(robot[(frame-1)*4+a],robot[frame*4+a],float(step)/sub);
                for(int i=0;i<N;i++)if((p[i]-box.p).norm2()<55*55){
                    V n;
                    float d=box.sdf(box.to(p[i]),n);
                    if(d<radius+4){
                        // Displacement of the surface at contact. No persistent
                        // contact pairs or constraints beyond the current step.
                        V ref=box.from(last[a].to(prev[i]));
                        // The pads face one another along opposite local y axes.
                        float inner=std::clamp(.36f+1.1f*n.dot(box.y)*(a%2?-1:1),0.f,1.f);
                        float frictionCoeff=.38f+(rubber-.38f)*inner;
                        pads.push_back({i,n,p[i].dot(n)+radius-d,ref,frictionCoeff,0,{}});
                    }
                }
                last[a]=box;
            }
            for(int i=0;i<N;i++){
                // Query the 27 neighbouring cells before inserting particle i.
                // Immediate grid neighbours are already coupled by springs.
                V a=p[i]*inv;
                int key=int(floorf(a.x))+int(floorf(a.y))*101+int(floorf(a.z))*10103;
                for(int z=key-10103;z<=key+10103;z+=10103)for(int y=z-101;y<=z+101;y+=101)for(int k=y-1;k<=y+1;k++){
                    for(int j=head[k&(size-1)];j>=0;j=next[j]){
                        V delta=p[i]-p[j];
                        if(delta.norm2()>search*search || (i-j<=nx+1&&abs(i%nx-j%nx)<=1))continue;
                        cols.push_back({i,j,delta.unit(),diam,0,{}});
                    }
                }
                key&=size-1;keys[i]=key;next[i]=head[key];head[key]=i;
            }
            for(int key:keys)head[key]=-1;
            for(auto& c:links)c.lambda=0;
            for(int it=0;it<iters;it++){
                // discrete curvature energy along warp and weft
                float kb=bend/(iters+6*bend);
                auto curve=[&](int i,int s){
                    V d=(p[i-s]+p[i+s]-p[i]*2)*kb;
                    p[i-s]-=d;
                    p[i+s]-=d;
                    p[i]+=d*2;
                };
                for(int i=nx;i<N-nx;i++)curve(i,nx);
                for(int y=0;y<N;y+=nx)for(int i=y+1;i<y+nx-1;i++)curve(i,1);

                // XPBD springs. Reverse sweep direction to limit grid bias.
                auto solve=[&](Link& c){
                    V dp=p[c.i]-p[c.j];
                    float d=max(dp.len(),1e-7f);
                    float dl=(c.rest-d-c.alpha*c.lambda)/(2+c.alpha);
                    c.lambda+=dl;
                    V dx=dp*(dl/d);
                    p[c.i]+=dx;
                    p[c.j]-=dx;
                };
                if(it&1){
                    for(int k=links.size()-1;k>=0;k--)solve(links[k]);
                }else{
                    for(auto& c:links)solve(c);
                }

                // Normal multipliers for all three types of contact are
                // unilateral. Each dl can undo at most the current lambda.
                for(auto& c:cols){
                    V dp=p[c.i]-p[c.j];
                    float dl=max(-c.lambda,(c.dist-dp.dot(c.n)-.25f*c.lambda)/2.25f);
                    c.lambda+=dl;
                    V dx=c.n*dl+friction((dp-(prev[c.i]-prev[c.j]))*.5f,c.n,c.tangent,c.lambda*selfmu);
                    p[c.i]+=dx;
                    p[c.j]-=dx;
                }
                for(auto& c:pads){
                    V& a=p[c.i];
                    float dl=max(-c.lambda,(c.d-a.dot(c.n)-soft*c.lambda)/(1+soft));
                    c.lambda+=dl;
                    a+=c.n*dl+friction(a-c.ref,c.n,c.tangent,c.lambda*c.mu);
                }
                for(int i=0;i<N;i++){
                    Table& c=floor[i];
                    V& a=p[i];
                    if(a.z>=height&&c.lambda==0)continue;
                    float dl=max(-c.lambda,height-a.z);
                    c.lambda+=dl;
                    a.z+=dl;
                    a+=friction(a-prev[i],{0,0,1},c.tangent,c.lambda*mu);
                }
            }
            for(int i=0;i<N;i++)vel[i]=p[i]-prev[i];
        }
        std::copy(p.begin(),p.end(),out+frame*N);
    }
}
