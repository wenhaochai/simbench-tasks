#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
using std::min;
using std::max;
using std::sqrt;
struct V {
    double x,y,z;
    V operator+(V a) const {
        return {x+a.x,y+a.y,z+a.z};
    }
    V operator-(V a) const {
        return {x-a.x,y-a.y,z-a.z};
    }
    V operator*(double k) const {
        return {x*k,y*k,z*k};
    }
    V operator/(double k) const {
        return *this*(1./k);
    }
    V& operator+=(V a){
        *this=*this+a;
        return *this;
    }
    V& operator-=(V a){
        *this=*this-a;
        return *this;
    }
};
static double dot(V a,V b){
    return a.x*b.x+a.y*b.y+a.z*b.z;
}
static V cross(V a,V b){
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
static double norm(V a){
    return sqrt(dot(a,a));
}
static V unit(V a){
    return a/max(1e-12,norm(a));
}
static V absvec(V a){
    return {fabs(a.x),fabs(a.y),fabs(a.z)};
}
static double clamp(double a,double b,double c){
    return min(max(a,b),c);
}
struct Frame {
    V o,t,w,u;
    V world(V p) const {
        return o+t*p.x+w*p.y+u*p.z;
    }
    V local(V p) const {
        V d=p-o;
        return {dot(d,t),dot(d,w),dot(d,u)};
    }
    V dir(V p) const {
        return t*p.x+w*p.y+u*p.z;
    }
};
static Frame interp(const Frame& a,const Frame& b,double f){
    auto mix=[&](V p,V q){
        return p+(q-p)*f;
    };
    V t=unit(mix(a.t,b.t)), u=unit(cross(t,mix(a.w,b.w)));
    return {mix(a.o,b.o),t,cross(u,t),u};
}
struct Spring {
    int i,j;
    double l,alpha,lambda;
};
struct RestBend {
    int prev,cur,next;
    V local;
};
struct Settings {
    double floor,wallWidth,pegLength,capLength,radius,stem,skin,muPost,muFinger,muFloor,bend,twist,air,axial,step,iterations,hardAxis,restTwist,longRange,longBend,edgeBend,roll,capMu,roundRadius,flange,twistLong,twistFraction;
};
// Displacement impulses. Compression supplies the Coulomb bound; velocity is
// measured against the point on the moving contact surface.
static void contact(V& p,V old,V n,double penetration,V motion,double mu,double hardness=1){
    if(penetration<=0)return;
    double dn=penetration*hardness;
    V relative=p-old-motion;
    V slip=relative-n*dot(n,relative);
    p+=n*dn-slip*min(1.,mu*dn/(norm(slip)+1e-14));
}
static void box(V& p,V old,const Frame& b,const Frame& last,V size,double skin,double mu){
    V s=b.local(p);
    V d=absvec(s)-size;
    if(d.x>=skin || d.y>=skin || d.z>=skin)return;
    V pos={max(d.x,0.),max(d.y,0.),max(d.z,0.)};
    double out=norm(pos);
    V n;
    if(out>1e-10)n={copysign(pos.x/out,s.x),copysign(pos.y/out,s.y),copysign(pos.z/out,s.z)};
    else if(d.x>d.y && d.x>d.z)n={copysign(1.,s.x),0,0};
    else if(d.y>d.z)n={0,copysign(1.,s.y),0};
    else n={0,0,copysign(1.,s.z)};
    double distance=out+min(max({d.x,d.y,d.z}),0.);
    contact(p,old,b.dir(n),skin-distance,p-last.world(s),mu,.83);
}
static void cylinder(V& p,V old,const Frame& peg,double left,double right,double radius,double skin,double mu,double fillet=0){
    left+=fillet;
    right-=fillet;
    radius-=fillet;
    skin+=fillet;
    V s=peg.local(p);
    if(s.x<left-skin||s.x>right+skin||fabs(s.y)>radius+skin||fabs(s.z)>radius+skin)return;
    double r=sqrt(s.y*s.y+s.z*s.z),dr=r-radius,da=max(left-s.x,s.x-right);
    V radial=(peg.w*s.y+peg.u*s.z)/max(r,1e-12);
    V axial=peg.t*(left-s.x>s.x-right?-1.:1.);
    V n;
    double d;
    if(dr>0&&da>0){
        d=sqrt(dr*dr+da*da);
        n=(radial*dr+axial*da)/d;
    }else if(dr>da){
        n=radial;
        d=dr;
    }else{
        n=axial;
        d=da;
    }
    contact(p,old,n,skin-d,{},mu);
}

// Resolve contact at the point along a fibre closest to the capped post.
// This also supports long stretched elements whose endpoints miss a rim.
static void edgeCylinder(V& p,V& q,V oldP,V oldQ,const Frame& peg,double left,double right,double radius,double skin,double mu,double fillet){
    V a=peg.local(p),b=peg.local(q);
    double bound=radius+skin;
    if(min(a.x,b.x)>right+skin || max(a.x,b.x)<left-skin ||
       min(a.y,b.y)>bound || max(a.y,b.y)<-bound || min(a.z,b.z)>bound || max(a.z,b.z)<-bound)return;
    V delta=b-a;
    double lo=0.,hi=1.;
    auto distance=[&](double u){
        V s=a+delta*u;
        double radial=sqrt(s.y*s.y+s.z*s.z)-radius+fillet,axial=max(left+fillet-s.x,s.x-right+fillet);
        return max(radial,axial) + (radial>0 && axial>0 ? sqrt(radial*radial+axial*axial)-max(radial,axial):0.);
    };
    for(int k=0;k<6;k++){
        double v=lo+(hi-lo)/3.,w=hi-(hi-lo)/3.;
        if(distance(v)<distance(w))hi=w;
        else lo=v;
    }
    double t=(lo+hi)*.5;
    V initial=p+(q-p)*t,vertex=initial;
    cylinder(vertex,oldP+(oldQ-oldP)*t,peg,left,right,radius,skin,mu,fillet);
    V corr=(vertex-initial)/((1-t)*(1-t)+t*t);
    p+=corr*(1-t);
    q+=corr*t;
}
extern "C" void simulate(int frames,int count,const double* times,const V* initial,const Frame* jaws,int njaw,const V* sizes,const Frame* board,const Frame* pegs,const Settings* config,V* result){
    Settings c=*config;
    int N=count*3;
    std::vector<V> p(initial,initial+N),old(p),vel(N),nextVel(N);
    std::vector<Spring> springs;
    std::vector<RestBend> bends;
    std::vector<double> naturalTwist(count);
    double dt=c.step;
    auto id=[&](int i,int k){
        return ((i+count)%count)*3+k;
    };
    auto spring=[&](int i,int j,double compliance){
        springs.push_back({i,j,norm(p[i]-p[j]),compliance,0});
    };
    for(int i=0;i<count;i++){
        int a=id(i,0),b=id(i,1),d=id(i,2);
        spring(a,d,.007);
        spring(a,b,.006);
        spring(b,d,.006);
        for(int k=0;k<3;k++){
            int j=id(i,k);
            spring(j,id(i+1,k),c.axial);
            spring(j,id(i+4,k),c.axial*3.5);
            if(k<2){
                spring(j,id(i+1,k+1),.08+c.axial*1.1);
                spring(j+1,id(i+1,k),.08+c.axial*1.1);
            }
            int l=id(i-3,k),r=id(i+3,k);
            V t=unit(p[id(i+3,1)]-p[id(i-3,1)]);
            V n=unit(cross(t,p[d]-p[a]));
            V u=cross(n,t),delta=p[l]+p[r]-p[j]*2.;
            bends.push_back({l,j,r,{dot(delta,t),dot(delta,u),dot(delta,n)}});
        }
    }
    for(int i=0;i<count;i++){
        int a=id(i,0),z=id(i+1,0);
        V t=unit(p[id(i+3,1)]-p[id(i-3,1)]);
        V n=unit(cross(t,p[a+2]-p[a]));
        naturalTwist[i]=dot(p[a+2]-p[a]-p[z+2]+p[z],n);
    }
    int span=std::max(2,(int)round(c.longRange));
    struct Bend {
        int l,r,m;
        double restW,restN,angle;
    };
    std::vector<Bend> coarse;
    std::vector<double> support(count);
    for(int j=0;j<count;j++){
        int i=id(j,1),l=id(j-span,1),r=id(j+span,1);
        V t=unit(p[r]-p[l]),n=unit(cross(t,p[i+1]-p[i-1])),w=cross(n,t);
        V displacement=(p[l]+p[r])*.5-p[i];
        V al=p[l+1]-p[l-1],ar=p[r+1]-p[r-1];
        double angle=atan2(dot(t,cross(al,ar)),dot(al,ar)-dot(al,t)*dot(ar,t));
        coarse.push_back({l,r,i,dot(displacement,w),dot(displacement,n),angle});
        support[j]=p[i].z-c.floor;
    }
    std::vector<double> reach2(njaw);
    for(int j=0;j<njaw;j++){
        double reach=norm(sizes[j])+c.skin*1.8;
        reach2[j]=reach*reach;
    }
    auto floorAt=[&](V pt){
        V local=board->local(pt);
        return c.floor-((local.x<-.30 || local.x>.002 || fabs(local.y)>c.wallWidth*.5) ? .006 : 0.);
    };
    std::copy(p.begin(),p.end(),result);
    std::vector<Frame> prev(njaw),curr(njaw);
    for(int f=1;f<frames;f++){
        double interval=times[f]-times[f-1];
        if(interval<=0)interval=.1;
        int steps=max(1,(int)round(interval/c.step));
        dt=interval/steps;
        double damp=exp(-c.air*dt);
        for(int j=0;j<njaw;j++)prev[j]=jaws[(f-1)*njaw+j];
        for(int sub=1;sub<=steps;sub++){
            old=p;
            for(int i=0;i<N;i++){
                p[i]+=vel[i]*(dt*damp);
                p[i].z-=9.81*dt*dt;
            }
            for(auto& s:springs)s.lambda=0;
            for(int j=0;j<njaw;j++)curr[j]=interp(jaws[(f-1)*njaw+j],jaws[f*njaw+j],double(sub)/steps);
            for(int it=0;it<int(c.iterations);it++){
                for(int m=0;m<(int)springs.size();m++){
                    Spring& s=springs[it%2?springs.size()-1-m:m];
                    V delta=p[s.j]-p[s.i];
                    double l=norm(delta);
                    double dl=(-(l-s.l)-s.alpha*s.lambda)/(2+s.alpha);
                    s.lambda+=dl;
                    V corr=delta*(dl/max(1e-12,l));
                    p[s.j]+=corr;
                    p[s.i]-=corr;
                }
                for(int i=0;i<count;i++){
                    int a=id(i,0);
                    V t=unit(p[id(i+3,1)]-p[id(i-3,1)]),n=unit(cross(t,p[a+2]-p[a])),u=cross(n,t);
                    for(int k=0;k<3;k++){
                        auto& b=bends[a+k];
                        V delta=p[b.prev]+p[b.next]-p[b.cur]*2.;
                        V rest=t*b.local.x+u*b.local.y+n*b.local.z;
                        V error=delta-rest;
                        V impulse=(error+u*(dot(error,u)*(c.hardAxis-1)))*(c.bend/6.);
                        p[b.prev]-=impulse;
                        p[b.next]-=impulse;
                        p[b.cur]+=impulse*2.;
                    }
                    // Elastic through-width bending keeps the three sample lines on one strip.
                    V d=(p[a]+p[a+2]-p[a+1]*2.)*(.15);
                    p[a]-=d;
                    p[a+2]-=d;
                    p[a+1]+=d*2.;
                    int z=id(i+1,0);
                    V twist=(p[a+2]-p[a])-(p[z+2]-p[z]);
                    V tor=n*((dot(twist,n)-c.restTwist*naturalTwist[i])*c.twist*.25);
                    p[a+2]-=tor;
                    p[a]+=tor;
                    p[z+2]+=tor;
                    p[z]-=tor;
                }
                for(const Bend& b:coarse){
                    V chord=p[b.r]-p[b.l],across=p[b.m+1]-p[b.m-1];
                    double len=max(.001,norm(chord));
                    V t=chord/len,n=unit(cross(t,across)),w=cross(n,t);
                    double width=max(.001,dot(w,across));
                    V delta=(p[b.l]+p[b.r])*.5-p[b.m];
                    for(int direction=0;direction<2;direction++){
                        V axis=direction?w:n;
                        double rest=direction?b.restW:b.restN;
                        double strain=dot(delta,axis)-rest;
                        // The material basis co-rotates with chord and width. Include its
                        // derivatives so an internal bending force has zero net torque.
                        V moment=cross(axis,delta);
                        double twist=dot(moment,t);
                        V gradChord=(cross(moment,t)-n*(dot(t,across)*twist/width))/len;
                        V gradWidth=n*(twist/width);
                        V gl=axis*.5-gradChord,gr=axis*.5+gradChord;
                        double den=1+dot(gl,gl)+dot(gr,gr)+2*dot(gradWidth,gradWidth);
                        double stiff=c.longBend*(direction?c.edgeBend:1.);
                        double imp=-clamp(strain,-c.flange,c.flange)*stiff/(1+stiff*den);
                        p[b.l]+=gl*imp;
                        p[b.r]+=gr*imp;
                        p[b.m]-=axis*imp;
                        p[b.m+1]+=gradWidth*imp;
                        p[b.m-1]-=gradWidth*imp;
                    }
                    V al=p[b.l+1]-p[b.l-1],ar=p[b.r+1]-p[b.r-1];
                    V ll=cross(t,al),rr=cross(t,ar);
                    double l2=dot(ll,ll),r2=dot(rr,rr);
                    if(l2>2.e-6 && r2>2.e-6){
                        double angle=atan2(dot(t,cross(al,ar)),dot(al,ar)-dot(al,t)*dot(ar,t));
                        double error=remainder(angle-c.twistFraction*b.angle,6.283185307179586);
                        V gl=ll*(-1./l2),gr=rr/r2,gt=(gr*dot(t,ar)+gl*dot(t,al))*(-1./len);
                        double lambda=-clamp(error,-.7,.7)*c.twistLong/(2*(dot(gl,gl)+dot(gr,gr)+dot(gt,gt)));
                        p[b.l+1]+=gl*lambda;
                        p[b.l-1]-=gl*lambda;
                        p[b.r+1]+=gr*lambda;
                        p[b.r-1]-=gr*lambda;
                        p[b.l]-=gt*lambda;
                        p[b.r]+=gt*lambda;
                    }
                }
                for(int i=0;i<count;i++){
                    int m=id(i,1);
                    V centroid=(p[m-1]+p[m]+p[m+1])/3.,prior=(old[m-1]+old[m]+old[m+1])/3.;
                    V v=centroid;
                    contact(v,prior,{0,0,1},floorAt(centroid)+support[i]*c.roll-centroid.z,{},c.muFloor);
                    V d=v-centroid;
                    p[m-1]+=d;
                    p[m]+=d;
                    p[m+1]+=d;
                }
                for(int i=0;i<N;i++){
                    contact(p[i],old[i],{0,0,1},floorAt(p[i])+.00075-p[i].z,{},c.muFloor);
                    V s=board->local(p[i]);
                    if(s.x>-c.skin&&s.x<.035&&fabs(s.y)<c.wallWidth/2&&s.z<.24)contact(p[i],old[i],board->t*(-1),c.skin+s.x,{},c.muPost);
                    for(int j=0;j<3;j++){
                        cylinder(p[i],old[i],pegs[j],-c.pegLength,0,c.stem,c.skin,c.muPost);
                        cylinder(p[i],old[i],pegs[j],-c.pegLength,-c.pegLength+c.capLength,c.radius,c.skin,c.capMu,c.roundRadius);
                    }
                    for(int j=0;j<njaw;j++){
                        V d=p[i]-curr[j].o;
                        if(dot(d,d)<reach2[j])box(p[i],old[i],curr[j],prev[j],sizes[j],c.skin,j<7?c.muFinger:c.muFloor);
                    }
                }
                if(it%2==1)for(int i=0;i<count;i++){
                    int l=id(i,0),r=id(i+1,0);
                    V center=(p[l+1]+p[r+1])*.5;
                    if(dot(center-board->o,board->t)<-c.pegLength-.025)continue;
                    for(int j=0;j<3;j++){
                        V s=pegs[j].local(center);
                        if(fabs(s.y)>c.radius+.020 || fabs(s.z)>c.radius+.020)continue;
                        for(int k=0;k<3;k++){
                            edgeCylinder(p[l+k],p[r+k],old[l+k],old[r+k],pegs[j],-c.pegLength,0,c.stem,c.skin,c.muPost,0.);
                            edgeCylinder(p[l+k],p[r+k],old[l+k],old[r+k],pegs[j],-c.pegLength,-c.pegLength+c.capLength,c.radius,c.skin,c.capMu,c.roundRadius);
                        }
                    }
                }
            }
            for(int i=0;i<N;i++)vel[i]=(p[i]-old[i])/dt;
            // Internal viscous damping between neighbouring material points.
            for(int i=0;i<count;i++)for(int k=0;k<3;k++){
                int j=id(i,k);
                nextVel[j]=vel[j]+(vel[id(i+1,k)]+vel[id(i-1,k)]-vel[j]*2.)*.09;
            }
            vel.swap(nextVel);
            prev=curr;
        }
        std::copy(p.begin(),p.end(),result+f*N);
    }
}
