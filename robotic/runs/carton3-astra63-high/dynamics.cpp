// Rigid body with unilateral compliant contacts. Lengths in mm, time in s.
// Forces and inertias use the mass of the box as the unit of mass.
#include <cmath>
#include <algorithm>
using std::sqrt;
using std::min;
using std::max;
struct V {
    double x,y,z;
    V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
    V operator-()const{return {-x,-y,-z};}
    V operator*(double a)const{return {x*a,y*a,z*a};}
    V mul(V b)const{return {x*b.x,y*b.y,z*b.z};}
    double dot(V b)const{return x*b.x+y*b.y+z*b.z;}
    V cross(V b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    double norm2()const{return dot(*this);}
    V unit()const{return *this*(1./sqrt(norm2()));}
    V limit(double r)const{double n=norm2();return n>r*r?*this*(r/sqrt(n)):*this;}
};
struct Mat {
    V i,j,k; // columns of rotation
    V operator*(V b)const{return i*b.x+j*b.y+k*b.z;}
    V inverse(V b)const{return {i.dot(b),j.dot(b),k.dot(b)};}
    V spin(V x,V w)const{V d=w.cross(x);return x+d+w.cross(d)*.5;}
    void advance(V w){i=spin(i,w).unit();j=spin(j,w);k=i.cross(j).unit();j=k.cross(i);}
};
struct Body {V p;Mat R;};
struct Sample {V p; V w;};
struct Material {double k,c,mu,kt,damping,twist,rolling;};
struct Pad {double radius, stiffness, friction;};
// Shear displacement within the contact patch. Cap resultant friction at
// mu times the compressive load, dissipating excess shear by sliding.
struct Patch {
    V shear,angle;
    void clear(){shear=angle={};}
    void react(V n,double depth,V r,V relVel,V relSpin,V spin,const Material &m,
                double stiffness,double friction,double dt,V& F,V& T){
        double vn=n.dot(relVel);
        double fn=stiffness*max(0.,m.k*depth - m.c*vn);
        if(fn<=0){clear();return;}
        double bound=m.mu*friction*fn;
        V vt=relVel-n*vn;
        shear=shear+(vt+spin.cross(shear))*dt;
        shear=shear-n*shear.dot(n);
        double kt=stiffness*m.kt;
        shear=shear.limit(bound/kt);
        V f=n*fn-(shear*kt+vt*(stiffness*m.damping)).limit(bound);
        F=F+f;
        T=T+r.cross(f);
        // A finite soft contact patch can resist both twisting and rolling.
        if(m.twist>0.){
            angle=angle+(relSpin+spin.cross(angle))*dt;
            double twist=angle.dot(n), speed=relSpin.dot(n);
            V tilt=angle-n*twist, rollvel=relSpin-n*speed;
            double st=kt*m.twist, sr=kt*m.rolling;
            twist=std::clamp(twist,-bound/st,bound/st);
            tilt=tilt.limit(fn/sr);
            angle=tilt+n*twist;
            T=T-n*(m.twist*std::clamp(twist*st+speed*m.damping*st/m.kt,-bound,bound))
              -(tilt*sr+rollvel*(m.damping*sr/m.kt)).limit(fn)*m.rolling;
        }
    }
};
// vector from box surface to a sphere center, outward normal and distance
inline double gap(V p,V h,V& n){
    V d{fabs(p.x)-h.x,fabs(p.y)-h.y,fabs(p.z)-h.z};
    V q{copysign(max(d.x,0.),p.x),copysign(max(d.y,0.),p.y),copysign(max(d.z,0.),p.z)};
    double l=q.norm2();
    if(l>1e-12){l=sqrt(l);n=q*(1./l);return l;}
    double t=max(d.x,max(d.y,d.z));
    n=t==d.x?V{copysign(1.,p.x),0,0}:t==d.y?V{0,copysign(1.,p.y),0}:V{0,0,copysign(1.,p.z)};
    return t;
}
extern "C" void run(int frames,int steps,int count,const Body& start,const double* settings,
                    const Material* mat,const Pad* shape,const Sample* robot,Body* out,double* logs){
    V h{settings[0],settings[1],settings[2]};
    const double table=settings[3], inertia=settings[4],dt=.1/steps;
    V invI{3./((h.y*h.y+h.z*h.z)*inertia),3./((h.x*h.x+h.z*h.z)*inertia),3./((h.x*h.x+h.y*h.y)*inertia)};
    V corners[8];for(int a=0;a<8;a++)corners[a]={a&1?h.x:-h.x,a&2?h.y:-h.y,a&4?h.z:-h.z};
    Body box=start; Mat &R=box.R;
    V v={},L={}; Patch ground[8]={},bench[8]={},touch[128]={};
    for(int frame=0;frame<frames;frame++){
        out[frame]=box;
        if(frame==frames-1)break;
        V dv[128],increment[128],at[128];
        for(int i=0;i<count;i++){
            at[i]=robot[i].p;
            increment[i]=(robot[i+count].p-at[i])*(1./steps);
            dv[i]=increment[i]*(1./dt);
        }
        for(int step=0;step<steps;step++){
            // L is angular momentum in world coordinates. Apply the
            // diagonal inverse inertia tensor in the rotating body frame.
            V w=R*invI.mul(R.inverse(L));
            V F{0,0,-9810},T{};
            // The white bench and adjacent wooden bench share a support plane.
            for(int i=0;i<8;i++){
                V r=R*corners[i];V p=box.p+r;
                // Metal workbench and extrusion on the right. The top
                // and the inward-facing edge can both take impacts.
                const double edgeHeight=p.y<511 ? 152. : 117.5;
                if(p.x>-150 && p.x<1098 && p.y>467 && p.y<1250 && p.z<edgeHeight && p.z>-41){
                    double side=p.y-467, top=edgeHeight-p.z;
                    V n=side<top ? V{0,-1,0} : V{0,0,1};
                    bench[i].react(n,min(side,top),r,v+w.cross(r),w,w*.5,mat[0],1,1,dt,F,T);
                }else bench[i].clear();
                if(p.z>=table || p.x>1098 || p.x< -92 || p.y>381 || p.y< -1155){ground[i].clear();continue;}
                ground[i].react({0,0,1},table-p.z,r,v+w.cross(r),w,w*.5,mat[0],1,1,dt,F,T);
            }
            for(int i=0;i<count;i++){
                V d=(at[i]+increment[i]*step)-box.p;
                const Pad &s=shape[i];
                if(d.norm2()>170.*170.){touch[i].clear();continue;}
                V n;V local=R.inverse(d);
                if(fabs(local.x)>=h.x+s.radius || fabs(local.y)>=h.y+s.radius || fabs(local.z)>=h.z+s.radius){touch[i].clear();continue;}
                double sep=gap(local,h,n);
                if(sep>=s.radius){touch[i].clear();continue;}
                n=R*n;
                // Common contact point midway between unloaded surfaces.
                V r=d-n*((sep+s.radius)*.5);
                V wo=robot[i].w;
                V surface_speed=dv[i]+wo.cross(r-d);
                touch[i].react(-n,s.radius-sep,r,v+w.cross(r)-surface_speed,w-wo,(w+wo)*.5,mat[1],s.stiffness,s.friction,dt,F,T);
                if(logs) logs[frame*count+i]+=(s.radius-sep)/steps;
            }
            // Semi-implicit Euler. Advance the attitude with the updated
            // angular velocity and re-orthonormalize its basis.
            v=v+F*dt;L=L+T*dt;
            box.p=box.p+v*dt;
            R.advance(R*invI.mul(R.inverse(L))*dt);
        }
        robot+=count;
    }
}
