// Rigid body simulation in SI units. All free-body forces come from gravity
// and compliant, unilateral, frictional contacts.
#include <cmath>
#include <algorithm>
using std::min; using std::max;
struct V {
    double x,y,z;
    V operator+(V b) const{return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b) const{return {x-b.x,y-b.y,z-b.z};}
    V operator*(double a) const{return {x*a,y*a,z*a};}
    V times(V b) const{return {x*b.x,y*b.y,z*b.z};}
    V cross(V b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    double dot(V b)const{return x*b.x+y*b.y+z*b.z;}
    double norm2()const{return dot(*this);}
};
struct Q {
    double w; V u;
    Q operator*(Q b) const{return {w*b.w-u.dot(b.u),b.u*w+u*b.w+u.cross(b.u)};}
    void update(V omega,double dt){
        Q dq=Q{1,omega*(dt*.5)} * (*this);
        double a=1/sqrt(dq.w*dq.w+dq.u.norm2());w=dq.w*a;u=dq.u*a;
    }
    V fwd(V v)const{return v+u.cross(u.cross(v)+v*w)*2;}
    V inv(V v)const{return v+u.cross(u.cross(v)-v*w)*2;}
};
// Frictional displacement is stored only while a contact is active.
struct Contact {
    V xi;           // shear spring displacement in world space
    V deflect;      // normal displacement in body space
    double indentation;
    V force(V n, double pen, V rel, double k, double damp, double mu,
            double tk, double td, double dt, V axis={}, double ratio=1,
            double yield=1e9, double eta=0, double compliance=0,
            double recovery=1, double kinetic=1){
        double vn=n.dot(rel);
        // Foam crushing plateau; linear at small strains.
        if(compliance>0){
            // Delayed recovery after indentation beyond the elastic regime.
            // As the contact slides it encounters fresh material.
            double rate=1/recovery+(rel-n*vn).norm2()*150;
            indentation=max(compliance*max(0.,pen-yield/k),indentation*max(0.,1-rate*dt));
            pen=max(0.,pen-indentation);
        }
        double elastic=k*pen;
        if(elastic>yield)elastic=yield+.05*(elastic-yield);
        if(eta>0) damp+=eta*min(elastic,40.);
        double normal=max(0.,elastic-damp*vn*min(1.,pen*2000));
        V vt=rel-n*vn;
        xi=xi-n*xi.dot(n)+vt*dt;
        V friction=xi*(-tk)-vt*td;
        double bound=normal*mu*(kinetic+(1-kinetic)/(1+vt.norm2()*625));
        // Orthotropic friction ellipse in tangent plane
        V line=n.cross(axis);
        double l2=line.norm2();
        double m2=friction.norm2();
        if (l2>1.e-8) {
            line=line*(1/sqrt(l2)); V across=line.cross(n);
            double fy=across.dot(friction);
            friction=friction+across*(fy*(ratio*ratio-1));
            m2=friction.dot(line)*friction.dot(line)+fy*fy*ratio*ratio;
        }
        if(m2>bound*bound){
            friction=friction*(bound/sqrt(m2));
            xi=friction*(-1/tk);
            if(l2>1.e-8) {
                V across=line.cross(n);
                xi=xi+across*(xi.dot(across)*(1/(ratio*ratio)-1));
            }
        }
        return n*normal+friction;
    }
};
struct Sphere {V pos; double radius,weight;};
struct Pose {V pos; Q rot;};
struct Body{
    V pos,v,L,invi; Q rot;
    V omega,F,tau;
    void begin(){omega=rot.fwd(rot.inv(L).times(invi)); F={0,0,-9.81};tau={};}
    void apply(V f,V r){F=F+f;tau=tau+r.cross(f);}
    // Semi-implicit Euler. L is angular momentum in world coordinates.
    void step(double dt) {
        v = v + F*dt;
        L = L + tau*dt;
        pos = pos + v*dt;
        rot.update(rot.fwd(rot.inv(L).times(invi)), dt);
    }
};
// signed distance and outward normal to a block
inline double dist(V p,V h,V &n,double smooth=0){
    V d={fabs(p.x)-h.x,fabs(p.y)-h.y,fabs(p.z)-h.z};
    if(smooth>0 && d.x<smooth && d.y<smooth && d.z<smooth){
        // Quadratic smooth maximum near a block edge.
        double m=max(d.x,max(d.y,d.z));
        V v={max(0.,1+(d.x-m)/smooth),max(0.,1+(d.y-m)/smooth),max(0.,1+(d.z-m)/smooth)};
        double r=1./sqrt(v.norm2());
        n={copysign(v.x*r,p.x),copysign(v.y*r,p.y),copysign(v.z*r,p.z)};
        return m+smooth*(1/r-1)*.7;
    }
    V t={max(0.,d.x),max(0.,d.y),max(0.,d.z)};
    if(t.norm2()>1.e-18){double r=sqrt(t.norm2());n={copysign(t.x/r,p.x),copysign(t.y/r,p.y),copysign(t.z/r,p.z)};return r;}
    if(d.z>=max(d.x,d.y)){n={0,0,copysign(1.,p.z)};return d.z;}
    if(d.x>=d.y){n={copysign(1.,p.x),0,0};return d.x;}
    n={0,copysign(1.,p.y),0};return d.y;
}
// Packed in the same order as MATERIAL in dynamics.py.
struct Material {
    double k, damping, friction, tableFriction;
    double shearRatio, shearDamping;
    double offset, inertia, step, tableK, tableDamping;
    double deflection, anisotropy, rightFriction;
    double yield, rounding, maxShearDepth;
    double viscousSlope, compression, recovery, kinetic;
};
static_assert(sizeof(Material) == 21 * sizeof(double));

extern "C" void run(int frames, int count, const double *time, const Sphere *hand,
                    const Material &mat, const V *size, const double *start, Pose *output) {
    V h = *size * .5;
    V cm = {0, 0, mat.offset};
    V square = h.times(h);
    V invi = V{3/(square.y+square.z), 3/(square.x+square.z), 3/(square.x+square.y)} * (1/mat.inertia);
    Body b = {{start[0], start[1], h.z+cm.z}, {}, {}, invi, {cos(.5*start[2]), {0,0,sin(.5*start[2])}}};
    Contact surface[8] = {}, arm[64] = {};
    for(int f=0; f<frames; f++) {
        // Integrate the centre of mass but return the geometric centre.
        output[f] = {b.pos-b.rot.fwd(cm), b.rot};
        if(f+1==frames) break;
        double delta = time[f+1] - time[f];
        int steps = max(1, int(ceil(delta/mat.step-1e-7)));
        double dt = delta/steps;
        const Sphere *a = hand+f*count, *c = a+count;
        V v0[64], v1[64];
        for(int j=0; j<count; j++) {
            // Endpoint tangents for Hermite interpolation of the robot.
            v0[j] = f ? (c[j].pos-a[j-count].pos)*(1/(time[f+1]-time[f-1]))
                      : (c[j].pos-a[j].pos)*(1/delta);
            v1[j] = f+2<frames ? (c[j+count].pos-a[j].pos)*(1/(time[f+2]-time[f]))
                               : (c[j].pos-a[j].pos)*(1/delta);
        }
        for(int sub=0; sub<steps; sub++) {
            b.begin();
            // Eight vertex contacts against a horizontal worktop.
            for(int j=0; j<8; j++) {
                V r = b.rot.fwd(V{j&1?h.x:-h.x, j&2?h.y:-h.y, j&4?h.z:-h.z}-cm);
                double pen = -r.z-b.pos.z;
                if(pen<=0 || fabs(b.pos.x+r.x-.008)>.58 || fabs(b.pos.y+r.y)>.367) {
                    surface[j] = {};
                    continue;
                }
                V rel = b.v + b.omega.cross(r);
                V force = surface[j].force({0,0,1}, pen, rel, mat.tableK, mat.tableDamping,
                            mat.tableFriction, mat.tableK*.4, mat.tableDamping*.45, dt);
                b.apply(force, r);
            }
            double t = (double)sub/steps, t2 = t*t;
            for(int j=0; j<count; j++) {
                V diff = c[j].pos-a[j].pos;
                V x = a[j].pos + diff*(t2*(3-2*t))
                    + v0[j]*(delta*t*(1-t)*(1-t)) - v1[j]*(delta*t2*(1-t));
                V p = b.rot.inv(x-b.pos)+cm;
                double radius = a[j].radius;
                if(fabs(p.x)>h.x+radius || fabs(p.y)>h.y+radius || fabs(p.z)>h.z+radius) {
                    arm[j] = {};
                    continue;
                }
                // Offset the distance query by part of the previous indentation
                // so the surface normal stays continuous near a crushed edge.
                V nn;
                V query = p + arm[j].deflect*mat.deflection;
                double sd = dist(query, h, nn, mat.rounding);
                double pen = radius-sd+nn.dot(query-p);
                if(pen<=0) {
                    arm[j] = {};
                    continue;
                }
                arm[j].deflect = nn*pen;
                V n = b.rot.fwd(nn)*(-1);
                V r = x-b.pos+n*(radius-pen*.65);
                V vel = diff*(6*t*(1-t)/delta) + v0[j]*(1-4*t+3*t2) + v1[j]*(3*t2-2*t);
                V rel = b.v + b.omega.cross(r) - vel;
                // Deeper crushing reduces the available friction coefficient.
                double mu = mat.friction * (j>=count/2 ? mat.rightFriction : 1)
                          * min(1., mat.maxShearDepth/max(pen,1.e-9));
                V force = arm[j].force(n, pen, rel, mat.k, mat.damping, mu,
                           mat.k*mat.shearRatio, mat.shearDamping, dt,
                           b.rot.fwd({0,1,0}), mat.anisotropy, mat.yield,
                           mat.viscousSlope, mat.compression, mat.recovery, mat.kinetic);
                b.apply(force*a[j].weight, r);
            }
            b.step(dt);
        }
    }
}
