#include <algorithm>
#include <cmath>

// All distances are metres. The equations are divided by the mass of the T.
struct Vec {
    double x, y;
};
static Vec operator+(Vec a, Vec b) { return {a.x+b.x, a.y+b.y}; }
static Vec operator-(Vec a, Vec b) { return {a.x-b.x, a.y-b.y}; }
static Vec operator*(double k, Vec a) { return {k*a.x, k*a.y}; }
static double dot(Vec a, Vec b) { return a.x*b.x + a.y*b.y; }
static double cross(Vec a, Vec b) { return a.x*b.y - a.y*b.x; }
static Vec rotate(Vec a, double c, double s) { return {c*a.x-s*a.y, s*a.x+c*a.y}; }

struct Model {
    double length, width, barDepth, stemWidth, radius;
    Vec pads[9], centers[3], com;
    double restingLoad[3], gravityFriction, inertia, muSide, muDifference;
    double bodyAnisotropy, tableDiagonal, tableCross;
    Vec downhill;

    Model(const double* d, const double* p) :
        length(d[0]), width(d[1]), barDepth(d[2]), stemWidth(d[3]), radius(p[0]),
        com{0,0}, gravityFriction(p[8]), inertia(p[9]*p[9]), muSide(p[10]),
        muDifference(p[22]), bodyAnisotropy(p[11]), tableDiagonal(p[20]),
        tableCross(p[21]), downhill{p[18],p[19]} {
        for (int region=0; region<3; ++region) {
            Vec center=region==0 ? Vec{p[1],p[2]} : Vec{p[3],(region==1?-1:1)*p[4]};
            restingLoad[region]=region==0 ? p[5] : (1-p[5])*(region==1?p[6]:1-p[6]);
            centers[region]={0,0};
            for (int k=0; k<3; ++k) {
                double a=2.09439510239*k;
                Vec node=center+p[7]*Vec{cos(a),sin(a)};
                node.x=std::clamp(node.x,0.,region==0?length:barDepth);
                double halfWidth=.5*(region==0?stemWidth:width);
                node.y=std::clamp(node.y,-halfWidth,halfWidth);
                pads[3*region+k]=node;
                centers[region]=centers[region]+(1./3)*node;
            }
            com=com+restingLoad[region]*centers[region];
        }
        for (Vec& pad : pads) pad=pad-com;
    }
};

struct Contact {
    Vec normal, tangent;
    double overlap, normalArm, tangentArm, normalImpulse, tangentImpulse;
};

static int findContacts(const Model& m, Vec tip, Contact* contacts) {
    int count=0;
    const double fillet=.0015;
    for (int part=0; part<2; ++part) {
        // Signed distance to a rounded rectangle, and outward point on its surface.
        double left=(part?m.barDepth:0)+fillet, right=(part?m.length:m.barDepth)-fillet;
        double halfWidth=.5*(part?m.stemWidth:m.width)-fillet;
        Vec nearest={std::clamp(tip.x,left,right), std::clamp(tip.y,-halfWidth,halfWidth)};
        Vec normal=nearest-tip;
        double distance=std::hypot(normal.x,normal.y);
        if (distance>=m.radius+fillet+.001) continue;
        if (distance<1.e-10) {
            double gaps[]={tip.x-left,right-tip.x,tip.y+halfWidth,halfWidth-tip.y};
            Vec directions[]={{1,0},{-1,0},{0,1},{0,-1}};
            int side=std::min_element(gaps,gaps+4)-gaps;
            normal=directions[side];
            distance=-gaps[side];
            nearest=tip+distance*normal;
        } else {
            normal=(1/distance)*normal;
        }
        Vec tangent={-normal.y,normal.x};
        Vec lever=nearest-fillet*normal-m.com;
        contacts[count++]={normal,tangent,m.radius+fillet-distance,
                           cross(lever,normal),cross(lever,tangent),0,0};
    }
    return count;
}

struct Motion { Vec linear; double angular; };

static Motion step(const Model& m, Motion initial, Vec push, double c, double s,
                   double dt, Contact* contacts, int count) {
    // The unknown is velocity times dt. All impulses in this solve are also
    // multiplied by dt, so that contact gaps and these increments have like units.
    bool pressing=false;
    for (int k=0;k<count;++k) pressing |= contacts[k].overlap>0;
    if (!pressing && dot(initial.linear,initial.linear)<=dt*dt*.000002 &&
        std::abs(initial.angular)<=dt*.014) return {{0,0},0};
    Motion q=initial;
    initial.linear=initial.linear+dt*dt*rotate(m.downhill,c,-s);
    double xx=m.bodyAnisotropy+m.tableDiagonal*(c*c-s*s)+2*m.tableCross*c*s;
    double yy=1+m.tableDiagonal*(s*s-c*c)-2*m.tableCross*c*s;
    double xy=m.tableCross*(c*c-s*s)-2*m.tableDiagonal*c*s;
    double load[3]={m.restingLoad[0],m.restingLoad[1],m.restingLoad[2]};

    for (int iteration=0; iteration<7; ++iteration) {
        // Backward Euler. Lag only the speed denominator in Coulomb traction.
        // Each pad contributes a force and its moment about the mass center.
        double ax=1, ay=1, axy=0, bx=0, by=0, rr=m.inertia;
        Vec drag={0,0};
        for (int k=0;k<9;++k) {
            Vec r=m.pads[k];
            double vx=q.linear.x-q.angular*r.y, vy=q.linear.y+q.angular*r.x;
            double speed=sqrt(xx*vx*vx+yy*vy*vy+2*xy*vx*vy+dt*dt*.000004);
            double weight=dt*dt*m.gravityFriction*load[k/3]/(3*speed);
            drag=drag+weight*Vec{xx*vx+xy*vy,xy*vx+yy*vy};
            ax+=weight*xx;
            ay+=weight*yy;
            axy+=weight*xy;
            bx+=weight*(xy*r.x-xx*r.y);
            by+=weight*(yy*r.x-xy*r.y);
            rr+=weight*(xx*r.y*r.y+yy*r.x*r.x-2*xy*r.x*r.y);
        }
        // The elevated push and table traction exert an overturning moment.
        // Rebalance the vertical support reactions over the support triangle.
        Vec offset=(.015/(9.81*dt*dt))*drag;
        Vec e0=m.centers[0]-m.centers[2],e1=m.centers[1]-m.centers[2];
        double dw0=cross(offset,e1)/cross(e0,e1);
        double dw1=cross(e0,offset)/cross(e0,e1);
        load[0]=std::max(.01,m.restingLoad[0]+dw0);
        load[1]=std::max(.01,m.restingLoad[1]+dw1);
        load[2]=std::max(.01,m.restingLoad[2]-dw0-dw1);
        double normalSum=load[0]+load[1]+load[2];
        for (double& w : load) w/=normalSum;

        // Invert the symmetric 3x3 inertia and traction matrix by blocks.
        double det=ax*ay-axy*axy, sx=ay/det, sy=ax/det, sxy=-axy/det;
        double rx=-bx*sx-by*sxy, ry=-by*sy-bx*sxy, rot=1/(rr+bx*rx+by*ry);
        auto mobility=[&](Vec a,Vec b,double ar,double br) {
            return a.x*b.x*sx+a.y*b.y*sy+(a.x*b.y+a.y*b.x)*sxy+
                   (ar+rx*a.x+ry*a.y)*(br+rx*b.x+ry*b.y)*rot;
        };
        q.angular=rot*(initial.angular*m.inertia+rx*initial.linear.x+ry*initial.linear.y);
        q.linear={initial.linear.x*sx+initial.linear.y*sxy+rx*q.angular,
                  initial.linear.y*sy+initial.linear.x*sxy+ry*q.angular};
        for (int k=0;k<count;++k) contacts[k].normalImpulse=contacts[k].tangentImpulse=0;
        for (int sweep=0;sweep<(count==2?12:1);++sweep) {
            for (int k=0;k<count;++k) {
                Contact& h=contacts[k];
                Vec n=h.normal,t=h.tangent;
                double rn=h.normalArm,rt=h.tangentArm;
                double mu=m.muSide+m.muDifference*n.x*n.x;
                double kn=mobility(n,n,rn,rn), kt=mobility(t,t,rt,rt), knt=mobility(n,t,rn,rt);
                double gn=h.overlap-dot(n,q.linear)-rn*q.angular+kn*h.normalImpulse+knt*h.tangentImpulse;
                double gt=dot(t,push-q.linear)-rt*q.angular+knt*h.normalImpulse+kt*h.tangentImpulse;
                double fn=0,ft=0;
                if (gn>0) {
                    // Trial sticking impulse. During slip, solve the normal
                    // constraint on the appropriate edge of the friction cone.
                    fn=(gn*kt-gt*knt)/(kn*kt-knt*knt);
                    ft=(gt*kn-gn*knt)/(kn*kt-knt*knt);
                    if (std::abs(ft)>mu*fn) {
                        double slope=gt*kn>gn*knt?mu:-mu;
                        fn=gn/(kn+slope*knt);
                        ft=slope*fn;
                    }
                }
                double dn=fn-h.normalImpulse,df=ft-h.tangentImpulse;
                h.normalImpulse=fn;
                h.tangentImpulse=ft;
                Vec force=dn*n+df*t;
                double da=rot*(dn*rn+df*rt+rx*force.x+ry*force.y);
                q.linear=q.linear+Vec{sx*force.x+sxy*force.y+rx*da,
                                      sy*force.y+sxy*force.x+ry*da};
                q.angular+=da;
            }
        }
    }
    return q;
}

// Shape-preserving cubic interpolation of the kinematic stick trajectory.
static double slope(double a,double b,double left,double right) {
    if (a*b<=0) return 0.;
    double w1=2*right+left,w2=right+2*left;
    return (w1+w2)/(w1/a+w2/b);
}
extern "C" void simulate(int frames,const double* tip,const double* time,const double* dims,
                         const double* parameters,int resolution,double* poses) {
    Model model(dims,parameters);
    double angle=poses[2],c=cos(angle),s=sin(angle);
    Vec pos=Vec{poses[0],poses[1]}+rotate(model.com,c,s);
    Motion velocity={{0,0},0};
    for (int i=1;i<frames;++i) {
        double interval=time[i]-time[i-1];
        if (interval<=0) interval=.1;
        Vec start={tip[2*i-2],tip[2*i-1]},end={tip[2*i],tip[2*i+1]};
        Vec displacement=end-start;
        int steps=std::max({resolution,int(ceil(std::hypot(displacement.x,displacement.y)/.001)),
                            int(ceil(10*resolution*interval-1.e-9))});
        double dt=interval/steps;
        Vec older=i>1?Vec{tip[2*i-4],tip[2*i-3]}:2*start-end;
        Vec later=i+1<frames?Vec{tip[2*i+2],tip[2*i+3]}:2*end-start;
        double before=i>1?std::max(1.e-8,time[i-1]-time[i-2]):interval;
        double after=i+1<frames?std::max(1.e-8,time[i+1]-time[i]):interval;
        Vec v0=(1/before)*(start-older),v1=(1/interval)*displacement,v2=(1/after)*(later-end);
        Vec m0=interval*Vec{slope(v0.x,v1.x,before,interval),slope(v0.y,v1.y,before,interval)};
        Vec m1=interval*Vec{slope(v1.x,v2.x,interval,after),slope(v1.y,v2.y,interval,after)};
        Vec previous=start;
        for (int j=0;j<steps;++j) {
            double t=(j+1.)/steps;
            Vec here=start+(t*t*(3-2*t))*displacement+(t*(1-t)*(1-t))*m0+(t*t*(t-1))*m1;
            Vec push=rotate(here-previous,c,-s);
            previous=here;
            Contact contacts[2];
            int count=findContacts(model,rotate(here-pos,c,-s)+model.com,contacts);
            Motion increment=step(model,{dt*rotate(velocity.linear,c,-s),dt*velocity.angular},
                                  push,c,s,dt,contacts,count);
            Vec world=rotate(increment.linear,c,s);
            pos=pos+world;
            angle+=increment.angular;
            c=cos(angle);s=sin(angle);
            velocity={(1/dt)*world,increment.angular/dt};
        }
        Vec origin=pos-rotate(model.com,c,s);
        poses[3*i]=origin.x;
        poses[3*i+1]=origin.y;
        poses[3*i+2]=angle;
    }
}
