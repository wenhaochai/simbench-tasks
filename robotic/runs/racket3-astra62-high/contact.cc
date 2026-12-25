// Contact integration for the two free bodies, in SI units. MuJoCo handles
// rigid-body dynamics and the contacts with the table and surrounding objects.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

using Vec = std::array<double, 3>;
static Vec read3(const double* a) { return {a[0], a[1], a[2]}; }
static Vec add(Vec a, Vec b) { return {a[0]+b[0], a[1]+b[1], a[2]+b[2]}; }
static Vec sub(Vec a, Vec b) { return {a[0]-b[0], a[1]-b[1], a[2]-b[2]}; }
static Vec scale(Vec a, double s) { return {s*a[0], s*a[1], s*a[2]}; }
static double dot(Vec a, Vec b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
static Vec cross(Vec a, Vec b) {
    return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
}
static Vec rotate(const double* r, Vec a) {
    return {dot(read3(r),a), dot(read3(r+3),a), dot(read3(r+6),a)};
}
static Vec unrotate(const double* r, Vec a) {
    return {r[0]*a[0]+r[3]*a[1]+r[6]*a[2],
            r[1]*a[0]+r[4]*a[1]+r[7]*a[2],
            r[2]*a[0]+r[5]*a[1]+r[8]*a[2]};
}

struct Rigid { Vec pos, vel, omega; const double* mat; };
struct Pad { Vec center, half_size; const double* mat; Rigid link; };

static Rigid body(const mjModel* m, const mjData* d, int id) {
    int velocity = m->jnt_dofadr[m->body_jntadr[id]];
    const double* r = d->xmat + 9*id;
    return {read3(d->xpos + 3*id), read3(d->qvel + velocity),
            rotate(r,read3(d->qvel + velocity + 3)), r};
}

// Cundall-Strack tangential displacement, projected into the Coulomb disk.
static Vec friction(Vec slip, Vec normal, double load, double mu,
                    double stiffness, double damping, double dt, double* memory) {
    Vec shear = add(read3(memory),scale(slip,dt));
    shear = sub(shear,scale(normal,dot(shear,normal)));
    Vec force = sub(scale(shear,-stiffness),scale(slip,damping));
    double magnitude = std::sqrt(dot(force,force));
    if (magnitude > mu*load) {
        force = scale(force,mu*load/magnitude);
        shear = scale(add(force,scale(slip,damping)),-1./stiffness);
    }
    std::memcpy(memory,shear.data(),3*sizeof(double));
    return force;
}

// Apply a compliant contact to a sphere sample against a moving finger pad.
static void sphere_box(Vec center, double radius, const Rigid& obj, const Pad& pad,
                       double stiffness, double damping, double mu, double dt, const double* ball_pad,
                       double* memory, Vec& force, Vec& torque) {
    Vec p = unrotate(pad.mat,sub(center,pad.center)), outward{}, gap{};
    const double bevel = radius>.01 ? .0022 : .0045;
    const double extent = radius + bevel;
    int face = 0;
    for (int k=0; k<3; ++k) {
        gap[k] = std::abs(p[k])-(pad.half_size[k]-bevel);
        if (gap[k] > extent) {
            std::memset(memory,0,3*sizeof(double));
            return;
        }
        if (gap[k] > gap[face]) face = k;
        outward[k] = std::copysign(std::max(0.,gap[k]),p[k]);
    }
    double distance = std::sqrt(dot(outward,outward));
    if (distance >= extent) {
        std::memset(memory,0,3*sizeof(double));
        return;
    }
    if (distance > 1.e-10) {
        outward = scale(outward,1./distance);
    } else {
        outward = {0,0,0};
        outward[face] = std::copysign(1.,p[face]);
        distance = gap[face];
    }
    Vec normal = rotate(pad.mat,outward);
    Vec contact = sub(center,scale(normal,radius)), arm = sub(contact,obj.pos);
    Vec relative = sub(add(obj.vel,cross(obj.omega,arm)),
                       add(pad.link.vel,cross(pad.link.omega,sub(contact,pad.link.pos))));
    double vn = dot(relative,normal);
    double load = std::max(0.,stiffness*(extent-distance)-damping*vn);
    Vec slip = sub(relative,scale(normal,vn));
    Vec f = add(scale(normal,load), friction(slip,normal,load,mu,.65*stiffness,.55*damping,dt,memory));
    force = add(force,f);
    torque = add(torque,cross(arm,f));
    // A patch with finite area also resists rolling and torsional slip.
    Vec spin = sub(obj.omega,pad.link.omega);
    if (radius>.01) {
        double twist=dot(spin,normal);
        Vec rolling=sub(spin,scale(normal,twist));
        double ct=std::min(.00012,ball_pad[1]*mu*load/std::max(2.,std::abs(twist)));
        double cr=std::min(.00012,ball_pad[0]*mu*load/std::max(2.,std::sqrt(dot(rolling,rolling))));
        torque=sub(torque,add(scale(rolling,cr),scale(normal,ct*twist)));
    } else {
        double resistance=std::min(.00012,.0005*mu*load/std::max(2.,std::sqrt(dot(spin,spin))));
        torque=sub(torque,scale(spin,resistance));
    }
}

// The ball and racket receive equal and opposite forces at their contact.
static void ball_patch(const Rigid& ball, const Rigid& rack, double radius,
                       Vec normal, double depth, double k, double c, double rolling, double torsion,
                       double dt, double* memory, const double* roll_model, Vec& force, Vec& ball_torque, Vec& rack_torque) {
    if (depth <= 0) {
        std::memset(memory,0,6*sizeof(double));
        return;
    }
    Vec arm = scale(normal,-radius), rack_arm = sub(add(ball.pos,arm),rack.pos);
    Vec relative = sub(add(ball.vel,cross(ball.omega,arm)),add(rack.vel,cross(rack.omega,rack_arm)));
    double vn = dot(relative,normal), load = std::max(0.,depth*k-vn*c);
    Vec slip = sub(relative,scale(normal,vn));
    Vec f = add(scale(normal,load),friction(slip,normal,load,.8,.65*k,.12,dt,memory));
    Vec spin = sub(ball.omega,rack.omega);
    double twist = dot(spin,normal);
    spin = sub(spin,scale(normal,twist));
    // A finite foam contact can support a moment before rolling begins.
    // Its elastic rotation is limited by the normal load, with a lower
    // kinetic resistance once the contact patch is rolling at speed.
    double speed2 = dot(spin,spin);
    double mu = rolling*(roll_model[0]+(1.-roll_model[0])*std::exp(-speed2/(roll_model[1]*roll_model[1])));
    double kt = std::max(1.e-8,rolling*load/roll_model[2]);
    Vec drag = friction(spin,normal,load,mu,kt,.06*std::sqrt(kt*1.e-6),dt,memory+3);
    drag = add(drag,scale(normal,-torsion*load*twist/std::max(2.,std::abs(twist))));
    force = add(force,f);
    ball_torque = add(ball_torque,add(cross(arm,f),drag));
    rack_torque = sub(rack_torque,add(cross(rack_arm,f),drag));
}

// The string bed is a shallow compliant paraboloid inside a harder toroidal lip.
static void net_contact(const Rigid& ball, const Rigid& rack, double radius, double head,
                        const double* mat, double dt, double* memory,
                        Vec& force, Vec& ball_torque, Vec& rack_torque) {
    Vec q = unrotate(rack.mat,sub(ball.pos,rack.pos));
    double rho = std::hypot(q[0],q[1]), ring = head*1.064-.0045;
    if (rho > head+radius+.010 || std::abs(q[2]) > radius+.017) {
        std::memset(memory,0,12*sizeof(double));
        return;
    }
    double rc = std::min(rho,ring), cosine = q[0]/std::max(1.e-12,rho), sine = q[1]/std::max(1.e-12,rho);
    // Distance to the molded upper face and lower lip of the annulus in
    // radial section. Each edge is revolved about the racket's normal.
    constexpr double section[][2] = {{.0097,-.0013},{.0093,.0002},{.0084,.0017},
        {.0068,.0033},{.0046,.0046},{.0021,.0053},{-.0002,.00545},{-.0024,.0050},
        {-.0040,.0041},{-.0055,.0028},{-.0068,.0011},{-.0077,-.0011},{-.0074,-.0032},
        {-.0061,-.0046},{-.0042,-.0050},{.0052,-.0051},{.0081,-.0047},{.0093,-.0036},
        {.00985,-.0025},{.0097,-.0013}};
    double r = rho-head, best = 1.e4, dr = 0., dz = 0.;
    bool internal = true;
    for (int j=0;j<19;++j) {
        const double* a=section[j]; const double* b=section[j+1];
        double x=b[0]-a[0], z=b[1]-a[1], u=r-a[0], v=q[2]-a[1];
        internal &= x*v-z*u>=0.;
        double t=std::clamp((x*u+z*v)/(x*x+z*z),0.,1.);
        double dx=u-x*t, dy=v-z*t, dd=dx*dx+dy*dy;
        if (dd<best) {best=dd;dr=dx;dz=dy;}
    }
    double distance=std::sqrt(std::max(best,1.e-16));
    double sign=internal ? -1. : 1.;
    Vec normal=rotate(rack.mat,scale({cosine*dr,sine*dr,dz},sign/distance));
    ball_patch(ball,rack,radius,normal,radius-sign*distance,mat[2],mat[3],mat[5],mat[6],dt,
               memory,mat+10,force,ball_torque,rack_torque);
    if (rho <= ring) {
        double h = -.0015-mat[0]*(1-rc*rc/(ring*ring)), slope = 2*rc*mat[0]/(ring*ring);
        // A sphere settles slightly into each round hole in the molded sheet.
        // The sphere-edge envelope gives the local support height and gradient.
        constexpr double gx1=256.5925, gy1=-99.4102, gx2=16.0605, gy2=273.9357;
        double u = gx1*q[0]+gy1*q[1]+.022, v = gx2*q[0]+gy2*q[1]-.180;
        u -= std::round(u);
        v -= std::round(v);
        double ru = std::abs(u), rv = std::abs(v);
        double edge = std::cbrt(ru*ru*ru+rv*rv*rv+.000008);
        constexpr double period=.00364;
        double inset = std::max(0.,.355-edge)*period;
        h -= mat[7]*inset*inset/(2.*radius);
        double gradient = mat[7]*inset*period/(radius*edge*edge);
        double hx = gradient*(gx1*u*ru+gx2*v*rv), hy = gradient*(gy1*u*ru+gy2*v*rv);
        Vec normal = {-cosine*slope-hx,-sine*slope-hy,1.};
        double length = std::sqrt(dot(normal,normal));
        normal = scale(normal,std::copysign(1./length,q[2]-h));
        double depth = radius+.0005-std::abs(q[2]-h)/length;
        ball_patch(ball,rack,radius,rotate(rack.mat,normal),depth,mat[1],mat[3],mat[4],mat[6],dt,
                   memory+6,mat+10,force,ball_torque,rack_torque);
    } else {
        std::memset(memory+6,0,6*sizeof(double));
    }
}

extern "C" void advance_curve(mjModel* m, mjData* d, int steps, double dt, const double* poses,
                        const double* velocities, const int* ids, int nleft, int nright,
                        double radius, double head, const double* material, double* memory) {
    const int nlinks = m->njnt-2;
    std::vector<Pad> pads(nleft+nright);
    m->opt.timestep = dt;
    std::vector<Vec> shaft;
    // Surface quadrature for the slightly flared, rounded rectangular handle.
    const double sample_radius = .0035;
    for (int i=0; i<13; ++i) {
        for (int j=0; j<12; ++j) {
            double angle = j*6.283185307179586/12, cy = std::cos(angle), sz = std::sin(angle);
            double flare = i==12 ? 1.08 : (i==0 ? .91 : 1.);
            double y = std::copysign(std::pow(std::abs(cy),.75),cy)*(.0128*flare-sample_radius);
            double z = std::copysign(std::pow(std::abs(sz),.75),sz)*(.0105*flare-sample_radius);
            shaft.push_back({-.1815+(i-6)*(.038/6),y,.0015+z});
        }
    }
    for (int step=0; step<steps; ++step) {
        // The first two free joints are the objects. Only subsequent joints
        // receive the prescribed robot kinematics at the substep boundary.
        std::memcpy(d->qpos+14,poses+step*nlinks*7,nlinks*7*sizeof(double));
        std::memcpy(d->qvel+12,velocities+step*nlinks*6,nlinks*6*sizeof(double));
        mj_kinematics(m,d);
        for (int j=0; j<nleft+nright; ++j) {
            int g = ids[j];
            pads[j] = {read3(d->geom_xpos+3*g),read3(m->geom_size+3*g),d->geom_xmat+9*g,
                       body(m,d,m->geom_bodyid[g])};
        }
        Rigid ball = body(m,d,1), rack = body(m,d,2);
        Vec ball_force{}, ball_torque{}, rack_torque{};
        net_contact(ball,rack,radius,head,material+6,dt,memory,ball_force,ball_torque,rack_torque);
        Vec rack_force = scale(ball_force,-1.);
        for (int j=0; j<nright; ++j) {
            sphere_box(ball.pos,radius,ball,pads[nleft+j],material[3],material[4],material[5],dt,material+14,
                       memory+12+3*j,ball_force,ball_torque);
        }
        for (size_t i=0; i<shaft.size(); ++i) {
            Vec p = add(rack.pos,rotate(rack.mat,shaft[i]));
            for (int j=0; j<nleft; ++j) {
                sphere_box(p,sample_radius,rack,pads[j],material[0],material[1],material[2],dt,material+14,
                           memory+12+3*(nright+i*nleft+j),rack_force,rack_torque);
            }
        }
        // Translation DOFs are in world coordinates. Free-joint rotational
        // DOFs use the body's local coordinates.
        ball_torque = unrotate(ball.mat,ball_torque);
        rack_torque = unrotate(rack.mat,rack_torque);
        std::memcpy(d->qfrc_applied,ball_force.data(),3*sizeof(double));
        std::memcpy(d->qfrc_applied+3,ball_torque.data(),3*sizeof(double));
        std::memcpy(d->qfrc_applied+6,rack_force.data(),3*sizeof(double));
        std::memcpy(d->qfrc_applied+9,rack_torque.data(),3*sizeof(double));
        mj_step(m,d);
    }
}
