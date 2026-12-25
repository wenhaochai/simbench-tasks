#include <math.h>
#include <string.h>
#include <mujoco/mujoco.h>

/* Cartesian forces, torques and contact deformations use SI units. */
typedef void (*Step)(const mjModel *, mjData *);
enum {
    FLOOR_Z, EDGE_RADIUS, TABLE_K, TABLE_DAMPING, SLIDING_FRICTION,
    PAD_OFFSET, PAD_CENTER, PAD_WIDTH, PAD_K, PAD_DAMPING, PAD_FRICTION,
    TAPER, STATIC_FRICTION, TRANSITION_SPEED,
    BLACK_FRICTION, BLACK_STATIC
};
enum { FLOOR_POINTS = 8, PAD_POINTS = 42 };

static void cross(const double a[3], const double b[3], double out[3]) {
    out[0] = a[1]*b[2] - a[2]*b[1];
    out[1] = a[2]*b[0] - a[0]*b[2];
    out[2] = a[0]*b[1] - a[1]*b[0];
}

static void rotate(const double q[4], const double v[3], double out[3]) {
    double t[3], s[3];
    cross(q+1, v, t);
    cross(q+1, t, s);
    for (int k = 0; k < 3; ++k) out[k] = v[k] + 2*(q[0]*t[k] + s[k]);
}

/* The contact points rotate with the block. Each keeps an elastic tangential
   displacement until separation. Slip returns the traction to the friction cone. */
static void table_contact(const double *pose, const double *velocity, double side,
                          const double *m, double dt, double slip[FLOOR_POINTS][2],
                          double wrench[6]) {
    const double radius = m[EDGE_RADIUS], kn = m[TABLE_K], kt = kn*.36;
    const double damping = m[TABLE_DAMPING], mu = m[SLIDING_FRICTION];
    double omega[3];
    rotate(pose+3, velocity+3, omega);
    memset(wrench, 0, 6*sizeof(double));
    for (int i = 0; i < FLOOR_POINTS; ++i) {
        double local[3], offset[3], speed[3], force[3], torque[3];
        double weight = 1;
        for (int k = 0; k < 3; ++k) local[k] = ((i>>k)&1 ? 1 : -1)*(side/2-radius);
        rotate(pose+3, local, offset);
        offset[2] -= radius;
        double depth = m[FLOOR_Z] - (pose[2]+offset[2]);
        if (depth <= 0) {
            slip[i][0] = slip[i][1] = 0;
            continue;
        }
        cross(omega, offset, speed);
        for (int k = 0; k < 3; ++k) speed[k] += velocity[k];
        force[2] = weight*fmax(0,kn*depth-damping*speed[2]);
        for (int k = 0; k < 2; ++k) {
            slip[i][k] += dt*speed[k];
            force[k] = weight*(-kt*slip[i][k]-.45*damping*speed[k]);
        }
        double v2 = speed[0]*speed[0] + speed[1]*speed[1];
        double v0 = m[TRANSITION_SPEED];
        double fraction = 1/(1+v2*v2/(v0*v0*v0*v0));
        double limit = (mu+(m[STATIC_FRICTION]-mu)*fraction)*force[2];
        double tangential = hypot(force[0],force[1]);
        if (tangential > limit && tangential > 0) {
            for (int k = 0; k < 2; ++k) {
                force[k] *= limit/tangential;
                slip[i][k] = -(force[k]/weight+.45*damping*speed[k])/kt;
            }
        }
        cross(offset,force,torque);
        for (int k = 0; k < 3; ++k) {
            wrench[k] += force[k];
            wrench[3+k] += torque[k];
        }
    }
}

static void pad_contact(const double *cube, const double *cube_velocity,
                        const double *drives, const double *drive_velocities,
                        double side, const double *m, double dt,
                        double shear[2][PAD_POINTS][3], double wrench[6]) {
    const double inverse[4] = {cube[3],-cube[4],-cube[5],-cube[6]};
    const double radius = .0026, core = side/2-m[EDGE_RADIUS];
    double spin[3];
    rotate(cube+3,cube_velocity+3,spin);
    for (int f = 0; f < 2; ++f) {
        const double *pose = drives+7*f, *velocity = drive_velocities+6*f;
        double omega[3], origin[3];
        rotate(pose+3,velocity+3,omega);
        for (int k = 0; k < 3; ++k) origin[k] = pose[k]-cube[k];
        if (fabs(origin[0])>.13 || fabs(origin[1])>.13 || fabs(origin[2])>.13) {
            memset(shear[f],0,PAD_POINTS*3*sizeof(double));
            continue;
        }
        for (int j = 0; j < 14; ++j) {
            for (int h = 0; h < 3; ++h) {
                double *s = shear[f][3*j+h];
                double u = f ? .075-j*.0041 : -.0028-j*.0041;
                double o = f ? -.0054-.252*u+radius-m[PAD_OFFSET] : .00318+.058*u-radius+m[PAD_OFFSET];
                double taper = 1-m[TAPER]*fmax(0,1-(f ? .079-u : -u)/.03);
                double local[3] = {u,o,m[PAD_CENTER]+(h-1)*fmax(.0003,m[PAD_WIDTH]*taper/2-radius)};
                double arm_r[3], to[3], cube_local[3], local_normal[3], normal[3];
                rotate(pose+3,local,arm_r);
                for (int k = 0; k < 3; ++k) to[k] = origin[k]+arm_r[k];
                rotate(inverse,to,cube_local);
                double d2 = 0;
                for (int k = 0; k < 3; ++k) {
                    local_normal[k] = cube_local[k]-fmin(core,fmax(-core,cube_local[k]));
                    d2 += local_normal[k]*local_normal[k];
                }
                if (d2 >= (radius+m[EDGE_RADIUS])*(radius+m[EDGE_RADIUS])) {
                    s[0] = s[1] = s[2] = 0;
                    continue;
                }
                double distance = sqrt(d2);
                if (distance>1e-8) {
                    for (int k = 0; k < 3; ++k) local_normal[k] /= distance;
                } else {
                    int axis = fabs(cube_local[1])>fabs(cube_local[0]);
                    if (fabs(cube_local[2])>fabs(cube_local[axis])) axis = 2;
                    local_normal[axis] = copysign(1,cube_local[axis]);
                    distance = fabs(cube_local[axis])-core;
                }
                rotate(cube+3,local_normal,normal);
                double depth = radius+m[EDGE_RADIUS]-distance;
                double cube_r[3], vr[3], vc[3], relative[3], vn=0, sn=0;
                for (int k = 0; k < 3; ++k) {
                    arm_r[k] -= normal[k]*(radius-.5*depth);
                    cube_r[k] = arm_r[k]+origin[k];
                }
                cross(omega,arm_r,vr);
                cross(spin,cube_r,vc);
                for (int k = 0; k < 3; ++k) {
                    relative[k] = velocity[k]+vr[k]-cube_velocity[k]-vc[k];
                    vn += relative[k]*normal[k];
                    sn += s[k]*normal[k];
                }
                double pressure = fmax(0,m[PAD_K]*depth-m[PAD_DAMPING]*vn);
                double tangential[3], force[3], torque[3], t2=0;
                for (int k = 0; k < 3; ++k) {
                    relative[k] -= normal[k]*vn;
                    s[k] += dt*relative[k]-sn*normal[k];
                    tangential[k] = .55*m[PAD_K]*s[k]+.5*m[PAD_DAMPING]*relative[k];
                    t2 += tangential[k]*tangential[k];
                }
                double limit = pressure*m[PAD_FRICTION];
                if (t2 > limit*limit) {
                    double ratio = limit/sqrt(t2);
                    for (int k = 0; k < 3; ++k) {
                        tangential[k] *= ratio;
                        s[k] = (tangential[k]-.5*m[PAD_DAMPING]*relative[k])/(.55*m[PAD_K]);
                    }
                }
                for (int k = 0; k < 3; ++k) force[k] = tangential[k]-pressure*normal[k];
                cross(cube_r,force,torque);
                for (int k = 0; k < 3; ++k) {
                    wrench[k] += force[k];
                    wrench[3+k] += torque[k];
                }
            }
        }
    }
}

/* Only the six motor-driven robot frames are prescribed. The cube coordinates
   are read for contact evaluation and observation, then advanced by mj_step. */
void integrate(const mjModel *m, mjData *d, Step step, int count,
               const double *positions, const double *velocities, double *states,
               const double *material, double red_side, double black_side) {
    double slip[2][FLOOR_POINTS][2] = {0}, shear[2][2][PAD_POINTS][3] = {0};
    double black[BLACK_FRICTION];
    memcpy(black,material,sizeof(black));
    black[EDGE_RADIUS] = .00035;
    black[SLIDING_FRICTION] = material[BLACK_FRICTION];
    black[STATIC_FRICTION] = material[BLACK_STATIC];
    int state_size = m->nq-42;
    for (int j = 0; j < count; ++j) {
        memcpy(d->qpos,positions+j*42,14*sizeof(double));
        memcpy(d->qvel,velocities+j*36,12*sizeof(double));
        memcpy(d->qpos+m->nq-28,positions+j*42+14,28*sizeof(double));
        memcpy(d->qvel+m->nv-24,velocities+j*36+12,24*sizeof(double));
        memcpy(states+j*state_size,d->qpos+14,state_size*sizeof(double));
        const double *drives = d->qpos, *drive_vel = d->qvel;
        for (int block = 0; block < (black_side>0 ? 2 : 1); ++block) {
            const double *pose = d->qpos+14+block*7;
            const double *velocity = d->qvel+12+block*6;
            const double *surface = block ? black : material;
            double *wrench = d->xfrc_applied+18+block*6;
            double side = block ? black_side : red_side;
            table_contact(pose,velocity,side,surface,m->opt.timestep,slip[block],wrench);
            pad_contact(pose,velocity,drives,drive_vel,side,surface,m->opt.timestep,
                        shear[block],wrench);
        }
        step(m,d);
    }
}
