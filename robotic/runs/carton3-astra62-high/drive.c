#include <mujoco/mujoco.h>
#include <string.h>

/* Only robot coordinates and targets are prescribed here. MuJoCo integrates the
   carton's six DOFs and the driven finger joints through every contact step. */
void advance(mjModel *model, mjData *data, int steps, const double *dt,
             const double *wrist, const double *velocity, const double *arm,
             const double *arm_velocity, const double *control, const int *capture, int count,
             const int *geom_ids, double *box, double *position, double *rotation, const double *panel) {
    /* Pair-specific material coefficients only affect carton/support contacts. */
    double sliding[model->npair], damping[model->npair];
    for (int i=0; i<model->npair; ++i) {
        sliding[i]=model->pair_friction[5*i];
        damping[i]=model->pair_solref[2*i+1];
    }
    for (int k = 0; k <= steps; ++k) {
        memcpy(data->qpos + 7, wrist + 7*k, 7*sizeof(double));
        memcpy(data->qvel + 6, velocity + 6*k, 6*sizeof(double));
        for (int j = 0; j < 6; ++j) {
            int joint = model->njnt - 6 + j;
            int pose = model->jnt_qposadr[joint];
            int speed = model->jnt_dofadr[joint];
            memcpy(data->qpos+pose, arm+7*(6*k+j), 7*sizeof(double));
            memcpy(data->qvel+speed, arm_velocity+6*(6*k+j), 6*sizeof(double));
        }
        memcpy(data->ctrl, control + k*model->nu, model->nu*sizeof(double));
        int frame = capture[k];
        if (frame >= 0) {
            mj_kinematics(model, data);
            memcpy(box + 7*frame, data->qpos, 7*sizeof(double));
            for (int j = 0; j < count; ++j) {
                int geom = geom_ids[j];
                int offset = frame*count+j;
                memcpy(position+3*offset, data->geom_xpos+3*geom, 3*sizeof(double));
                memcpy(rotation+9*offset, data->geom_xmat+9*geom, 9*sizeof(double));
            }
        }
        if (k < steps) {
            model->opt.timestep = dt[k];
            /* A horizontal support loads the carton in its local vertical normal.
               Blend the panel properties continuously for edge and corner contact. */
            double R[9];
            mju_quat2Mat(R,data->qpos+3);
            double end=R[6]*R[6], side=R[7]*R[7], lid=R[8]*R[8];
            double drag=lid+side*panel[0]+end*panel[1];
            double normal=1.+lid*(panel[2]-1.);
            for (int i=0; i<model->npair; ++i) {
                model->pair_friction[5*i]=sliding[i]*drag;
                model->pair_friction[5*i+1]=sliding[i]*drag;
                model->pair_solref[2*i+1]=damping[i]*normal;
            }
            mj_step(model, data);
        }
    }
}
