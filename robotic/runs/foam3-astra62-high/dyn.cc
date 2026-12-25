#include <mujoco/mujoco.h>
#include <cmath>
#include <cstring>

// Coordinate layout follows the XML in dynamics.py. The first seven positions
// and six velocities belong to the free foam body. MuJoCo integrates these.
extern "C" void rigid(mjModel* model, mjData* data, int steps,
                      const double* positions, const double* velocities,
                      const int* indices, int length, const double* material,
                      double* result) {
    const int robot_nq = model->nq - 7;
    const int robot_nv = model->nv - 6;
    const double dynamic_friction = material[0];
    const double static_ratio = material[1];
    const double inverse_speed2 = 1. / (material[2] * material[2]);
    int frame = 0;
    for (int tick = 0; tick <= steps; ++tick) {
        while (frame < length && indices[frame] == tick) {
            std::memcpy(result + frame * 7, data->qpos, 7 * sizeof(double));
            ++frame;
        }
        if (tick == steps) break;
        std::memcpy(data->qpos + 7, positions + tick * robot_nq, robot_nq * sizeof(double));
        std::memcpy(data->qvel + 6, velocities + tick * robot_nv, robot_nv * sizeof(double));

        // Evaluate slip at the actual support points, including the velocity
        // due to rotation. Static friction falls toward sliding friction.
        double speed2 = 0.;
        int count = 0;
        for (int i = 0; i < data->ncon; ++i) {
            const mjContact& contact = data->contact[i];
            if (contact.geom[0] != 0 && contact.geom[1] != 0) continue;
            double lever[3], angular[3], linear[3];
            mju_sub3(lever, contact.pos, data->xpos + 3);
            mju_mulMatVec3(angular, data->xmat + 9, data->qvel + 3);
            mju_cross(linear, angular, lever);
            linear[0] += data->qvel[0];
            linear[1] += data->qvel[1];
            speed2 += linear[0] * linear[0] + linear[1] * linear[1];
            ++count;
        }
        if (count) speed2 /= count;
        model->geom_friction[0] = dynamic_friction *
            (1. + (static_ratio - 1.) * std::exp(-speed2 * inverse_speed2));
        mj_step(model, data);
    }
}
