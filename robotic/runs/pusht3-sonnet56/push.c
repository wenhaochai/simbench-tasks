/* Planar rigid-body simulation of a T block pushed by a cylindrical stick on a table.
 * The block moves only through forces computed here: stick contact (spring-damper normal,
 * stick/slip Coulomb tangential) and Coulomb table friction from gravity, distributed over the footprint.
 * The stick is kinematic and follows the recorded tip positions. */
#include <math.h>
#include <string.h>

#define MAXP 400
/* geom: L W S Ws (bar length/width, stem length/width) */
/* par: 0 mu_table, 1 mu_stick, 2 radius, 3 dx, 4 dy, 5 lag, 6 press_u, 7 press_v, 8 ring (pressure vs radius), 9 kn,
 * 10..13 small linear correction of the tip calibration, 14 kt ratio */
void simulate(int n, const double *t, const double *tip, const double *geom, const double *par,
              const double *pose0, double dt, double *out)
{
    double L = geom[0], W = geom[1], S = geom[2], Ws = geom[3];
    double box[2][4] = {{-L/2, L/2, -W/2, W/2}, {-Ws/2, Ws/2, -W/2-S, -W/2}};
    double px[MAXP], py[MAXP], w[MAXP];
    int np = 0;
    /* support points: regular grid in each rectangle, weight = area */
    for (int b = 0; b < 2; b++) {
        double wx = box[b][1]-box[b][0], wy = box[b][3]-box[b][2];
        int nx = b == 0 ? 12 : 3, ny = b == 0 ? 3 : 9;
        for (int i = 0; i < nx; i++) for (int j = 0; j < ny; j++) {
            px[np] = box[b][0] + (i+0.5)*wx/nx; py[np] = box[b][2] + (j+0.5)*wy/ny;
            w[np] = wx*wy/(nx*ny); np++;
        }
    }
    double A = 0, cx = 0, cy = 0;
    for (int i = 0; i < np; i++) { A += w[i]; cx += w[i]*px[i]; cy += w[i]*py[i]; }
    cx /= A; cy /= A;                       /* centre of mass (uniform density) */
    double I = 0, rmean = 0;
    for (int i = 0; i < np; i++) {
        px[i] -= cx; py[i] -= cy; w[i] /= A;
        double r2 = px[i]*px[i] + py[i]*py[i];
        I += w[i]*r2; rmean += w[i]*sqrt(r2);
    }
    for (int b = 0; b < 2; b++) { box[b][0]-=cx; box[b][1]-=cx; box[b][2]-=cy; box[b][3]-=cy; }
    /* uneven table contact: pressure varies linearly over the block and with distance from the centre */
    double sw = 0;
    for (int i = 0; i < np; i++) {
        double f = 1 + par[6]*px[i]/0.08 + par[7]*py[i]/0.08 + par[8]*(sqrt(px[i]*px[i]+py[i]*py[i])/rmean - 1);
        if (f < 0.02) f = 0.02;
        w[i] *= f; sw += w[i];
    }
    for (int i = 0; i < np; i++) w[i] /= sw;

    const double m = 0.2, g = 9.81, veps = 0.0015;
    double mu = par[0], muc = par[1], R = par[2], kn = par[9];
    double cn = 1.4*sqrt(kn*m), kt = par[14]*kn, ct = 0.5*cn;
    double J = m*I;
    /* state: centre of mass position, angle, velocities. pose = bar centre */
    double th = pose0[2];
    double X = pose0[0] + cos(th)*cx - sin(th)*cy, Y = pose0[1] + sin(th)*cx + cos(th)*cy;
    double vx = 0, vy = 0, om = 0;
    double slip[2] = {0, 0};
    int seg = 0;
    double time = t[0];
    for (int k = 0; k < n; k++) {
        while (time < t[k] - 1e-9) {
            double h = dt; if (time + h > t[k]) h = t[k] - time;
            double tq = time + par[5];
            while (seg < n-2 && tq > t[seg+1]) seg++;
            while (seg > 0 && tq < t[seg]) seg--;
            double T0 = t[seg], T1 = t[seg+1], a = (tq - T0)/(T1 - T0);
            double svx = (tip[2*seg+2]-tip[2*seg])/(T1-T0), svy = (tip[2*seg+3]-tip[2*seg+1])/(T1-T0);
            if (a < 0) { a = 0; svx = svy = 0; }
            if (a > 1) { a = 1; svx = svy = 0; }
            double sx = tip[2*seg] + a*(tip[2*seg+2]-tip[2*seg]) + par[3];
            double sy = tip[2*seg+1] + a*(tip[2*seg+3]-tip[2*seg+1]) + par[4];
            {   /* residual camera/robot calibration: linear in position about the work area centre */
                double ex = sx - 0.5, ey = sy + 0.05;
                sx += par[10]*ex + par[11]*ey; sy += par[12]*ex + par[13]*ey;
            }
            double c = cos(th), s = sin(th);
            double Fx = 0, Fy = 0, Tq = 0;
            /* table friction */
            for (int i = 0; i < np; i++) {
                double rx = c*px[i] - s*py[i], ry = s*px[i] + c*py[i];
                double ux = vx - om*ry, uy = vy + om*rx;
                double k_ = -mu*m*g*w[i]/sqrt(ux*ux + uy*uy + veps*veps);
                Fx += k_*ux; Fy += k_*uy; Tq += rx*k_*uy - ry*k_*ux;
            }
            /* stick contact, one per rectangle of the T */
            double lx = c*(sx-X) + s*(sy-Y), ly = -s*(sx-X) + c*(sy-Y);
            for (int b = 0; b < 2; b++) {
                double qx = lx < box[b][0] ? box[b][0] : lx > box[b][1] ? box[b][1] : lx;
                double qy = ly < box[b][2] ? box[b][2] : ly > box[b][3] ? box[b][3] : ly;
                double nx, ny, pen;
                if (qx != lx || qy != ly) {
                    double d = sqrt((lx-qx)*(lx-qx) + (ly-qy)*(ly-qy));
                    if (d >= R) { slip[b] = 0; continue; }
                    nx = (lx-qx)/d; ny = (ly-qy)/d; pen = R - d;
                } else {              /* stick axis inside the rectangle: nearest face */
                    double d0 = lx-box[b][0], d1 = box[b][1]-lx, d2 = ly-box[b][2], d3 = box[b][3]-ly;
                    double d = d0; nx = -1; ny = 0; qx = box[b][0];
                    if (d1 < d) { d = d1; nx = 1; ny = 0; qx = box[b][1]; }
                    if (d2 < d) { d = d2; nx = 0; ny = -1; qx = lx; qy = box[b][2]; }
                    if (d3 < d) { d = d3; nx = 0; ny = 1; qx = lx; qy = box[b][3]; }
                    pen = R + d;
                }
                double Nx = c*nx - s*ny, Ny = s*nx + c*ny;    /* from block to stick */
                double rx = c*qx - s*qy, ry = s*qx + c*qy;
                double ux = svx - (vx - om*ry), uy = svy - (vy + om*rx);  /* stick relative to block */
                double un = ux*Nx + uy*Ny, ut = -ux*Ny + uy*Nx;
                double fn = kn*pen - cn*un; if (fn < 0) fn = 0;
                slip[b] += ut*h;
                double ft = kt*slip[b] + ct*ut;
                if (ft > muc*fn) { ft = muc*fn; slip[b] = (ft - ct*ut)/kt; }
                if (ft < -muc*fn) { ft = -muc*fn; slip[b] = (ft - ct*ut)/kt; }
                double fx = -fn*Nx - ft*Ny, fy = -fn*Ny + ft*Nx;
                Fx += fx; Fy += fy; Tq += rx*fy - ry*fx;
            }
            vx += h*Fx/m; vy += h*Fy/m; om += h*Tq/J;
            X += h*vx; Y += h*vy; th += h*om;
            time += h;
        }
        out[3*k]   = X - (cos(th)*cx - sin(th)*cy);
        out[3*k+1] = Y - (sin(th)*cx + cos(th)*cy);
        out[3*k+2] = th;
    }
}
