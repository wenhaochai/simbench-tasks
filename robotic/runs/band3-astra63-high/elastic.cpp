#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;
struct V {
    double x, y, z;
    V operator+(V b) const {return {x+b.x, y+b.y, z+b.z};}
    V operator-(V b) const {return {x-b.x, y-b.y, z-b.z};}
    V operator*(double a) const {return {x*a, y*a, z*a};}
    V& operator+=(V b) {return *this = *this+b;}
    V& operator-=(V b) {return *this = *this-b;}
    double dot(V b) const {return x*b.x+y*b.y+z*b.z;}
    double sq() const {return dot(*this);}
    double len() const {return sqrt(sq()+1e-18);}
    V unit() const {return *this*(1/len());}
    V cross(V b) const {
        return {y*b.z-z*b.y, z*b.x-x*b.z, x*b.y-y*b.x};
    }
    V perp(V n) const {return *this-n*dot(n);}
};
struct Frame {
    V o, d, y, z;
    V point(V q) const {return o+d*q.x+y*q.y+z*q.z;}
    V local(V r) const {
        V q = r-o;
        return {q.dot(d), q.dot(y), q.dot(z)};
    }

    Frame interp(const Frame &b, double f) const {
        V u = (d+(b.d-d)*f).unit(), w = u.cross(y+(b.y-y)*f).unit();
        return {o+(b.o-o)*f, u, w.cross(u), w};
    }
};
struct Contact {
    V n;
    double gap;
};

// SDF of rounded box
Contact box(V p, V half, double bevel) {
    V r = {max(-half.x, min(half.x, p.x)), max(-half.y, min(half.y, p.y)), max(-half.z, min(half.z, p.z))};
    V delta = p-r;
    if (delta.sq()>1e-14) {
        double s = delta.len();
        return {delta*(1/s), s-bevel};
    }
    double x = abs(p.x)-half.x, y = abs(p.y)-half.y, z = abs(p.z)-half.z;
    if (x>y && x>z) return {{copysign(1., p.x), 0, 0}, x-bevel};
    if (y>z) return {{0, copysign(1., p.y), 0}, y-bevel};
    return {{0, 0, copysign(1., p.z)}, z-bevel};
}

// Friction impulse projected on Coulomb disk
inline void friction(V &v, V n, double lim) {
    V t = v.perp(n);
    if (t.sq()>lim*lim)v-=t*(lim/t.len());
    else v-=t;
}

inline void hard(V &v, V n, double depth, double mu, double inv) {
    double imp = depth*.18*inv-v.dot(n);
    if (imp>0) {v+=n*imp;friction(v, n, mu*imp);}
}

extern "C" int simulate(int n, int frames, int steps, V *out, const Frame *hands, const double *cfg, const double *pins, V *deflection) {
    // Millimetres, seconds, and one unit of mass per sample. The two rails
    // alternate in memory, so i^1 crosses the rung and next[i] follows a rail.
    double floor = cfg[0], rad = cfg[1];
    double kstretch = cfg[2], kbend = cfg[3], kshear = cfg[4], kwidth = cfg[5], damp = cfg[6];
    double mu = cfg[7], jaw_mu = cfg[8], kjaw = cfg[9], drag = cfg[10], pmargin = cfg[11];
    double inv = 10.*steps, dt = 1./inv;
    int N = 2*n;
    vector<V> x(out, out+N), v(N), f(N), tan(N), grad(N);
    vector<double> L(N), diag(N), curv(N), il(N);
    vector<int> next(N), prev(N);

    // Blend the starting curvature with the curvature of a circle.
    double w = (x[1]-x[0]).len();
    for (int i = 0;i<N;i++) {
        int j = next[i] = (i+2)%N, h = prev[i] = (i+N-2)%N;
        L[i] = (x[j]-x[i]).len();
        diag[i] = (x[j^1]-x[i]).len();
        V a = (x[j]-x[i]).unit(), b = (x[i]-x[h]).unit();
        curv[i] = (1-cfg[18])*(a-b).dot((a+b).unit().cross(V{0, 0, 1}))*2/(a+b).len()-cfg[18]*2*std::tan(M_PI/n);
    }
    vector<pair<int, int>> pairs;
    V shift{}, speed{};
    Frame jaw[2] = {hands[0], hands[1]};
    for (int frame = 1;frame<frames;frame++) {
        for (int s = 0;s<steps;s++) {
            V reaction{};
            Frame old[2] = {jaw[0], jaw[1]};
            for (int k = 0;k<2;k++)jaw[k] = hands[frame*2-2+k].interp(hands[frame*2+k], (s+1.)/steps);
            for (auto &pad:jaw)pad.o+=shift;
            for (int i = 0;i<N;i++) {f[i] = {0, 0, -9810};grad[i] = {};}
            if (cfg[19]>0) {
                if (s%12==0) {
                    pairs.clear();
                    for (int i = 0;i<N;i+=2)for (int j = i+6;j<N && j-i<N-4;j+=2) {
                        if (((x[i]+x[i+1])-(x[j]+x[j+1])).sq()<4*22*22)pairs.emplace_back(i, j);
                    }
                }
                for (auto [i, j]:pairs) {
                    // Self contact between spheres at the centres of distant rungs
                    V r = (x[i]+x[i+1]-x[j]-x[j+1])*.5;
                    double lim = cfg[19];
                    if (r.sq()<lim*lim) {
                        double len = r.len();
                        V t = r*(1/len);
                        V dv = (v[i]+v[i+1]-v[j]-v[j+1])*.5;
                        V F = t*max(0., (lim-len)*450000.-240*dv.dot(t));
                        f[i]+=F;
                        f[i+1]+=F;
                        f[j]-=F;
                        f[j+1]-=F;
                    }
                }
            }

            // Longitudinal rails, diagonal braces and transverse rungs.
            auto spring = [&](int i, int j, double rest, double k, double dam) {
                V delta = x[j]-x[i];
                double len = delta.len();
                V t = delta*(1/len);
                V F = t*(k*(len-rest)+dam*(v[j]-v[i]).dot(t));
                f[i]+=F;
                f[j]-=F;
            };
            for (int i = 0;i<N;i++) {
                int j = next[i];
                V r = x[j]-x[i];
                double l = r.len();
                il[i] = 1./l;
                V t = tan[i] = r*il[i];
                V dv = v[j]-v[i];
                V F = t*(kstretch*(l-L[i])+damp*dv.dot(t))+dv*cfg[12];
                f[i]+=F;
                f[j]-=F;
                spring(i, j^1, diag[i], kshear, damp*.4);
                if (!(i&1)) {
                    spring(i, i+1, w, kwidth, damp);

                    // Resist relative rotation of adjacent rungs.
                    V torque = ((x[j+1]-x[j])-(x[i+1]-x[i]))*cfg[17];
                    f[j+1]-=torque;
                    f[j]+=torque;
                    f[i+1]+=torque;
                    f[i]-=torque;
                }
            }

            // Bending energy uses change of unit tangent relative to intrinsic
            // curvature, with the material frame supplied by the transverse rungs.
            for (int i = 0;i<N;i++) {
                int h = prev[i], u = i&~1;
                V a = tan[i]+tan[h], b = x[u+1]-x[u];
                double cc = .5*curv[i]/w;
                V g = (tan[i]-tan[h]-a.cross(b)*cc)*kbend;
                V ga = b.cross(g)*cc, gb = g.cross(a)*cc;

                // Extra elastic resistance to edgewise bending
                V turn = tan[i]-tan[h];
                double side = turn.dot(b)*cfg[20]/(w*w);
                g+=b*side;
                gb-=turn*side;
                grad[i]+=g-ga;
                grad[h]-=g+ga;
                f[u+1]+=gb;
                f[u]-=gb;
            }
            for (int i = 0;i<N;i++) {
                V F = grad[i].perp(tan[i])*il[i];
                f[i]+=F;
                f[next[i]]-=F;
            }
            for (int i = 0;i<N;i++) {
                // Semi-implicit Euler with contact impulses applied before drift.
                V p = x[i];
                V vel = v[i]*(1-drag*dt)+f[i]*dt;
                if ((p-jaw[0].o).sq()<10000) {
                    V before = vel;

                    // Elastic normal forces from each compliant finger pad. The moving
                    // surface velocity includes the rotation of the finger.
                    V dv[2], nn[2];
                    double fn[2] = {};
                    for (int k = 0;k<2;k++) {
                        Frame &b = jaw[k];
                        V local = b.local(p);
                        Contact c = box(local, {cfg[13]-1, 4, cfg[14]-1}, rad+1);

                        // The finger widens toward the hinge and slopes away from the pad.
                        if (local.x < -8) {
                            const double ux = -.97913, uy = k ? -.20320:.20320;
                            V delta = local-V{-4, 0, 0};
                            V fpos = {ux*delta.x+uy*delta.y-29, -uy*delta.x+ux*delta.y, delta.z};
                            Contact stem = box(fpos, {24., 3., 6.}, rad+1.6);
                            if (stem.gap<c.gap) {
                                V u = stem.n;
                                c = {{ux*u.x-uy*u.y, uy*u.x+ux*u.y, u.z}, stem.gap};
                            }
                        }
                        if (k==0 && local.x < -48) {
                            Contact palm = box(local-V{-69, -11.4, -5}, {10, 20, 19}, rad+2.);
                            if (palm.gap<c.gap)c = palm;
                        }
                        if (c.gap>=0) continue;
                        V normal = b.d*c.n.x+b.y*c.n.y+b.z*c.n.z;
                        nn[k] = normal;
                        dv[k] = (b.point(local)-old[k].point(local))*inv;
                        fn[k] = max(0., dt*(-kjaw*c.gap-cfg[15]*(v[i]-dv[k]).dot(normal)));
                        vel+=normal*fn[k];
                    }
                    for (int k = 0;k<2;k++)if (fn[k]>0) {
                        V rel = vel-dv[k];
                        friction(rel, nn[k], jaw_mu*fn[k]);
                        vel = rel+dv[k];
                    }
                    reaction+=before-vel;
                }
                if (p.z<floor+rad) {
                    double normalImpulse = (floor+rad-p.z)*.18*inv-vel.z;
                    double speed2 = vel.x*vel.x+vel.y*vel.y;
                    double staticLimit = cfg[25]*normalImpulse;
                    hard(vel, {0, 0, 1}, floor+rad-p.z, speed2<=staticLimit*staticLimit ? cfg[25]:cfg[16], inv);
                }
                if (p.x>pins[0]-10) {
                    // Backstop and the union of two finite cylinders per peg.
                    if (p.x>pins[1]-rad)hard(vel, {-1, 0, 0}, p.x-pins[1]+rad, .3, inv);
                    for (int k = 2;k<8;k+=2) {
                        V rr = {0, p.y-pins[k], p.z-pins[k+1]};
                        if (rr.sq()>625) continue;
                        double r = rr.len();
                        V rn = rr*(1/r);
                        for (int cap = 0;cap<2;cap++) {
                            double radius = cap?pins[8]:pins[9], end = cap?pins[0]+10.5:pins[1];
                            double dx = max(pins[0]-p.x, p.x-end), dr = r-radius;
                            double bevel = rad+(cap?pmargin:0);
                            if (dx>bevel||dr>bevel) continue;
                            V axis{p.x>(pins[0]+end)*.5?1.:-1., 0, 0};
                            V normal;
                            double gap;
                            if (dx>0&&dr>0) {
                                V D = axis*dx+rn*dr;
                                gap = D.len();
                                normal = D*(1/gap);
                            }
                            else if (dx>dr) {
                                gap = dx;
                                normal = axis;
                            } else {gap = dr;
                                normal = rn;
                            }
                            if (gap<bevel) {
                                if (!cap && dx<0 && dr>dx) {
                                    // Separate axial and circumferential slip limits on the shaft.
                                    double oldx = vel.x, imp = max(0., (bevel-gap)*.18*inv-vel.dot(normal));
                                    vel.x = 0;
                                    hard(vel, normal, bevel-gap, mu, inv);
                                    vel.x = oldx-clamp(oldx, -cfg[24]*imp, cfg[24]*imp);
                                } else hard(vel, normal, bevel-gap, mu, inv);
                            }
                        }
                    }
                }
                v[i] = vel;
                x[i]+=vel*dt;
            }
            if (cfg[21]>0) {
                // Finite stiffness of the position servo under the accumulated
                // reaction impulse. The deflection moves both fingers together.
                V spring{shift.x*cfg[22], shift.y, shift.z*cfg[23]};
                speed+=reaction*(1/900.)-(speed*(1.8*sqrt(cfg[21]/900.))+spring*(cfg[21]/900.))*dt;
                shift+=speed*dt;
            }
        }
        deflection[frame] = shift;
        for (int i = 0;i<N;i++) {
            out[frame*N+i] = x[i];
            if (!(x[i].sq()<1e7)) return frame;
        }
    }
    return 0;
}
