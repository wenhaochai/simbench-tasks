// Rigid cabinet plus revolute bin with a compliant pull tab. mm, kg, s, mN.
#include "math3.h"

// Tangential compliance (bristle model) with Coulomb cone projection.
// The normal points toward the body receiving the force. Each contact
// owns a shear history which is forgotten on separation.
struct Friction {
    V shear;
    V contact(double overlap, V n, V v, double k, double c, double mu, double dt) {
        if (overlap <= 0) {
            shear = {};
            return {};
        }
        double vn = n.dot(v);
        V vt = v - n*vn;
        double fn = max(0., k*overlap - c*vn);
        shear -= n*shear.dot(n);
        shear = (shear - vt*(dt*k)).limit(mu*fn);
        return n*fn + (shear - vt*(c*.42)).limit(mu*fn);
    }
};

struct Finger { V p, d, v; };  // inner surface, forward axis, outward normal
struct Particle { V p, v; Friction grip[2]; };
static_assert(sizeof(Finger) == 9*sizeof(double));
static_assert(sizeof(Sample) == 23*sizeof(double));

extern "C" void simulate(int frames, int sub, double dt, const double* pose,
                         const Finger* robot, const double* par, Sample* out) {
    const double m=par[0], md=par[1], mt=m+md, mr=m*md/mt;
    const V rc{-par[2],0,106}, rd{-par[3],0,par[4]}, pin{-4,0,137.6}, anchor{4,0,98.4};
    const double ground=par[5], hd=par[6]*1000, hf=par[7]*1000, stop=par[8]*M_PI/180;
    const double cmu=par[9], kn=par[10], rad=par[11], bend=par[12], stretch=par[13];
    const double pm=.003, tip=par[14], slope=par[15], soft=par[16], length=par[17], drop=par[18];
    const V offset{par[19],par[20],par[21]};
    const V gravity{0,0,-9810};

    // Independent coordinates are cabinet COM C, orientation R and hinge angle a.
    double yaw = pose[2];
    Frame R{X*cos(yaw)+Y*sin(yaw), Y*cos(yaw)-X*sin(yaw), Z};
    V C = V{pose[0],pose[1],0} + R*rc, v, w;
    double a=0, da=0;
    Friction floor[16], binFloor[4], tabFloor[2], wood[2][3][2];
    Particle tab[2];
    V rest[2] = {{length*.56,0,-drop*.63}, {length,0,-drop}};
    for (int j=0; j<2; j++) tab[j].p = C + R*(pin-rc+anchor+rest[j]);
    V hand;
    double pinch = 0;

    for (int step=0; ; step++) {
        V orig = C - R*rc;
        if (step%sub == 0) {
            *out++ = {orig, R, a, {tab[0].p,tab[1].p}, hand, pinch};
            if (step/sub == frames-1) break;
        }
        Frame D = R.pitch(a);
        V A=R.y, H=orig+R*pin, U=H+D*anchor;
        V omega = w + A*da;

        // Accumulate net force, moment about cabinet COM, generalized hinge torque
        // and load along the hinge. Internal forces in the hinge cancel in F and T.
        V F, T;
        double tq=0, axial=0;
        auto apply = [&](V f, V p, bool door) {
            F += f;
            T += (p-C).cross(f);
            if (door) {
                tq += A.dot((p-H).cross(f));
                axial += A.dot(f);
            }
        };
        auto vel = [&](V p, bool door) {
            V u = v + w.cross(p-C);
            return door ? u + (A*da).cross(p-H) : u;
        };

        // The table load is concentrated on inboard supports. Include the
        // perimeter as well, in case the cabinet rolls over an edge.
        for (int j=0; j<8; j++) {
            V p = orig + R*V{(j&1)?-110.:-par[23], (j&2)?-par[24]:par[24], (j&4)?245.67:0.};
            apply(floor[j].contact(-p.z,Z,vel(p,false),11000,48,ground,dt), p, false);
        }
        if (orig.z<3.0 || R.z.z<.99) {
            for (int j=0; j<8; j++) {
                V p = orig + R*V{(j&1)?-109.:0., (j&2)?-118.:118., (j&4)?245.67:2.65};
                if (p.z<0) apply(floor[j+8].contact(-p.z,Z,vel(p,false),7800,40,ground,dt), p, false);
                else floor[j+8].shear = {};
            }
        }
        if (H.z<115) {
            for (int j=0; j<4; j++) {
                V p = H + D*V{4, (j&1)?-110.:110., (j&2)?98.4:-9.6};
                apply(binFloor[j].contact(-p.z,Z,vel(p,true),6900,36,ground,dt), p, true);
            }
        }

        // Two deformable volume elements represent the bundle of folded fabric.
        // The rest vectors rotate with the bin. Bending and damping act in
        // that frame, with additional tension only when the fabric stretches.
        V ft[2];
        for (int j=0; j<2; j++) {
            auto &t = tab[j];
            V l = t.p-U;
            double n = l.len();
            V dv = t.v-vel(t.p,true);
            V f = (D*rest[j]-l)*bend - dv*1.03;
            if (n>rest[j].len()) {
                f -= l.unit()*max(0., (n-rest[j].len())*stretch + dv.dot(l.unit())*1.65);
            }
            double gap = D.x.dot(l);
            if (gap<3) f += D.x*max(0., (3-gap)*830-D.x.dot(dv)*1.4);
            ft[j] = f + gravity*pm;
            apply(-f, t.p, true); // material reaction, including bending moment
            ft[j] += tabFloor[j].contact(5.-t.p.z,Z,t.v,850,1.,.36,dt);
        }
        V span = tab[1].p-tab[0].p;
        V link = span.unit()*((span.len()-(rest[1]-rest[0]).len())*440 +
                              (tab[1].v-tab[0].v).dot(span.unit())*.92);
        ft[1] -= link;
        ft[0] += link;

        // Kinematic pad contacts. hand and pinch are force diagnostics only.
        hand = {};
        pinch = 0;
        for (int k=0; k<2; k++) {
            auto &g = robot[2*step+k];
            auto &next = robot[2*step+k+2];
            // Capsule from rounded tip back along the pad. Evaluate pad
            // velocity at the same material coordinate on successive steps.
            V base = g.p + g.v*tip + offset;
            V along = -g.d + g.v*slope;
            V base2 = next.p + next.v*tip + offset, along2 = -next.d + next.v*slope;
            for (int j=0; j<2; j++) {
                auto &t = tab[j];
                double s = clamp((t.p-base).dot(along)/along.dot(along), 0., 41.);
                V b = base+along*s, dr = t.p-b;
                V bv = (base2+along2*s-b)*(1/dt);
                V f = t.grip[k].contact(rad+tip-dr.len(),dr.unit(),t.v-bv,kn,.91,cmu,dt);
                ft[j] += f;
                hand += f;
                pinch += f.len();
            }
            // Pad against panel and cabinet, sphere samples vs oriented boxes.
            for (int j=0; j<3; j++) {
                double s = j*16.;
                V p = base+along*s, bv = (base2+along2*s-p)*(1/dt);
                for (int door=0; door<2; door++) {
                    auto &M = door ? D : R;
                    V center = door ? H+D*V{0,0,44} : orig+R*V{-55,0,122.835};
                    V size = door ? V{4,110,54.4} : V{55,119,122.835};
                    V l = M.local(p-center);
                    if (!door && l.z>4 && l.z<115 && abs(l.y)<111) {
                        // Upper cavity extends to a thin back board.
                        size.x = 2.;
                        l.x += 53.;
                    }
                    V q{clamp(l.x,-size.x,size.x), clamp(l.y,-size.y,size.y), clamp(l.z,-size.z,size.z)};
                    V dr = M*(q-l);
                    double dist = dr.len();
                    V n = dr.unit();
                    if (dist<1e-8) {
                        double x=size.x-abs(l.x), y=size.y-abs(l.y), z=size.z-abs(l.z);
                        n = x<y && x<z ? M.x*copysign(1.,-l.x) :
                            y<z ? M.y*copysign(1.,-l.y) : M.z*copysign(1.,-l.z);
                        dist = -min({x,y,z});
                    }
                    V f = wood[k][j][door].contact(tip-dist,n,vel(p,door)-bv,soft,2.3,.46,dt);
                    apply(f, p, door);
                    hand += f;
                }
            }
        }
        for (int j=0; j<2; j++) {
            tab[j].v += ft[j]*(dt/pm);
            tab[j].p += tab[j].v*dt;
        }

        // Eliminate translations from the rigid-body mass matrix. Relative
        // acceleration of bin COM is alpha x b + hinge_acc * u + bias.
        V d=D*rd, b=H+d-C, u=A.cross(d);
        V bias = w.cross(w.cross(H-C)) + omega.cross(omega.cross(d)) + w.cross(A*da).cross(d);
        V rel = F*(md/mt) + bias*mr;
        T -= b.cross(rel);
        tq -= u.dot(rel);
        V I{m*11700,m*7800,m*7350}, J{md*5800,md*2240,md*5700};
        auto inertia = [](Frame M, V i, V v) {
            V q = M.local(v);
            return M*V{q.x*i.x,q.y*i.y,q.z*i.z};
        };
        V gyro = omega.cross(inertia(D,J,omega)) + inertia(D,J,w.cross(A*da));
        T -= gyro+w.cross(inertia(R,I,w));
        tq -= gyro.dot(A);
        auto mass = [&](V e) {
            return inertia(R,I,e) + inertia(D,J,e) + b.cross(e.cross(b))*mr;
        };
        // Solve the remaining 3+1 block system by Schur complement.
        V m0=mass(X), m1=mass(Y), m2=mass(Z), couple=A*J.y+b.cross(u)*mr;
        V i0=m1.cross(m2), i1=m2.cross(m0), i2=m0.cross(m1);
        double det = m0.dot(i0);
        auto inv = [&](V rhs) {
            return V{i0.dot(rhs),i1.dot(rhs),i2.dot(rhs)}*(1/det);
        };
        V rot=inv(T), mix=inv(couple);
        double massH = J.y + mr*u.dot(u) - couple.dot(mix);
        double q = tq - rot.dot(couple) - hd*da;

        // Extra rubbing over the last few mm where the bin fits into
        // the cabinet. Approximate one loaded side with a preload and
        // a normal force that changes under axial loading.
        double tight = max(0.,par[22]*1000-par[25]*axial)*clamp(1.-max(a,0.)/0.055,0.,1.);
        if (a<0) q += -a*18000000 - min(da,0.)*135000;
        if (a>stop) q -= (a-stop)*18000000 + max(da,0.)*135000;
        // Implicit friction step. Dry hinge friction and low-speed slip
        // where the wood rubs can together remove at most target torque.
        double target = q + massH*da/dt;
        double friction = clamp(target,-hf,hf);
        double creep = massH*par[26]/dt;
        double drag = clamp((target-friction)*tight/(tight+creep+1.e-12),-tight,tight);
        q -= friction+drag;

        double dd = q/massH;
        V alpha = rot-mix*dd;
        V accel = gravity + (F-(alpha.cross(b)+u*dd+bias)*md)*(1/mt);
        v += accel*dt;
        w += alpha*dt;
        da += dd*dt;
        C += v*dt;
        R.step(w*dt);
        a += da*dt;
    }
}
