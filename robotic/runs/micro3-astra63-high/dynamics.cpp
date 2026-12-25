// Reduced mechanical model. Lengths in mm. Forces in N, torques in N m.
#include <cmath>
#include <algorithm>
using namespace std;
struct Sphere {double x,y,z,r;};
constexpr double hx=17.72015,hy=14.92582,H=241.81077,D=23.8;

// Inertia of moving door, spring at strike end, and friction parameters
constexpr double I=.038, travel=.043, stiffness=85.72, visc=.7556, dry=.86031;
extern "C" void integrate(int n, double *times, int count, Sphere *bodies, double *out) {
    double q=0, w=0, b=0, u=0, slider=0;
    bool locked=true;
    for(int frame=0;frame<n;frame++) {
        double dt=frame ? times[frame]-times[frame-1] : 0;
        int steps=ceil(dt/.00025);
        for(int k=1;k<=steps;k++) {
            double h=dt/steps, c=cos(q), s=sin(q);
            double push=0, torque=0;
            for(int j=0;j<count;j++) {
                const auto &a=bodies[(frame-1)*count+j], &p=bodies[frame*count+j];
                double f=double(k)/steps;
                double X=a.x+f*(p.x-a.x), Y=a.y+f*(p.y-a.y), Z=a.z+f*(p.z-a.z), r=p.r;
                if(Z < -r || Z>H+r) continue;
                // The guided plunger can only be depressed on its exposed face
                if (X>350 && Y+r>-hy && Y<20) {
                    double dx=max(0.,abs(X-388)-24), dz=max(0.,abs(Z-26)-10);
                    double rr=r*r-dx*dx-dz*dz;
                    if(rr>0) {
                        double overlap=Y+hy-b+sqrt(rr);
                        if(overlap>0) push+=max(0.,1.45*overlap+.009*((p.y-a.y)/dt-u));
                    }
                }
                if(locked) continue;
                // Sphere against a rotating solid box, spring/dashpot normal,
                // regularized Coulomb sliding. q increases clockwise.
                double x=c*X-s*Y, y=s*X+c*Y;
                if(y<-hy-r || y>D-hy+r || x<-hx-r || x>360-hx+r) continue;
                double px=clamp(x,-hx,360-hx), py=clamp(y,-hy,D-hy);
                double dx=x-px,dy=y-py,dz=Z-clamp(Z,0.,H);
                double d2=dx*dx+dy*dy+dz*dz;
                if(d2>=r*r) continue;
                double d=sqrt(d2);
                if (d<1e-7) {dy=y<D/2-hy?-1.:1.; dx=dz=0; d=0;} else {dx/=d;dy/=d;dz/=d;}
                double vx=(c*(p.x-a.x)-s*(p.y-a.y))/dt-w*py;
                double vy=(s*(p.x-a.x)+c*(p.y-a.y))/dt+w*px, vz=(p.z-a.z)/dt;
                double vn=vx*dx+vy*dy+vz*dz;
                vx-=vn*dx;vy-=vn*dy;vz-=vn*dz;
                double fn=clamp(1.6*(r-d)-.084*vn,0.,30.);
                double ft=.24*fn/sqrt(9.+vx*vx+vy*vy+vz*vz);
                torque+=.001*(px*(fn*dy-ft*vy)-py*(fn*dx-ft*vx));
            }
            // Spring-return pushbutton, guide end stops, and latch interlock.
            u+=h*(push-.18*b-.15*(b-slider)-.037*u)*1000/.034;
            b+=h*u;
            if(b<0) {b=u=0;}
            if(b>13) {b=13; u=0;}
            // Damped release lever driven by a compliant tab on the plunger.
            slider+=h*(b-slider)/.191;
            if(locked && slider>=6.02) locked=false;
            if(!locked) {
                // Compressed ejector spring loses contact after its short stroke
                torque+=stiffness*max(0.,travel-q);
                // latch cam catches the hooks over the last few mm of travel
                if(slider<3 && q<.023) torque-=4.65;
                w+=h*(torque/I-visc*w);
                w=copysign(max(0.,abs(w)-dry*h),w);
                q+=h*w;
                // Inelastic hinge stops. The bolt can engage only on closure.
                if(q<=0) { q=0;w=0;if(slider<3) locked=true; }
                if(q>1.60) {q=1.60;w=0;}
            }
        }
        out[4*frame]=q;out[4*frame+1]=w;out[4*frame+2]=b;out[4*frame+3]=locked;
    }
}
