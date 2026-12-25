#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

// Screen-space barycentric rasterizer. Attributes are perspective-correct.
extern "C" void draw(int h,int w,unsigned char* image,float* depth,unsigned char* labels,
 const float* v,const int* tris,int nf,const float* attr,const uint8_t* tex,int th,int tw,int mode,int id){
 for(int t=0;t<nf;t++){
   int ia=tris[3*t],ib=tris[3*t+1],ic=tris[3*t+2]; const float *a=v+ia*3,*b=v+ib*3,*c=v+ic*3;
   if(std::min({a[2],b[2],c[2]})<0.015f)continue;
   float dx1=b[0]-a[0],dy1=b[1]-a[1],dx2=c[0]-a[0],dy2=c[1]-a[1],area=dx1*dy2-dx2*dy1;
   if(std::abs(area)<1.e-6f)continue;
   int xl=std::max(0,(int)ceilf(std::min({a[0],b[0],c[0]}))),xr=std::min(w-1,(int)floorf(std::max({a[0],b[0],c[0]})));
   int yl=std::max(0,(int)ceilf(std::min({a[1],b[1],c[1]}))),yr=std::min(h-1,(int)floorf(std::max({a[1],b[1],c[1]})));
   float za=1/a[2],zb=1/b[2],zc=1/c[2];
   for(int y=yl;y<=yr;y++)for(int x=xl;x<=xr;x++){
     float u=((x-a[0])*dy2-(y-a[1])*dx2)/area, vv=((y-a[1])*dx1-(x-a[0])*dy1)/area,s=1-u-vv;
     if(std::min({u,vv,s})<-.00002f)continue;
     u*=zb;vv*=zc;s*=za;float iz=u+vv+s;int n=y*w+x;if(iz<depth[n])continue;
     if(mode>0){float z=1/iz;u*=z;vv*=z;s*=z;auto val=[&](int k){return s*attr[3*ia+k]+u*attr[3*ib+k]+vv*attr[3*ic+k];};
       if(mode==1){for(int k=0;k<3;k++)image[3*n+k]=(uint8_t)std::clamp(val(k),0.f,255.f);}
       else{float tx=std::clamp(val(0),0.f,float(tw-1)),ty=std::clamp(val(1),0.f,float(th-1));int X=(int)tx,Y=(int)ty;float ex=tx-X,ey=ty-Y;
         int m=3*(Y*tw+X),nx=(X<tw-1?3:0),ny=(Y<th-1?tw*3:0);for(int k=0;k<3;k++){int j=m+k;float f0=tex[j]+ex*(tex[j+nx]-tex[j]);float f1=tex[j+ny]+ex*(tex[j+ny+nx]-tex[j+ny]);image[3*n+k]=(uint8_t)(f0+ey*(f1-f0));}}
     }
     depth[n]=iz;labels[n]=id;
   }
 }
}

namespace {

// Signed distance and contact normal of a point against a convex polyhedron.
// If the projection onto the nearest supporting plane is outside its face,
// the nearest point on the solid belongs to an edge (possibly an endpoint).
struct Contact {
    double x, y, z;
    double nx, ny, nz;
    double distance;
};

bool panel_contact(double x, double y, double z, double radius,
                   const double* planes, int face_count,
                   const double* edges, int edge_count, Contact& c) {
    if (x < -.02-radius || x > 1.03+radius || y < -.085-radius || y > .02+radius ||
        z < -.735-radius || z > .02+radius) return false;
    c.distance = -1.e6;
    for (int j = 0; j < face_count; ++j) {
        const double* n = planes + 4*j;
        double d = n[0]*x + n[1]*y + n[2]*z + n[3];
        if (d >= radius) return false;
        if (d > c.distance) {
            c.distance = d;
            c.nx = n[0];
            c.ny = n[1];
            c.nz = n[2];
        }
    }
    c.x = x - c.distance*c.nx;
    c.y = y - c.distance*c.ny;
    c.z = z - c.distance*c.nz;
    if (c.distance <= 0) return true;
    bool on_face = true;
    for (int j = 0; j < face_count; ++j) {
        const double* n = planes + 4*j;
        if (n[0]*c.x + n[1]*c.y + n[2]*c.z + n[3] > 1.e-6) {
            on_face = false;
            break;
        }
    }
    if (on_face) return true;
    double best = radius*radius;
    for (int e = 0; e < edge_count; ++e) {
        const double* edge = edges + 7*e;
        double t = ((x-edge[0])*edge[3] + (y-edge[1])*edge[4] + (z-edge[2])*edge[5]) * edge[6];
        t = std::clamp(t, 0., 1.);
        double ex = edge[0] + t*edge[3], ey = edge[1] + t*edge[4], ez = edge[2] + t*edge[5];
        double d2 = (x-ex)*(x-ex) + (y-ey)*(y-ey) + (z-ez)*(z-ez);
        if (d2 < best) {
            best = d2;
            c.x = ex;
            c.y = ey;
            c.z = ez;
        }
    }
    if (best >= radius*radius) return false;
    c.distance = std::sqrt(best);
    if (c.distance > 1.e-12) {
        c.nx = (x-c.x) / c.distance;
        c.ny = (y-c.y) / c.distance;
        c.nz = (z-c.z) / c.distance;
    }
    return true;
}

// Generalized force on a spring-loaded rocker pad. Its travel increases
// with radial distance from the vertical pivot on its right side.
double press_force(const double pos[3], double vy, double radius,
                   double front, double travel, double speed) {
    double dx = std::max(0., std::abs(pos[0]-1.119)-.074);
    double dz = std::max(0., std::abs(pos[2]+.607)-.045);
    if (pos[1] >= .035 || dx*dx + dz*dz >= radius*radius) return 0.;
    double reach = std::sqrt(radius*radius - dx*dx - dz*dz);
    double ratio = std::clamp((1.225-pos[0])/.106, .18, 1.85);
    double penetration = pos[1] + reach - (front + ratio*travel);
    if (penetration <= 0.) return 0.;
    return ratio * std::max(0., 7600.*penetration + 26.*(vy-ratio*speed));
}

} // namespace

// Lengths are in door widths. Torques are divided by the panel's hinge
// inertia. Positive angle opens the panel clockwise as seen from above.
extern "C" void dynamics(int n, int body_count, const double* times, const double* centers,
                         const double* radii, const double* geom, int face_count,
                         const double* planes, int edge_count, const double* edges,
                         const double* params, double* result) {
    if (n <= 0) return;
    const double depth = geom[2], hx = geom[3], hy = geom[4], stop = geom[5];
    const double spring = params[0], stroke = params[1], drag = params[2], damping = params[3];
    const double release = params[4], lever = params[5], catch_point = params[6];
    double angle = 0., omega = 0., travel = 0., speed = 0.;
    bool latched = true;
    result[0] = result[1] = 0.;
    for (int i = 1; i < n; ++i) {
        double duration = std::max(.0001, times[i]-times[i-1]);
        int steps = std::max(1, int(std::ceil(duration/.0015)));
        double dt = duration/steps;
        for (int s = 1; s <= steps; ++s) {
            double fraction = double(s)/steps, co = std::cos(angle), si = std::sin(angle);
            double button_force = 0.;
            double torque = spring*std::max(0., stroke + lever*travel - angle) - damping*omega;
            // Gravity resolved through the mounting orientation of the hinge.
            const double mx = .495-hx, my = -.5*depth-hy;
            torque += 3.*((-si*mx+co*my)*geom[6] - (co*mx+si*my)*geom[7]);
            // The bevel raises the spring-loaded hook as it meets the jamb.
            // The button lifts it clear on release. Past the crest it seats in the slot.
            if (!latched) {
                if (angle > catch_point) torque += 17000.*std::max(0., .022-angle-3.*travel);
                else if (travel < .009) torque -= 140.;
            }
            for (int b = 0; b < body_count; ++b) {
                const double* before = centers + ((i-1)*body_count + b)*3;
                const double* after = before + 3*body_count;
                double pos[3], vel[3];
                for (int axis = 0; axis < 3; ++axis) {
                    pos[axis] = before[axis] + fraction*(after[axis]-before[axis]);
                    vel[axis] = (after[axis]-before[axis])/duration;
                }
                double radius = radii[b];
                button_force += press_force(pos, vel[1], radius, -depth-.022, travel, speed);
                double x = co*(pos[0]-hx) - si*(pos[1]-hy) + hx;
                double y = si*(pos[0]-hx) + co*(pos[1]-hy) + hy;
                Contact c;
                if (!panel_contact(x, y, pos[2], radius, planes, face_count, edges, edge_count, c)) continue;
                double rx = c.x-hx, ry = c.y-hy;
                double vx = co*vel[0] - si*vel[1] - omega*ry;
                double vy = si*vel[0] + co*vel[1] + omega*rx;
                double vz = vel[2];
                double vn = c.nx*vx + c.ny*vy + c.nz*vz;
                double force = std::max(0., 5600.*(radius-c.distance) - 73.*vn);
                torque -= force*(ry*c.nx-rx*c.ny);
                // Regularized sliding friction, bounded by the normal reaction.
                vx -= vn*c.nx;
                vy -= vn*c.ny;
                vz -= vn*c.nz;
                double slip = std::sqrt(vx*vx+vy*vy+vz*vz);
                double friction = std::min(12., .30*force/std::max(1.e-8, slip));
                torque += friction*(ry*vx-rx*vy);
            }
            speed += (button_force - 470.*travel - 32.*speed)*dt;
            travel += speed*dt;
            if (travel < 0.) { travel = 0.; speed = std::max(0., speed); }
            if (travel > .055) { travel = .055; speed = std::min(0., speed); }
            if (latched && travel > release) latched = false;
            if (!latched) {
                omega += torque*dt;
                omega = std::copysign(std::max(0., std::abs(omega)-drag*dt), omega);
                angle += omega*dt;
                if (angle >= stop) { angle = stop; omega = std::min(0., omega); }
                if (angle <= 0.) {
                    angle = 0.;
                    omega = std::max(0., omega);
                    if (travel < .012) latched = true;
                }
            }
        }
        result[2*i] = angle;
        result[2*i + 1] = travel;
    }
}
