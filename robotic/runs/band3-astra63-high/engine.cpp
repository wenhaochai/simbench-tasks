#include "elastic.cpp"
#include <cstdint>

// Software rasterizer. All dimensions in mm. A projected vertex stores the
// camera distance too, so the material ID pass tests the same depth as RGB.
namespace draw {
    const V X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
    const V plastic{106, 87, 244}, rim{128, 107, 250}, dark{60, 45, 157}, motor{39, 48, 59}, cable{27, 29, 42}, steel{213, 221, 230}, paper{241, 248, 249};
    struct Camera {
        V c, x, y, z;
        double f, k, l;
    };
    struct Screen {
        Camera cam;
        int W, H;
        uint8_t *label, *color;
        float *depth;
        int id;

        V project(V p) const {
            p-=cam.c;
            double d = p.dot(cam.z), s = 1/max(d, 5.);
            double u = p.dot(cam.x)*s, v = p.dot(cam.y)*s;
            double r = min(.45, u*u+v*v), a = (W/640.)*cam.f*(1+cam.k*r+cam.l*r*r);
            return {W*.5+u*a, H*.5+v*a, d};
        }
        V shade(V rgb, V n, V p) const {
            if (!color) return {};
            V eye = (cam.c-p).unit();
            if (n.dot(eye)<0)n = n*(-1);
            V sun{.44, -.55, .71};
            V half = (sun+eye).unit();
            double diffuse = max(0., n.dot(sun));
            double sky = max(0., n.dot(V{-.37, .72, .54}));
            double spec = max(0., half.dot(n));
            spec*=spec;
            spec*=spec;
            spec*=spec;
            spec*=spec;
            if (id==1) return rgb*(.73+.24*diffuse+.14*sky+.09*n.dot(eye))+V{1, 16, 26};
            if (id==2) {
                double key = max(0., n.dot(V{0, -.65, .76}));
                return rgb*(.42+.48*key+.21*sky+.27*diffuse)+V{88, 67, 70}*(spec*.85+pow(key, 16)*.41);
            }
            double q = .57+.37*diffuse+.25*sky+.09*n.dot(eye);
            if (id==4)q = .85+.24*diffuse+.18*sky;
            double gloss = (rgb.x>150?106:rgb.z<90?24:40)*spec;
            if (id==3 && rgb.z>120) {
                q+=.14;
                return V{rgb.x*.95, rgb.y*1.04, rgb.z*1.085}*q+V{gloss, gloss, gloss};
            }
            return rgb*q+V{gloss, gloss, gloss};
        }
        static int byte(double v) {return min(255, max(0, int(v+.5)));}
        void raster(V a, V b, V c, V rgb) {
            if (min(a.z, min(b.z, c.z))<8) return;
            int x0 = max(0, int(min({a.x, b.x, c.x}))), x1 = min(W-1, int(max({a.x, b.x, c.x})));
            int y0 = max(0, int(min({a.y, b.y, c.y}))), y1 = min(H-1, int(max({a.y, b.y, c.y})));
            if (x1<x0||y1<y0) return;
            V u = b-a, v = c-a;
            double det = u.x*v.y-u.y*v.x;
            if (abs(det)<1e-7) return;
            double du = v.y/det, dv = -u.y/det, eu = -v.x/det, ev = u.x/det;
            uint8_t r = byte(rgb.x), g = byte(rgb.y), bl = byte(rgb.z);
            for (int j = y0;j<=y1;j++) {
                double s = (x0+.5-a.x)*du+(j+.5-a.y)*eu, t = (x0+.5-a.x)*dv+(j+.5-a.y)*ev;
                int idx = j*W+x0;
                for (int i = x0;i<=x1;i++, s+=du, t+=dv, idx++) {
                    if (s<0||t<0||s+t>1.) continue;
                    float z = a.z+u.z*s+v.z*t;
                    if (z<depth[idx]) {
                        label[idx] = id;
                        depth[idx] = z;
                        if (color) {
                            color[3*idx] = bl;
                            color[3*idx+1] = g;
                            color[3*idx+2] = r;
                        }
                    }
                }
            }
        }
        void quad(V a, V b, V c, V d, V rgb) {
            V col = shade(rgb, (c-a).cross(d-b).unit(), (a+b+c+d)*.25);
            V p = project(a), q = project(b), r = project(c), s = project(d);
            raster(p, q, r, col);
            raster(p, r, s, col);
        }
        void cube(V p, V x, V y, V z, V col) {
            for (int i = 0;i<3;i++) {
                quad(p+x-y-z, p+x+y-z, p+x+y+z, p+x-y+z, col);
                quad(p-x-y-z, p-x+y-z, p-x+y+z, p-x-y+z, col);
                V t = x;
                x = y;
                y = z;
                z = t;
            }
        }
        void boxat(Frame b, V mid, V size, V col) {
            cube(b.point(mid), b.d*(size.x*.5), b.y*(size.y*.5), b.z*(size.z*.5), col);
        }
        void cyl(V a, V b, double radius, V col, int count = 16) {
            V n = (b-a).unit(), x = n.cross(abs(n.z)<.95?Z:Y).unit()*radius, y = n.cross(x);
            V prev = x;
            double t = 2*M_PI/count;

            V center = project(n.dot(cam.c-a)>0?b:a), cc = shade(col, n, a);
            for (int j = 1;j<=count;j++) {
                V r = x*cos(j*t)+y*sin(j*t);
                quad(a+prev, b+prev, b+r, a+r, col);
                V side = n.dot(cam.c-a)>0?b:a;
                raster(center, project(side+r), project(side+prev), cc);
                prev = r;
            }
        }
        void wire(V a, V b, V c, V d, double rad, V col) {

            V p = a;
            for (int i = 1;i<=18;i++) {
                double f = i/18., g = 1-f;
                V q = a*(g*g*g)+b*(3*f*g*g)+c*(3*g*f*f)+d*(f*f*f);
                V ex = (q-p).unit()*.32;
                cyl(p-ex, q+ex, rad, col, 8);
                p = q;
            }
        }
        void bolt(V p, V n, double r) {

            cyl(p-n*.3, p+n*.95, r, steel, 12);
            cyl(p+n*.93, p+n*1.04, r*.46, motor, 6);
        }
        void board(const double* pins, double floor, bool novel) {
            if (novel) {
                id = 4;
                V plate{42, 55, 62}, wall{35, 46, 53};
                for (int h:{-1, 1}) {
                    cube({197, 70*h*1., floor-4}, X*162, Y*69.55, Z*4, plate);
                    cube({364., 70.*h, floor+84}, X*4, Y*69.65, Z*92, wall);
                    for (int i = 0;i<4;i++) {
                        V p{233., (49+14.*i)*h, floor};
                        bolt(p, Z, 2.7);
                    }
                }
                for (int i = -8;i<=8;i++)for (int j = 0;j<10;j++) {
                    V p{360., 15.*i, floor+12.+15*j};
                    cyl(p+X*.3, p-X*.2, 1.45, {8, 13, 17}, 8);
                }
            }
            id = 2;
            for (int k = 2;k<8;k+=2) {
                V p = {pins[0], pins[k], pins[k+1]};
                double r = pins[8]+.65;
                V back = p+X*(pins[1]-pins[0]);
                cyl(p+X*9, back, pins[9], {8, 171, 101}, 56);
                cyl(back-X*2, back, pins[9]+.1, {7, 149, 86}, 56);
                cyl(p+X*10, p+X*12.4, pins[9]+.08, {8, 143, 83}, 48);
                cyl(p+X*.7, p+X*10.5, r, {7, 222, 132}, 56);
                cyl(p, p+X*.85, r-.45, {7, 163, 95}, 56);
                cyl(p+X*10.35, p+X*11, r-.8, {0, 151, 87}, 56);
            }
        }
        void hinge(V p, V n, double rad, double width) {
            cyl(p-n*(width*.5), p+n*(width*.5), rad, motor, 32);
            for (double s:{-1., 1.}) {
                V v = n*s;
                V h = p+v*(width*.5);
                cyl(h-v*1.2, h+v*1.2, rad*.77, steel, 24);
                cyl(h+v, h+v*3.9, rad*.86, plastic, 24);
                cyl(h+v*3.89, h+v*4.16, rad*.63, dark, 24);
                cyl(h+v*4.13, h+v*4.37, rad*.56, plastic, 24);
                bolt(h+v*4.4, v, rad*.22);
                V a = v.cross(abs(v.z)>.9?Y:Z).unit(), b = v.cross(a);
                for (int k = 0;k<4;k++) {
                    bolt(h+v*4.4+a*(.38*rad), v, 1.05);
                    V next = b;
                    b = a*(-1.);
                    a = next;
                }
            }
        }
        void link(V a, V b, V lateral, double w) {
            V m = (b-a).unit(), h = m.cross(lateral).unit();
            double size = (b-a).len();
            Frame F{a, m, lateral, h};
            boxat(F, {size*.5, 0, 0}, {size-28, 2*w-5, 24}, plastic);
            boxat(F, {size*.45, 0, 12}, {size*.44, 2*w-4, 3}, rim);
            for (double s:{1., -1.}) {
                V l = lateral*s;
                boxat(F, {size*.5, s*(w-.8), 1}, {size-6, 3, 19}, plastic);
                boxat(F, {size*.54, s*w, 0}, {size*.45, 2.1, 10}, dark);
                for (double t:{20., size-21})bolt(a+m*t+l*(w+1), l, 2.2);
            }
            boxat(F, {size-33, 0, 3}, {30, 2*w-2, 31}, motor);
            boxat(F, {size-30, 0, 18}, {38, 2*w+2, 3}, plastic);
            for (double s:{-1., 1.})bolt(a+m*(size-25)+lateral*(s*(w-4))+h*19.5, h, 2.5);
            wire(a+h*8, a+h*30+m*28, b-m*30+h*14, b+h*9, 1.6, cable);
        }
        void robot(const V *data, double floor) {
            id = 3;
            Frame right{data[0], data[1], data[2], data[3]};
            Frame left{data[4], data[5], data[6], data[7]};
            V shoulder = data[8], elbow = data[9], wrist = data[10], lat = data[11];
            V D = right.d, L = right.y, U = right.z, T = right.o-L*5.4;
            Frame grip{T, D, L, U};
            V base{38.8353, 0, 0};
            cube(base+Z*(floor*.5), X*35, Y*44, Z*(-floor*.5), motor);
            cube(base+Z*1, X*38, Y*48, Z*2, dark);
            for (double a:{-1., 1.})for (double b:{-1., 1.})bolt(base+X*(30*a)+Y*(44*b)+Z*3, Z, 2.8);
            cube(base+Z*7, X*37, Y*40, Z*7, plastic);
            cyl(base, base+Z*32, 35, dark, 36);
            cyl(base+Z*31, base+Z*58, 33, plastic, 36);
            for (int j = 0;j<6;j++) {
                V h = base+Z*58+V{cos(j*M_PI/3), sin(j*M_PI/3), 0}*28;
                bolt(h, Z, 2.4);
            }
            link(base+Z*40, shoulder, lat, 22);
            link(shoulder, elbow, lat, 21);
            link(elbow, wrist, lat, 20);
            hinge(shoulder, lat, 20, 46);
            hinge(elbow, lat, 16, 40);
            hinge(wrist, lat, 14, 41);

            // Wrist roll servo and its surrounding fork
            V axis = grip.point({0, -7, -16});
            V lateral = lat.perp(D).unit();
            V vertical = D.cross(lateral);
            Frame fore{axis, D, lateral, vertical};
            for (int s:{-1, 1}) {
                V a = wrist+lateral*(s*21), b = axis-D*111+lateral*(s*21);
                V u = (b-a).unit();
                cube((a+b)*.5, u*((b-a).len()*.5+2), lateral*2, u.cross(lateral)*11, plastic);
                bolt(b+lateral*(s*2), lateral*s, 2.1);
                bolt(a+u*8+lateral*(s*2), lateral*s, 2.3);
            }
            boxat(fore, {-109, 0, 0}, {30, 42, 35}, plastic);
            boxat(fore, {-114, 0, 17}, {31, 32, 4}, motor);
            boxat(fore, {-114, 0, 19}, {28, 30, 3}, plastic);
            boxat(fore, {-128, 0, 20}, {9, 33, 4}, dark);
            boxat(fore, {-129, 0, 21.5}, {6.5, 31, 3}, plastic);
            for (int u:{-1,1}) {
                bolt(fore.point({-130, u*10., 23}), vertical, 1.8);
                boxat(fore, {-116, u*16., 19}, {31, 2, 6}, rim);
            }
            boxat(fore, {-105, -3, 20.8}, {6, 13, 1.5}, motor);
            boxat(fore, {-105, -3, 21.8}, {4.5, 11, 1.5}, paper);
            for (int s:{-1, 1})bolt(fore.point({-122, s*10., 21}), vertical, 2.1);
            cyl(axis-D*99, axis-D*83, 18, dark, 28);
            cyl(axis-D*98, axis-D*78, 15, plastic, 28);
            cyl(axis-D*83, axis-D*79, 16.5, steel, 30);
            cyl(axis-D*92, axis-D*89, 17.4, paper, 36);
            cyl(axis-D*89, axis-D*87, 17.4, {165, 61, 47}, 36);
            cyl(axis-D*87, axis-D*85, 17.4, motor, 36);

            // The jaws and their pivots
            boxat(grip, {-69, -6, -5}, {24, 45, 43}, plastic);
            boxat(grip, {-67, -5, -7}, {26, 33, 27}, motor);
            cyl(grip.point({-70, -28, -3}), grip.point({-70, -24, -3}), 11, steel, 18);
            boxat(grip, {-68, -28, -3}, {27, 6, 24}, motor);
            boxat(grip, {-68, -31.2, -3}, {20, 1, 19}, {32, 42, 54});
            for (double a:{-1., 1.}) {
                V p = grip.point({-65, -20, a*14-4});
                cyl(p, p+U*(a*3), 12.8, steel, 28);
                cyl(p+U*(a*2.9), p+U*(a*5), 13., plastic, 28);
                for (int k = -1;k<2;k++)bolt(p+U*(a*5)+D*(-8.+abs(k)*3)+L*(7.*k), U*a, 2.0);
            }
            boxat(grip, {-58, -6, 9}, {13, 40, 5}, rim);
            hinge(grip.point({-60, -14.4, 0}), U, 12.5, 26);
            for (int s:{-1, 1}) {
                Frame g = s==1?right:left;
                boxat(g, {-1, 0, 0}, {18, 8.2, 17}, plastic);
                cyl(g.point({7, 0, -8.5}), g.point({7, 0, 8.5}), 4.1, plastic);
                boxat(g, {1, -3.7*s, 0}, {20, 2.5, 17.6}, dark);
                V a = g.point({-4, 0, 0}), b = g.point({-57, s*11., 0}), u = (b-a).unit();
                Frame finger{a, u, g.z.cross(u), g.z};
                boxat(finger, {26, 0, 0}, {56, 8.5, 16}, plastic);
                boxat(finger, {39, 0, 0}, {30, 11, 17}, plastic);
                for (double d:{7., 18., 29., 40.}) {
                    V at = finger.point({d, 0, 8.02});
                    cyl(at, at+U*.28, .91, motor, 8);
                }
                bolt(b+U*8.6, U, 2.3);
            }

            // Raised rectangular sensor bracket, with a recessed face, connector
            // and pair of moulded ridges. Its normal leans back toward the wrist.
            V by = (L*.994-U*.102).unit(), up = D.cross(by);
            V bx = (D*.61+up*.7924).unit(), bz = bx.cross(by);
            Frame plate{T-D*51.5-L*3.1+U*53, bx, by, bz};
            boxat(grip, {-64, -6, 26}, {23, 38, 38}, plastic);
            boxat(grip, {-64, -6, 44}, {24, 39, 2}, rim);
            boxat(plate, {0, 0, -7}, {44, 42, 13}, plastic);
            boxat(plate, {0, 0, 0}, {42, 40, 1.6}, dark);
            boxat(plate, {0, 0, .5}, {39.5, 38.5, 1.3}, rim);
            for (double s:{-1., 1.}) {
                boxat(plate, {0, s*20.5, 0}, {44, 1.5, 5}, plastic);
                boxat(plate, {21*s, 0, 0}, {1.8, 42, 5}, plastic);
                boxat(plate, {0, s*11.7, 2.1}, {10.5, 5.6, 2.4}, dark);
                boxat(plate, {0, s*11.7, 3.4}, {10, 5.3, 4}, V{145, 130, 255});
                bolt(grip.point({-72, s*9-6, 44.5}), U, 2.4);
            }
            boxat(plate, {-12, 0, 1}, {8, 12, 1.6}, motor);
            boxat(plate, {-12, 0, 2}, {6, 10, 3}, paper);
            for (int i = -1;i<=2;i++)boxat(plate, {-11., i*2.3-1.2, 3.7}, {1.2, 1, .35}, motor);
            V plug = plate.point({-12, 0, 3});
            wire(plug, plug+bz*12-bx*12, axis-D*124+U*53+L*4, wrist+vertical*16, 1.84, cable);
            for (int k = -1;k<=1;k++) {
                V p = plug+by*(k*2.2);
                wire(p, p+bz*4, p-bx*4+bz*3, plug-bx*6+bz*4, .46, k==-1?V{153, 41, 75}:k==0?V{39, 181, 134}:paper);
            }
            wire(wrist+vertical*16, wrist+vertical*36, elbow+vertical*13, elbow+vertical*6, 1.28, cable);
            for (double s:{-1., 1.}) {
                V l = lat*s;
                V from = fore.point({-105, -3+s*3., 22}), end = grip.point({-70, 10*s, 26});
                V a = from+l*(s>0?46:21)+vertical*19-D*(s>0?37:4);
                V b = end+l*(s>0?51:27)+U*11-D*(s>0?24:1);
                wire(from, a, b, end, 1.64, paper);
                wire(from+vertical*2, a+vertical*2, b+U*2, end+U*2, .79, {185, 67, 41});
                wire(from-vertical*2, a-vertical*2, b-U*2, end-U*2, 1.15, motor);
            }
        }
        void ribbon(int n, const V *pt, const double *thickness) {
            id = 1;
            auto eval = [&](int i, double t, int rail) {
                V a = pt[2*((i+n-1)%n)+rail], b = pt[2*i+rail], c = pt[2*((i+1)%n)+rail], d = pt[2*((i+2)%n)+rail];
                return b+((c-a)+(a*2-b*5+c*4-d+(b*3-c*3+d-a)*t)*t)*(.5*t);
            };
            const int K = 12;
            V prev[K];
            for (int k = 0;k<=n*4;k++) {
                int i = k/4%n;
                double t = k%4*.25;
                V a = eval(i, t, 0), b = eval(i, t, 1), p = (a+b)*.5;
                V tangent = (eval(i, t+.01, 0)+eval(i, t+.01, 1)-eval(i, t-.01, 0)-eval(i, t-.01, 1)).unit();
                V side = (b-a).perp(tangent).unit(), normal = tangent.cross(side);
                double rad = thickness[i]*(1-t)+thickness[(i+1)%n]*t;
                double width = 2.40+(b-a).len()*.5;

                // Extra cloth and short fibres at the seam in material coordinates.
                double ds = remainder(i+t-thickness[n], n);
                double seam = exp(-ds*ds*1.4);
                double fuzz = sin(74.*k)+sin(17.*k);
                width+=seam*(1.7+.85*fuzz)+.14*fuzz;
                rad+=seam*.6+.10*fuzz;
                if (k<n*4 && (seam>.25 || k%7==1)) {
                    for (int h = 0;h<1+int(5*seam);h++) {
                        double u = double(k*53+h*132);
                        V dir = (side*cos(u)+normal*sin(u));
                        V base = p+dir*(min(width, rad)*.85);
                        V end = p+(side*(width+4.1)*cos(u)+normal*(rad+3.4)*sin(u))+tangent*(4*sin(3*u));
                        cyl(base, end, .40+.15*sin(u*.14), {204, 224, 224}, 6);
                    }
                }
                V next[K];
                for (int j = 0;j<K;j++) {
                    double w = cos(j*2*M_PI/K), f = sin(j*2*M_PI/K);
                    next[j] = p+side*(width*w*(1+.15*f*f))+normal*(rad*f*(1+.35*w*w));
                }
                if (k)for (int j = 0;j<K;j++) {
                    int h = (j+1)%K;
                    V cloth = V{222, 239, 243}*(1+.023*sin(k*24.63)+.026*cos(j*6.91));
                    quad(prev[j], prev[h], next[h], next[j], cloth);
                }
                copy(next, next+K, prev);
            }
        }
    };
    extern "C" void render(int width, int height, const Camera *cam, int novel, int n, const V *q, const V *rob, const double *pins, double floor, const double *thick, uint8_t *ids, float *depth, uint8_t *rgb) {
        Screen screen{*cam, width, height, ids, rgb, depth, 0};
        screen.board(pins, floor, novel);
        screen.robot(rob, floor);
        screen.ribbon(n, q, thick);
    }
}
