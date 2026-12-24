// Small CPU triangle rasterizer. Perspective-correct depth, smooth normals,
// two-sided diffuse illumination, a broad key and a soft specular reflection.
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <vector>
namespace {
struct Vec {
    double x,y,z;
    double dot(Vec a)const{return x*a.x+y*a.y+z*a.z;}
    Vec operator+(Vec a)const{return {x+a.x,y+a.y,z+a.z};}
    Vec operator-(Vec a)const{return {x-a.x,y-a.y,z-a.z};}
    Vec operator*(double f)const{return {f*x,f*y,f*z};}
    Vec normalize()const{return *this*(1./std::sqrt(dot(*this)+1.e-18));}
};
struct Proj {double x,y,z;Vec n, view;};
struct Face {int a,b,c;};
using std::min; using std::max;
}
extern "C" void draw(int nv,int nf,int w,int h,const Vec* vertices,const Vec* normals,
    const Face* fs, const uint8_t* colors,const double* cam,
    float* zbuf, uint8_t* id, uint8_t* rgb, int lit) {
    Vec C={cam[0],cam[1],cam[2]};
    Vec X={cam[3],cam[4],cam[5]},Y={cam[6],cam[7],cam[8]},Z={cam[9],cam[10],cam[11]};
    std::vector<Proj> v(nv);
    for(int i=0;i<nv;i++) {
        Vec a=vertices[i]-C;
        double z=a.dot(Z);
        if(z<1.){v[i].z=0;continue;}
        double x=a.dot(X)/z,y=a.dot(Y)/z,r2=x*x+y*y;
        double ratio=1+r2*(cam[16]+cam[17]*r2);
        v[i]={x*cam[12]*ratio+cam[14], y*cam[13]*ratio+cam[15], 1./z, normals[i],a*(-1./z)};
    }
    Vec light=Vec{.36,-.42,.88}.normalize();
    for(int t=0;t<nf;t++) {
        const Proj &a=v[fs[t].a], &b=v[fs[t].b], &c=v[fs[t].c];
        if(!a.z||!b.z||!c.z)continue;
        double lu=min(a.x,min(b.x,c.x)),lv=min(a.y,min(b.y,c.y));
        double ru=max(a.x,max(b.x,c.x)),rv=max(a.y,max(b.y,c.y));
        if(lu>=w || lv>=h || ru<0 || rv<0)continue;
        int x0=int(std::ceil(max(0.,lu))),x1=int(min(w-1.,ru));
        int y0=int(std::ceil(max(0.,lv))),y1=int(min(h-1.,rv));
        double area=(b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
        if(std::abs(area)<1.e-8)continue;
        double px=(c.y-a.y)/area,py=(a.x-c.x)/area;
        double qx=(a.y-b.y)/area,qy=(b.x-a.x)/area;
        const uint8_t *col=colors+4*t;
        for(int y=y0;y<=y1;y++) {
            double l1=px*(x0-a.x)+py*(y-a.y),l2=qx*(x0-a.x)+qy*(y-a.y);
            int index=y*w+x0;
            for(int x=x0; x<=x1; ++x,++index,l1+=px,l2+=qx) {
                double l0=1.-l1-l2;
                if(min(l0,min(l1,l2)) < -1.e-7) continue;
                double za=a.z*l0,zb=b.z*l1,zc=c.z*l2;
                double depth=za+zb+zc;
                if(depth<=zbuf[index])continue;
                zbuf[index]=float(depth);id[index]=col[3];
                if(!lit)continue;
                Vec n=(a.n*za+b.n*zb+c.n*zc).normalize();
                Vec view=(a.view*l0+b.view*l1+c.view*l2).normalize();
                if(n.dot(view)<0)n=n*(-1.);
                double diffuse=n.dot(light);
                double f=.732+.176*max(diffuse,0.)+.073*n.z+.067*n.dot(view)+.035*diffuse;
                double spec=max(0.,n.dot((light+view).normalize()));
                spec*=spec;spec*=spec;spec*=spec;spec*=spec;spec*=spec;
                spec*=col[3]==1?4.:12.;
                uint8_t* pix=rgb+3*index;
                for(int k=0;k<3;k++)pix[k]=uint8_t(min(255.,col[k]*f+spec+.5));
            }
        }
    }
}
