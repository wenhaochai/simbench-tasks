// Small single-threaded z-buffer renderer. World positions in mm, RGB colors.
#include <algorithm>
#include <cmath>
#include <cstdint>
using namespace std;
namespace {
struct vec {
    float x,y,z;
    vec operator+(vec v) const{return {x+v.x,y+v.y,z+v.z};}
    vec operator-(vec v) const{return {x-v.x,y-v.y,z-v.z};}
    vec operator*(float a) const{return {x*a,y*a,z*a};}
    float dot(vec v) const{return x*v.x+y*v.y+z*v.z;}
    vec unit() const{return *this*(1.f/sqrtf(dot(*this)+1.e-15f));}
};
struct camera {
    vec pos,x,y,z;float fx,fy,cx,cy;
    vec project(vec p) const{
        vec d=p-pos;float iz=1.f/max(.05f,z.dot(d));
        return {cx+fx*x.dot(d)*iz,cy+fy*y.dot(d)*iz,iz};
    }
};
struct vert {vec p,n,rgb; float shine,mat;};
struct vtx {vec q,n,eye,rgb;};
struct sphere {vec p;float r,b;};
struct face {int a,b,c;};
inline float sq(float x){return x*x;}
inline float positive(float x){return max(x,0.f);}
inline float pow8(float x){return sq(sq(sq(x)));}
inline uint8_t convert(float x){return (uint8_t)clamp(int(x+.5f),0,255);}
inline void put(uint8_t *p,vec rgb){p[0]=convert(rgb.z);p[1]=convert(rgb.y);p[2]=convert(rgb.x);}
const vec key=vec{-.50f,-.14f,.85f}.unit();
const vec fillLight=vec{.63f,.47f,.68f}.unit();
const vec rim=vec{.13f,.92f,.43f}.unit();

vec light(vec col,vec n,vec eye,float shine,int mat){
    n=n.unit();eye=eye.unit();float v=n.dot(eye);
    if(v<0){v=-v;n=n*(-1.f);}
    vec r=n*(2*v)-eye;
    float spec=pow8(positive(key.dot(r))),spec2=pow8(positive(fillLight.dot(r)));
    float l=positive(n.dot(key)),f=positive(n.dot(fillLight));
    float grazing=sq(1.f-v);
    if(mat==1){ // black anodized finish
        float g=.43f+.55f*l+.42f*f+.24f*n.z+.4f*positive(n.dot(rim));
        float k=shine*(.14f*spec+.40f*sq(spec)+.37f*sq(spec2)+.35f*pow8(positive(rim.dot(r)))+.28f*grazing);
        return col*g+vec{.75f,.87f,1.f}*k+vec{.8f,3.2f,4.f}*positive(-n.z);
    }
    if(mat==2){ // polished chrome picks up both light strips and the work surface
        float u=r.z;float band=positive(1.f-7.5f*abs(u-.66f))+.7f*positive(1.f-11.f*abs(u-.09f));
        float env=.70f+.14f*u+.12f*l+.32f*band+.18f*grazing;
        vec base=col*env+vec{6,17,23}*(.5f-.5f*r.z);
        return base+vec{1,1,1}*(shine*(.58f*spec+.55f*spec2)+22.f*band);
    }
    if(mat==3){ // cream bristles and wood are strongly diffusely lit
        return col*(.885f+.10f*l+.055f*f+.065f*positive(n.z)+.055f*grazing)+vec{1,1,1}*(shine*(spec+spec2));
    }
    if(mat==4)return col;
    return col*(.626f+.34f*l+.24f*f+.05f*n.z)+vec{.97f,.99f,1}*(shine*(spec+spec2+.12f*grazing));
}
}

extern "C" void draw(int width,int height,uint8_t *image,float *depth,const camera* cam,
                    int nv,const vert* vertices,int nt,const face* faces,int mask){
    vtx *verts=new vtx[nv];
    for(int i=0;i<nv;i++){
        const auto& v=vertices[i];verts[i]={cam->project(v.p),v.n,cam->pos-v.p,v.rgb};
    }
    for(int i=0;i<nt;i++){
        const face& t=faces[i];const vtx &a=verts[t.a],&b=verts[t.b],&c=verts[t.c];
        vec A=a.q,B=b.q,C=c.q;
        if(max(A.z,max(B.z,C.z))>1.f/12.f)continue;
        int xmin=max(0,(int)ceilf(min(A.x,min(B.x,C.x))));
        int xmax=min(width-1,(int)floorf(max(A.x,max(B.x,C.x))));
        if(xmin>xmax)continue;
        int ymin=max(0,(int)ceilf(min(A.y,min(B.y,C.y))));
        int ymax=min(height-1,(int)floorf(max(A.y,max(B.y,C.y))));
        if(ymin>ymax)continue;
        vec e=B-A,h=C-A;float det=e.x*h.y-h.x*e.y;
        if(abs(det)<1.e-6f)continue;
        float k=1.f/det,du=h.y*k,dv=-e.y*k;
        int mat=(int)vertices[t.a].mat;float spec=vertices[t.a].shine;
        for(int y=ymin;y<=ymax;y++){
            float y0=y-A.y;float u0=(-h.x*y0)*k,v0=(e.x*y0)*k;
            for(int x=xmin,idx=y*width+xmin;x<=xmax;x++,idx++){
                float u=(x-A.x)*du+u0,v=(x-A.x)*dv+v0;
                if(u<-.00005f||v<-.00005f||u+v>1.00005f)continue;
                float iz=A.z+e.z*u+h.z*v;if(iz<=depth[idx])continue;
                depth[idx]=iz;
                if(mask)continue;
                u*=B.z/iz;v*=C.z/iz;float w=1.f-u-v;
                vec normal=a.n*w+b.n*u+c.n*v,eye=a.eye*w+b.eye*u+c.eye*v;
                vec rgb=a.rgb*w+b.rgb*u+c.rgb*v;
                put(image+3*idx,light(rgb,normal,eye,spec,mat));
            }
        }
    }
    delete[] verts;
}

// Project the small bead spheres analytically, including off-axis foreshortening.
extern "C" void beads(int width,int height,uint8_t *image,float *depth,const camera* cam,
                    int n,const sphere* grains,float exposure){
    for(int i=0;i<n;i++){
        const sphere &g=grains[i];vec Q=cam->project(g.p);
        float r=g.r*Q.z;
        float u=(Q.x-cam->cx)/cam->fx,v=(Q.y-cam->cy)/cam->fy;
        float rx=cam->fx*r*sqrtf(1.f+u*u),ry=cam->fy*r*sqrtf(1.f+v*v);
        int xmin=max(0,(int)floorf(Q.x-rx-1.f)),xmax=min(width-1,(int)ceilf(Q.x+rx+1.f));
        int ymin=max(0,(int)floorf(Q.y-ry-1.f)),ymax=min(height-1,(int)ceilf(Q.y+ry+1.f));
        float inv=1.f/(1.f+u*u+v*v);
        vec view=(cam->pos-g.p).unit();
        for(int y=ymin;y<=ymax;y++){
            float dy=(y-Q.y)/(cam->fy*r);
            for(int x=xmin,idx=y*width+xmin;x<=xmax;x++,idx++){
                float dx=(x-Q.x)/(cam->fx*r),p=dx*u+dy*v;
                float rr=dx*dx+dy*dy-p*p*inv;
                if(rr>1)continue;
                float nz=sqrtf(1.f-rr),z=-p*inv-nz*sqrtf(inv);
                float iz=Q.z/(1.f+r*z);if(iz<=depth[idx])continue;
                depth[idx]=iz;
                vec normal=cam->x*(dx+z*u)+cam->y*(dy+z*v)+cam->z*z;
                float spec=sq(pow8(positive(normal.dot((key+view).unit()))));
                float l=positive(normal.dot(key)),k=positive(normal.dot(fillLight));
                float glint=96.f*sq(spec)+15.f*pow8(k);
                float intensity=g.b*(.745f+.21f*nz+.155f*l+.081f*k+.12f*normal.z);
                vec col={239.f*intensity+glint,1.f+glint*.9f,21.f*intensity+glint*.86f};
                put(image+3*idx,col*exposure);
            }
        }
    }
}
