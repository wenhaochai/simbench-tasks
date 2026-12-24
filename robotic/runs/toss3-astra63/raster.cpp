// CPU triangle rasterizer. BGR colors. 'obj' selects object ID, not color.
// g++ -std=c++17 -O3 -fPIC -shared raster.cpp -o raster.so
#include <array>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstdint>
using std::min;using std::max;using std::abs;using std::sqrt;
namespace {
struct Vec {
    float x,y,z;
    Vec operator+(Vec b)const{return {x+b.x,y+b.y,z+b.z};}
    Vec operator-(Vec b)const{return {x-b.x,y-b.y,z-b.z};}
    Vec operator*(float f)const{return {x*f,y*f,z*f};}
    float dot(Vec b)const{return x*b.x+y*b.y+z*b.z;}
    Vec cross(Vec b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    Vec norm()const{return (*this)*(1.f/sqrt(dot(*this)+1e-14f));}
};
struct Frame {
    Vec p,x,y,z;
    Vec rotate(Vec a)const{return x*a.x+y*a.y+z*a.z;}
    Vec inverse(Vec a)const{return {x.dot(a),y.dot(a),z.dot(a)};}
};
struct Camera {
    Frame frame;
    float f,u,v,k;
    Vec project(Vec a)const{
        Vec d=frame.inverse(a-frame.p);
        float m=f/d.y*(1+k*(d.x*d.x+d.z*d.z)/(d.y*d.y));
        return {u+d.x*m,v-d.z*m,1.f/d.y};
    }
};
struct Point { Vec pos,n; };
struct Face {int a,b,c,material,object;};
struct Material {Vec color;float spec,shine,ambient;};
constexpr int mapSize=896;
struct Light {
    Vec front,right,up;
    std::vector<float> depth;
    Vec proj(Vec p)const{
        Vec t=p-Vec{260.f,0.f,75.f};return {t.dot(right)+mapSize*.5f,t.dot(up)+mapSize*.5f,t.dot(front)+500.f};
    }
    void init(Vec dir){
        front=dir.norm();right=Vec{0,1,0}.cross(front).norm()*1.12f;up=front.cross(right);
        depth.assign(mapSize*mapSize,0.f);
    }
    float visibility(Vec p)const{
        Vec q=proj(p);int ix=int(q.x),iy=int(q.y);
        if(ix<18||iy<18||ix>mapSize-19||iy>mapSize-19)return 1;
        const float* base=depth.data()+iy*mapSize+ix;
        int r=std::clamp(1+int((*base-q.z)*.13f),1,14);
        float v=0;
        for(int j=-r;j<=r;j+=r)for(int i=-r;i<=r;i+=r)
            v+=std::clamp((q.z-base[i+j*mapSize]+2.4f+r)*.35f,0.f,1.f);
        return v*(1.f/9.f);
    }
};
// Screen positions include inverse camera depth for perspective-correct interpolation.
template<class F> inline void triangle(Vec a,Vec b,Vec c,int W,int H,F draw){
    int x0=max(0,int(std::ceil(min(a.x,min(b.x,c.x))))),x1=min(W-1,int(std::floor(max(a.x,max(b.x,c.x)))));
    int y0=max(0,int(std::ceil(min(a.y,min(b.y,c.y))))),y1=min(H-1,int(std::floor(max(a.y,max(b.y,c.y)))));
    if(x0>x1||y0>y1)return;
    Vec U=b-a,V=c-a;
    float det=U.x*V.y-U.y*V.x;if(abs(det)<1.e-6f)return;
    float ix=V.y/det,iy=-V.x/det,jx=-U.y/det,jy=U.x/det;
    for(int y=y0;y<=y1;y++){
        float di=(y-a.y)*iy+(x0-a.x)*ix,dj=(y-a.y)*jy+(x0-a.x)*jx;
        for(int x=x0;x<=x1;x++,di+=ix,dj+=jx){
            float dk=1-di-dj;
            if(di>=-1e-5f && dj>=-1e-5f && dk>=-1e-5f)draw(y*W+x,dk*a.z,di*b.z,dj*c.z);
        }
    }
}
inline unsigned char asbyte(float a){return (unsigned char)std::clamp(a+.5f,0.f,255.f);}
}
extern "C" void renderScene(const Camera &cam,int W,int H,const Frame* frames,
                            int nv,const Point* local,const int* part,int nf,const Face* faces,
                            const Material* mat,unsigned char* color,unsigned char* mask,int mode){
    // mode 0: instance mask only, 1: original camera, 2: overhead
    std::vector<float> z(W*H,0.f);
    std::vector<Point> mesh(nv);
    std::vector<Vec> screen(nv),sun;
    Light light;
    if(mode){light.init({.53f,-.28f,1.f});sun.resize(nv);}
    for(int i=0;i<nv;i++){
        const Frame& f=frames[part[i]];
        mesh[i].pos=f.p+f.rotate(local[i].pos);
        mesh[i].n=f.rotate(local[i].n);
        screen[i]=cam.project(mesh[i].pos);
        if(mode)sun[i]=light.proj(mesh[i].pos);
    }
    if(mode)for(int k=0;k<nf;k++){
        const Face &f=faces[k];
        triangle(sun[f.a],sun[f.b],sun[f.c],mapSize,mapSize,[&](int i,float u,float v,float w){
            light.depth[i]=max(light.depth[i],u+v+w);
        });
    }
    for(int k=0;k<nf;k++){
        const Face& f=faces[k];
        const Point& A=mesh[f.a];const Point& B=mesh[f.b];const Point& C=mesh[f.c];
        if(screen[f.a].z<=0||screen[f.b].z<=0||screen[f.c].z<=0)continue;
        // Cull triangles with an outward normal away from the eye.
        if((A.n+B.n+C.n).dot(cam.frame.p-A.pos)<-1.e-3f)continue;
        triangle(screen[f.a],screen[f.b],screen[f.c],W,H,[&](int i,float u,float v,float w){
            float d=u+v+w;
            if(d<=z[i])return;
            Vec p=(A.pos*u+B.pos*v+C.pos*w)*(1.f/d);
            if(p.z<-.12f)return;
            z[i]=d; mask[i]=(unsigned char)f.object;
            if(!mode)return;
            Vec N=(A.n*u+B.n*v+C.n*w).norm();
            Vec E=(cam.frame.p-p).norm();
            Vec L=light.front;
            Vec half=(L+E).norm();
            float direct=max(0.f,N.dot(L));
            float shadow=light.visibility(p);
            const Material &m=mat[f.material];
            float top=max(0.f,N.z), side=max(0.f,-N.y);
            float diffuse=.565f+.09f*side+.076f*N.z+.15f*top+(.365f*direct+.12f)*shadow;
            float ground=1.f-.12f*std::exp(-max(0.f,p.z)*.22f);
            float phong=std::pow(max(0.f,N.dot(half)),m.shine)*m.spec*shadow;
            float rim=1.f-std::clamp(E.dot(N),0.f,1.f);
            float highlight=phong+m.spec*.10f*rim*rim*(.24f+.76f*top);
            if(f.object==1){ // matte red, stronger reflection from the top softbox
                diffuse=.663f+.06f*side+.336f*direct*shadow+.105f*shadow+.005f*N.z;
                highlight+=top*top*top*(7.f+24.f*shadow);
                if(mode==1)diffuse-=.26f*top*top;
            } else if(f.object==2){
                highlight+=top*top*11.f*shadow;
            }
            if(mode==2){diffuse*=1.16f;highlight*=1.16f;}
            Vec rgb=m.color*(m.ambient+(diffuse*ground)*(1-m.ambient))+Vec{1.f,1.f,.96f}*highlight;
            color[3*i]=asbyte(rgb.x);color[3*i+1]=asbyte(rgb.y);color[3*i+2]=asbyte(rgb.z);
        });
    }
}
