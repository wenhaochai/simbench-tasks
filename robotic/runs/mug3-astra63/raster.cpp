// Two-sided triangle rasterizer. The ID buffer is also used for the masks.
#include <cmath>
#include <algorithm>
#include <vector>
using namespace std;
struct V {
    float x,y,z;
    V operator+(V a)const{return {x+a.x,y+a.y,z+a.z};}
    V operator-(V a)const{return {x-a.x,y-a.y,z-a.z};}
    V operator*(float a)const{return {x*a,y*a,z*a};}
    float dot(V a)const{return x*a.x+y*a.y+z*a.z;}
    V unit() const {return *this*(1.f/sqrt(max(dot(*this),1.e-12f)));}
};
struct Vertex {V p,n,col; float spec,gloss,amb,tag;};
struct Transformed {float x,y,z;V c;};
struct Face {int a,b,c;};
struct View {V eye,right,down,forward;float f,cx,cy,k;};
static inline float diffuse(float x){return .5f*(x+sqrt(x*x+.045f));}
static inline V illumination(const Vertex &v,V eye){
    V n=v.n,view=(eye-v.p).unit();
    if(n.dot(view)<0)n=n*(-1.f);
    constexpr V key={-.405f,-.397f,.824f},fill={.74f,.27f,.616f},rim={-.35f,.83f,.434f};
    float aa=v.amb;
    float a=diffuse(n.dot(key)),b=diffuse(n.dot(fill)),c=diffuse(n.dot(rim));
    float bright=aa+(1.f-aa)*(.08f+.13f*n.z+.94f*a+.44f*b+.47f*c);
    V spec={0,0,0};
    if(v.spec>0){
        V reflect=n*(2*n.dot(view))-view;
        float r1=max(0.f,reflect.dot(key)),r2=max(0.f,reflect.dot(fill)),r3=max(0.f,reflect.dot(rim));
        float intensity=v.spec*(pow(r1,v.gloss)+.6f*pow(r2,v.gloss)+.6f*pow(r3,v.gloss*.8f));
        float fresnel=1.f-max(0.f,n.dot(view));
        intensity+=v.spec*.22f*fresnel*fresnel*fresnel;
        spec={intensity,intensity,intensity*.98f};
    }
    V base=v.col*bright;
    return base+spec;
}

extern "C" void draw(int w,int h,int nv,int nf,const Vertex* vertices,const Face* faces,
            const View* view,float* depth,unsigned char* ids,unsigned char* pixels){
    auto &camera=*view;
    vector<Transformed> proj(nv);
    for(int i=0;i<nv;i++){
        V delta=vertices[i].p-camera.eye;
        float z=delta.dot(camera.forward);
        if(z<5){proj[i].z=-1;continue;}
        float x=delta.dot(camera.right)/z, y=delta.dot(camera.down)/z;
        float f=camera.f*(1+camera.k*(x*x+y*y));
        auto& t=proj[i];
        t.x=x*f+camera.cx;t.y=y*f+camera.cy;t.z=1/z;
        if(pixels)t.c=illumination(vertices[i],camera.eye);
    }
    for(int i=0;i<nf;i++){
        const auto& tri=faces[i];
        auto a=proj[tri.a],b=proj[tri.b],c=proj[tri.c];
        if(a.z<=0||b.z<=0||c.z<=0)continue;
        int x0=max(0,(int)ceil(min({a.x,b.x,c.x}))),x1=min(w-1,(int)floor(max({a.x,b.x,c.x})));
        int y0=max(0,(int)ceil(min({a.y,b.y,c.y}))),y1=min(h-1,(int)floor(max({a.y,b.y,c.y})));
        if(x0>x1||y0>y1)continue;
        float bx=b.x-a.x,by=b.y-a.y,cx=c.x-a.x,cy=c.y-a.y;
        float det=bx*cy-by*cx;
        if(abs(det)<1.e-7f)continue;
        float ux=cy/det,uy=-cx/det,vx=-by/det,vy=bx/det;
        int tag=int(vertices[tri.a].tag);
        for(int y=y0;y<=y1;y++){
            float u=ux*(x0-a.x)+uy*(y-a.y),v=vx*(x0-a.x)+vy*(y-a.y);
            int n=y*w+x0;
            for(int x=x0;x<=x1;x++,n++,u+=ux,v+=vx){
                float aa=1-u-v;
                if(u<-.00001f||v<-.00001f||aa<-.00001f)continue;
                float zz=a.z*aa+b.z*u+c.z*v;
                if(zz<=depth[n])continue;
                ids[n]=tag;depth[n]=zz;
                if(pixels){
                    V color=a.c*aa+b.c*u+c.c*v;
                    pixels[3*n+0]=clamp(color.z,0.f,255.f);
                    pixels[3*n+1]=clamp(color.y,0.f,255.f);
                    pixels[3*n+2]=clamp(color.x,0.f,255.f);
                }
            }
        }
    }
}

// Depth-aware screen-space contact shading. Suppress distant foreground
// silhouettes so only nearby parts such as the lip and finger cast occlusion.
extern "C" void occlusion(int w,int h,const float* depth,const unsigned char* ids,
                          unsigned char* img,float focal){
    const int K=20;
    int dx[K],dy[K];float dist[K];
    for(int i=0;i<K;i++){
        double a=i*2.4,r=focal*(.003+.028*(i*i)/(K*K));
        dx[i]=round(cos(a)*r);dy[i]=round(sin(a)*r);dist[i]=r/focal;
    }
    for(int y=0;y<h;y++)for(int x=0;x<w;x++){
        int p=w*y+x;
        if(ids[p]==0||depth[p]<1e-7f)continue;
        float z=1.f/depth[p];
        float shadow=0;
        for(int i=0;i<K;i++){
            int j=x+dx[i],k=y+dy[i];
            if(j<0||k<0||j>=w||k>=h)continue;
            float q=depth[k*w+j]; if(q<=depth[p])continue;
            float d=z-1.f/q;
            if(d<75.f)shadow+=min(1.f,d/(z*dist[i]+1.f))*(1-d/75.f);
        }
        float factor=1.-max(0.f,shadow/K-.12f)*.54f;
        for(int i=0;i<3;i++)img[p*3+i]*=factor;
    }
}
