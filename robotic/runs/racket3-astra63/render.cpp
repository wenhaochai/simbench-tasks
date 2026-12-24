// CPU renderer. Perspective-correct triangle rasterizer with a depth buffer.
// Smooth vertex normals, object IDs for visibility and a perforated material
// for the string bed. A second orthographic pass provides cast shadows.
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <vector>
using namespace std;
struct vec {
    float x,y,z;
    vec operator+(vec b) const {return {x+b.x,y+b.y,z+b.z};}
    vec operator-(vec b) const {return {x-b.x,y-b.y,z-b.z};}
    vec operator*(float b) const {return {x*b,y*b,z*b};}
    vec operator*(vec b) const {return {x*b.x,y*b.y,z*b.z};}
    float dot(vec b) const {return x*b.x+y*b.y+z*b.z;}
    vec unit() const {return *this*(1.f/sqrtf(max(1.e-16f,dot(*this))));}
};
static float sat(float q){return max(0.f,min(1.f,q));}
struct Vertex { vec p,n,color; float spec,tag,tx,ty; };
struct Screen {float x,y,z;};
struct Camera {
    vec eye,x,y,z;
    float f,cx,cy,k;
};
struct Point {vec p,n,albedo;float spec;};

// circular holes with a slight hexagonal imprint
static inline bool thread(float u,float v,float *ridge){
    float y=v*245.0f;
    float x=u*220.0f + .5f*roundf(y);
    x-=roundf(x); y-=roundf(y);
    float a=fabsf(x),b=fabsf(y);
    float r=max(a,max(.52f*a+.86f*b,b*.97f));
    if(r<.36f)return false;
    *ridge=sat((r-.36f)*8);
    return true;
}
// +/- 18 cm penumbra per metre away from a receiver.
static constexpr int M=1024;
static constexpr float res=1270;
static Screen lightProj(vec p){
    return {M*.5f+res*(p.x-.635f-.34f*p.z), M*.5f+res*(p.y-.038f-.12f*p.z),p.z};
}
struct Render {
    int width,height,detail;
    Camera cam;
    vector<Screen> screen;
    vector<float> sun;
    vector<Point> gb;
    float *depth; uint8_t* labels;
    void project(const Vertex *verts,int n,bool ortho){
        screen.resize(n);
        for(int j=0;j<n;j++){
            const vec p=verts[j].p;
            if(ortho){ screen[j]=lightProj(p);continue; }
            vec d=p-cam.eye;
            float z=cam.z.dot(d);
            if(z<.022){screen[j]={0,0,-1};continue;}
            float x=cam.x.dot(d)/z,y=cam.y.dot(d)/z;
            float q=cam.f*(1+cam.k*min(1.5f,x*x+y*y));
            screen[j]={cam.cx+q*x,cam.cy+q*y,1/z};
        }
    }
    void raster(const Vertex* verts, const int* id,int nf,bool ortho){
        int w=ortho?M:width,h=ortho?M:height;
        for(int i=0;i<nf;i++,id+=3){
            int j=id[0],k=id[1],l=id[2];
            Screen a=screen[j],b=screen[k],c=screen[l];
            if(!ortho && min(a.z,min(b.z,c.z))<0)continue;
            const Vertex &A=verts[j],&B=verts[k],&C=verts[l];
            int obj=(int)A.tag;
            if(ortho && (obj==4||obj==7))continue;
            int x0=max(0,(int)ceilf(min(a.x,min(b.x,c.x)))),x1=min(w-1,(int)floorf(max(a.x,max(b.x,c.x))));
            int y0=max(0,(int)ceilf(min(a.y,min(b.y,c.y)))),y1=min(h-1,(int)floorf(max(a.y,max(b.y,c.y))));
            if(x0>x1||y0>y1)continue;
            float dx=b.x-a.x, dy=b.y-a.y,ex=c.x-a.x,ey=c.y-a.y;
            float det=dx*ey-dy*ex;
            if(fabsf(det)<.00001f)continue;
            float f=1/det,gx=ey*f,gy=-ex*f,hx=-dy*f,hy=dx*f;
            for(int y=y0;y<=y1;y++){
                float b0=(y-a.y)*gy,c0=(y-a.y)*hy;
                int begin=y*w;
                for(int x=x0;x<=x1;x++){
                    float v=b0+(x-a.x)*gx,u=c0+(x-a.x)*hx,r=1-v-u;
                    if(min(v,min(u,r))<-.000015f)continue;
                    int at=begin+x;
                    float z=a.z*r+b.z*v+c.z*u;
                    if(ortho){
                        if(z>sun[at])sun[at]=z;
                        continue;
                    }
                    if(z<=depth[at])continue;
                    float invz=1/z; r*=a.z*invz;v*=b.z*invz;u*=c.z*invz;
                    float ridge=0;
                    if(obj==4&&!thread(A.tx*r+B.tx*v+C.tx*u,A.ty*r+B.ty*v+C.ty*u,&ridge))continue;
                    depth[at]=z; labels[at]=obj;
                    if(detail){
                        Point &q=gb[at];
                        q.p=A.p*r+B.p*v+C.p*u;
                        q.n=(A.n*r+B.n*v+C.n*u).unit();
                        q.albedo=A.color*r+B.color*v+C.color*u;
                        if(obj==4)q.albedo=q.albedo*(.81f+ridge*.22f);
                        q.spec=A.spec;
                    }
                }
            }
        }
    }
    float shadow(vec p,float base){
        auto t=lightProj(p);
        // Two scales: tight contact shadows and wider soft shadows.
        int x=roundf(t.x),y=roundf(t.y);
        if(x<65||y<65||x>=M-65||y>=M-65)return 0;
        static const float disk[][2]={{.18,.04},{.1,.45},{-.28,.32},{-.48,-.03},{-.06,-.25},{.37,-.38},{.63,.12},{.57,.55},{-.11,.73},{-.79,.35},{-.68,-.33},{-.21,-.88},{.37,-.77},{.89,-.38},{.93,.37},{.30,.94},{-.57,.8},{-.95,.01},{-.49,-.67},{.09,-.56}};
        const float *s=sun.data()+y*M+x;
        float close=0,far=0;
        for(int j=0;j<12;j++){
            int i=int(roundf(disk[j][0]*5)),k=int(roundf(disk[j][1]*5));
            float dz=s[i+M*k]-p.z;
            float mc=sat((dz-.0035f)*260)*sat(1.3f-dz*8);
            close+=mc;
        }
        for(int j=0;j<20;j++){
            int i=int(roundf(disk[j][0]*27)),k=int(roundf(disk[j][1]*27));
            float dz=s[i+M*k]-p.z;
            far+=sat((dz-.015f)*20);
        }
        return min(1.f,.85f*close/12+far/20+base);
    }
    void shade(float *image,vec ball,vec center,vec normal){
        vec light=vec{.42f,.18f,1}.unit();
        for(int idx=0;idx<width*height;idx++){
            if(!labels[idx])continue;
            Point pt=gb[idx]; int tag=labels[idx];
            vec n=pt.n,eye=(cam.eye-pt.p).unit(),dc=pt.p-ball;
            if(n.dot(eye)<0)n=n*(-1);
            float f=max(0.f,n.dot(light));
            float sh=shadow(pt.p,0);
            float ao=1;
            if(tag!=1){
                float dsq=max(0.f,dc.dot(dc)-.00074f);
                ao*=1-.37f/(1+dsq*980);
            }
            if(tag==1){
                // Contact occlusion on the underside of the soft yellow ball.
                float z=min(pt.p.z,fabsf((pt.p-center).dot(normal)));
                ao*=.72f+.28f*sat(z/.028f);
            }
            float rim=1-sat(n.dot(eye));
            float sky=.36f+.18f*n.z+.07f*max(0.f,n.y);
            float lam=.54f*f;
            float occl=(.95f-.34f*sh);
            vec ambient={1.09f,1.01f,.96f};
            vec direct={.91f,.99f,1.06f};
            if(tag==1){
                sky=.44f+.095f*n.z; lam=.74f*max(0.f,n.dot(vec{.73f,.20f,.72f}.unit()));
            }
            if(tag==2||tag==3){sky=.45f+.11f*n.z;lam=.48f*f;}
            if(tag==4){sky=.62f;lam=.40f*f;}
            if(tag==5||tag==6||tag==7){sky=.46f+.12f*n.z;lam=.49f*f;}
            vec h=(light+eye).unit();float d=sat(n.dot(h));
            float d2=d*d,d4=d2*d2,d8=d4*d4,d16=d8*d8;
            float shine=pt.spec*((d16*d16*.65f+d8*.38f)*(1-.78f*sh)+rim*rim*.24f);
            vec col=pt.albedo*(ambient*(sky*occl)+direct*(lam*(1-.84f*sh)));
            col=(col+vec{.98f,1,1.07f}*shine)*ao;
            if(tag==1){
                col=col+vec{14,4,3}+vec{26,11,9}*(rim*rim);
            }else if(tag==8)col=pt.albedo;
            else col=col+vec{10,9,9};
            col.x=min(col.x,276.f);col.y=min(col.y,276.f);col.z=min(col.z,276.f);
            image[3*idx]=col.x;image[3*idx+1]=col.y;image[3*idx+2]=col.z;
        }
    }
};
extern "C" void draw(int w,int h, const Camera *cam,int nv,const Vertex *v,int nf,const int *indices,
                     float *z, uint8_t *labels, float *image, const vec* extra,int detail){
    Render s;
    s.width=w;s.height=h;s.depth=z;s.labels=labels;s.cam=*cam;s.detail=detail;
    if(detail){s.sun.resize(M*M,-1.f);s.gb.resize(w*h);s.project(v,nv,true);s.raster(v,indices,nf,true);}
    s.project(v,nv,false);s.raster(v,indices,nf,false);
    if(detail)s.shade(image,extra[0],extra[1],extra[2]);
}
