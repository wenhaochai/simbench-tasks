// Two-sided software triangle renderer and shadow mapping. The silhouette
// pass and the textured color pass use the same z-buffer and geometry.
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <vector>
using std::max; using std::min; using std::vector;
struct Vec{
    float x,y,z;
    Vec operator+(Vec b)const{return {x+b.x,y+b.y,z+b.z};}
    Vec operator-(Vec b)const{return {x-b.x,y-b.y,z-b.z};}
    Vec operator*(float a)const{return {a*x,a*y,a*z};}
    float dot(Vec b)const{return x*b.x+y*b.y+z*b.z;}
    Vec cross(Vec b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    Vec unit()const{return *this*(1.f/sqrtf(dot(*this)+1.e-18f));}
    float len()const{return sqrtf(dot(*this));}
};
struct Tri {int a,b,c;};
struct Cam {
    Vec eye,rt,down,forward;
    float f,cx,cy,k;
    Vec project(Vec p)const{
        p=p-eye; float z=p.dot(forward); float zi=1.f/max(1.f,z);
        float x=p.dot(rt)*zi,y=p.dot(down)*zi,h=f*(1.f+k*(x*x+y*y));
        return {cx+h*x,cy+h*y,z};
    }
};
struct Pixel {float z,a,b; int index;};

template<bool LIGHT>
void scan(const Vec* pos,const Tri* tris,int nf,int w,int h,Pixel* buf,float* sm){
    for(int k=0;k<nf;k++){
        Tri t=tris[k];Vec a=pos[t.a],b=pos[t.b],c=pos[t.c];
        if(min(a.z,min(b.z,c.z))<1.f)continue;
        float xl=min(a.x,min(b.x,c.x)),xh=max(a.x,max(b.x,c.x));
        float yl=min(a.y,min(b.y,c.y)),yh=max(a.y,max(b.y,c.y));
        if(xh<0||yh<0||xl>w-1||yl>h-1)continue;
        int x0=max(0,(int)ceilf(xl)),x1=min(w-1,(int)floorf(xh));
        int y0=max(0,(int)ceilf(yl)),y1=min(h-1,(int)floorf(yh));
        if(x1<x0 || y1<y0)continue;
        Vec u=b-a,v=c-a;
        float area=u.x*v.y-u.y*v.x;
        if(fabsf(area)<1e-6f)continue;
        float f=1.f/area;
        float bx=v.y*f,by=-v.x*f,cx=-u.y*f,cy=u.x*f;
        float za=1.f/a.z,zb=1.f/b.z,zc=1.f/c.z;
        for(int y=y0;y<=y1;y++){
            float B=by*(y-a.y)+bx*(x0-a.x), C=cy*(y-a.y)+cx*(x0-a.x);
            for(int x=x0;x<=x1;x++,B+=bx,C+=cx){
                float A=1.f-B-C;
                if(A<-.00003f || B<-.00003f || C<-.00003f)continue;
                int id=x+y*w;
                float d=1.f/(A*za+B*zb+C*zc);
                if(LIGHT){sm[id]=min(sm[id],d);continue;}
                if(d<buf[id].z)buf[id]={d,A*za*d,B*zb*d,k};
            }
        }
    }
}

constexpr int NS=1024;
// Perspective light centered above the lit end of the table, at (100,950,1650).
static Vec lamp={100,950,1650};
inline Vec lamp_project(Vec p){
    return {512.f+(p.x-lamp.x)*1150.f/(lamp.z-p.z),845.f+(p.y-lamp.y)*1150.f/(lamp.z-p.z),lamp.z-p.z};
}
extern "C" void shadow(int nv,int nf,const Vec* xyz,const Tri* tris,float* depth){
    vector<Vec> pr(nv);
    for(int i=0;i<nv;i++)pr[i]=lamp_project(xyz[i]);
    std::fill(depth,depth+NS*NS,5000.f);
    scan<true>(pr.data(),tris,nf,NS,NS,nullptr,depth);
}

inline float occ(const float* z,Vec q,float bias){
    int x=(int)(q.x+.5f),y=(int)(q.y+.5f);
    if(x<1||x>=NS-1||y<1||y>=NS-1)return 0;
    const float* d=z+y*NS+x;
    float a=q.z-bias;
    return std::clamp((a-d[0])*.22f,0.f,1.f);
}

static float visibility(const float* z, Vec p, float bias){
    // Small PCF kernel with a wider penumbra under elevated blockers.
    Vec q=lamp_project(p);
    if(q.x<20 || q.x>=NS-20 || q.y<20 || q.y>=NS-20)return 1.f-occ(z,q,bias);
    int u=(int)q.x,v=(int)q.y;
    const float* d=z+v*NS+u;
    float blocker=min(min(d[-NS*5],d[NS*5]),min(d[-5],d[5]));
    float penumbra=std::clamp((q.z-min(blocker,*d))*.041f,1.25f,16.f);
    float sum=0;
    if(penumbra<1.3f && *d>q.z-bias && blocker>q.z-bias)return 1.f;
    static const Vec offsets[]={{.0,.0,0},{.11,.27,0},{-.34,.06,0},{-.15,-.48,0},{.42,-.18,0},{.42,.38,0},{-.41,.49,0},{-.72,-.32,0},{.19,-.67,0},{.77,-.34,0},{.72,.49,0},{.02,.91,0},{-.88,.36,0},{-.51,-.80,0},{.53,-.82,0},{.98,.05,0}};
    for(Vec s:offsets)sum+=occ(z,q+s*penumbra,bias);
    return 1.f-sum/16.f;
}

struct RGB {unsigned char r,g,b; Vec cast()const{return {(float)r,(float)g,(float)b};}};
inline Vec sample(const RGB* tex,Vec uv){
    float x=std::clamp(uv.x,0.f,638.999f),y=std::clamp(uv.y,0.f,478.999f);
    int X=(int)x,Y=(int)y;x-=X;y-=Y;tex+=640*Y+X;
    return (tex[0].cast()*(1-x)+tex[1].cast()*x)*(1-y)+(tex[640].cast()*(1-x)+tex[641].cast()*x)*y;
}
inline unsigned char byte(float a){return (unsigned char)std::clamp(a+.5f,0.f,255.f);}

// Objects 0,1,2 correspond respectively to the table, cloth and robot.
extern "C" void render(int w,int h,int nv,int nf,int nt,const Cam* cam,
 const Vec* xyz,const Tri* tris,const Vec* colors,const Vec* normals,const Vec* uv,
 unsigned char* labels,int shade,const RGB* texture,const RGB* background,
 const Vec* plane,const float* sm,RGB* output,float* light,float* depth){
    vector<Vec> xy(nv);
    for(int i=0;i<nv;i++)xy[i]=cam->project(xyz[i]);
    vector<Pixel> buf(w*h,Pixel{1e8f,0.f,0.f,-1});
    scan<false>(xy.data(),tris,nf,w,h,buf.data(),sm?nullptr:nullptr);
    for(int i=0;i<w*h;i++){
        const auto& v=buf[i]; int k=v.index;
        labels[i]=k<0?0:(k<nt?1:2);
        if(!shade)continue;
        if(k==-1){
            output[i]=background[i];
            depth[i]=cam->forward.dot(plane[i]-cam->eye);
            light[i]=.48f+.52f*visibility(sm,plane[i],1.3f);
            continue;
        }
        depth[i]=v.z;
        Tri tr=tris[k];int a=tr.a,b=tr.b,c=tr.c;
        float A=v.a,B=v.b,C=1-A-B;
        Vec q=xyz[a]*A+xyz[b]*B+xyz[c]*C;
        Vec n=((xyz[b]-xyz[a]).cross(xyz[c]-xyz[a])).unit();
        Vec eye=(cam->eye-q).unit();
        Vec L=(lamp-q).unit();
        Vec col;
        if(k<nt){
            Vec st=uv[a]*A+uv[b]*B+uv[c]*C;
            n=((normals[a]*A+normals[b]*B+normals[c]*C)*.84f+n*.16f).unit();
            if(n.dot(eye)<0)n=n*(-1.f);
            float nl=n.dot(L);
            float direct=visibility(sm,q,3.f+2.f*(1.f-fabsf(nl)));
            // Waffle weave and the hem are sampled in material coordinates.
            float textureLight=.991f+.024f*cosf(st.x*1.94f+st.y*.21f)*cosf(st.y*2.12f);
            float base=.515f+.07f*max(n.z,0.f)+.445f*max(0.f,nl)+.073f*max(0.f,-nl);
            col=sample(texture,st)*(textureLight*base);
            light[i]=.59f+.41f*direct;
        }else{
            if(n.dot(eye)<0)n=n*(-1.f);
            float nl=n.dot(L);
            float rim=1.f-std::clamp(n.dot(eye),0.f,1.f);
            float key=visibility(sm,q,4.5f);
            float spec=powf(max(0.f,n.dot((L+eye).unit())),30.f);
            float sky=powf(max(0.f,n.dot(Vec{-.6f,.17f,.782f})),9.f);
            float f=.41f+.18f*n.z+.56f*max(0.f,nl)+.18f*max(0.f,-nl);
            float shine=7.f*rim*rim+key*46.f*spec+18.f*sky;
            col=colors[k-nt]*f+Vec{.88f,.96f,1.07f}*shine;
            light[i]=.73f+.27f*key;
            if(colors[k-nt].y==255){col={95,255,152};light[i]=1;}
        }
        output[i]={byte(col.x),byte(col.y),byte(col.z)};
    }
}
